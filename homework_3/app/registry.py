"""Single entry point to all compared systems for the UI, the benchmark runner and checks.

Every system listed in `app.role3.SYSTEMS` (A1/A2/B1/B2 of role 3 and A3–A5 of role 4) is
built by the shared `Role3Factory`, which gets the parent sections for A3 from the settings.
An optional extension module (by default `app.role4`) may define `register(registry)` and call
`registry.add_builder(system_id, builder)` to add or replace a system. See docs/ROLE5.md.
"""

import importlib
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from functools import cached_property
from typing import Any
from uuid import uuid4

from . import role3
from .config import Settings, load_settings, runtime_env
from .contracts import (Assistant, Chunk, QAError, QARequest, QAResponse, ResponseError,
                        RetrievedChunk, Retriever)
from .llm.generation import AnswerGenerator
from .retrieval.search import ChunkStore, HybridRetriever


@dataclass(frozen=True)
class SystemSpec:
    system_id: str
    code: str
    title: str
    description: str
    kind: str  # "rag" or "baseline"
    owner: int
    required: bool  # mandatory part (6 points) or extension (+2)

    @property
    def label(self) -> str:
        return f"{self.code} · {self.title}"


SYSTEM_SPECS: tuple[SystemSpec, ...] = (
    SystemSpec("dense", "A1", "Векторный поиск",
               "Векторный поиск по чанкам → ограниченный контекст → ответ с цитатами", "rag", 3, True),
    SystemSpec("hybrid_rerank", "A2", "BM25 + векторный + reranker",
               "BM25 и dense → объединение рангов (RRF) → cross-encoder reranker → ответ", "rag", 3, True),
    SystemSpec("parent_child", "A3", "Parent-child",
               "Поиск по маленьким чанкам → расширение до родительских разделов → ответ", "rag", 4, True),
    SystemSpec("multi_hop", "A4", "Multi-hop",
               "Разбиение вопроса на 2–3 подзапроса → поиск по каждому → общий ответ", "rag", 4, False),
    SystemSpec("verified_retrieval", "A5", "Проверка достаточности",
               "Поиск → проверка достаточности доказательств → при необходимости повторный поиск → "
               "ответ или отказ", "rag", 4, False),
    SystemSpec("llm_baseline_1", "B1", "LLM без поиска (1)",
               "Первая LLM отвечает без отчётов, поиска и веб-поиска", "baseline", 3, True),
    SystemSpec("llm_baseline_2", "B2", "LLM без поиска (2)",
               "Вторая LLM отвечает без отчётов, поиска и веб-поиска", "baseline", 3, True),
)
SPECS: dict[str, SystemSpec] = {spec.system_id: spec for spec in SYSTEM_SPECS}
EXTENSION_MODULES: tuple[str, ...] = ("app.role4",)
_BUILD_ERRORS = (OSError, ValueError, ImportError, KeyError, QAError)


@dataclass(frozen=True)
class SystemStatus:
    system_id: str
    available: bool
    reason: str | None = None
    searchable: bool = False  # retrieval can be shown without an LLM


@dataclass(frozen=True)
class BuildContext:
    """What a builder of A3–A5 receives: shared settings, index and LLM configuration."""
    registry: "Registry"

    @property
    def settings(self) -> Settings:
        return self.registry.settings

    @property
    def env(self) -> Mapping[str, str]:
        return self.registry.env

    @property
    def factory(self) -> role3.Role3Factory:
        """Shared role 3 index: `.store`, `.retriever("dense" | "hybrid_rerank")`, `.index_version`."""
        return self.registry.factory

    @property
    def corpus_version(self) -> str | None:
        return self.settings.corpus_version

    @property
    def parents(self) -> ChunkStore:
        """Parent sections from data/parents.jsonl in the `Chunk` format."""
        return self.registry.parents

    def generator(self, system_id: str, retrieval_scope: Iterable[Any] = ()) -> AnswerGenerator:
        """The common answer generator with the RAG model, limits and a per-system cache scope.

        Put every setting that changes the answer (top_k, limits, prompt versions) into
        `retrieval_scope`, so a cached answer is not reused after a configuration change.
        """
        model = self.env.get("QA_LLM_MODEL", "").strip()
        if not model:
            raise ValueError("Set QA_LLM_MODEL to a provider model ID")
        scope = [self.factory.index_version, *retrieval_scope]
        return self.factory._generator(system_id, model, None, retrieval_scope=scope)


Builder = Callable[[BuildContext, str], Assistant]


def _role3_builder(context: BuildContext, system_id: str) -> Assistant:
    return context.factory.build_assistant(system_id)


class Registry:
    """Creates assistants lazily and turns setup failures into visible response errors."""

    def __init__(self, settings: Settings | None = None, env: Mapping[str, str] | None = None,
                 *, extensions: Iterable[str] = EXTENSION_MODULES):
        base_env = dict(runtime_env() if env is None else env)
        self.settings = settings or load_settings(base_env)
        self.env = self.settings.assistant_env(base_env)
        parents = self.settings.parents_path if self.settings.parents_path.is_file() else None
        self.factory = role3.Role3Factory(chunks_path=self.settings.chunks_path,
                                          corpus_version=self.settings.corpus_version, env=self.env,
                                          parents_path=parents)
        self.context = BuildContext(self)
        self._builders: dict[str, Builder] = {key: _role3_builder for key in role3.SYSTEMS}
        self._assistants: dict[str, Assistant] = {}
        self.extension_errors: dict[str, str] = {}
        for module in extensions:
            self._load_extension(module)

    # --- registration -------------------------------------------------------------------
    def add_builder(self, system_id: str, builder: Builder) -> None:
        if system_id not in SPECS:
            raise ValueError(f"Unknown system ID {system_id!r}; add it to SYSTEM_SPECS first")
        if not callable(builder):
            raise TypeError("A builder must be callable as builder(context, system_id)")
        self._builders[system_id] = builder
        self._assistants.pop(system_id, None)

    def _load_extension(self, name: str) -> None:
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:  # the module exists but one of its imports is missing
                self.extension_errors[name] = f"Не удалось импортировать {name}: {exc}"
            return
        except Exception as exc:  # noqa: BLE001 - a broken extension must not break the app
            self.extension_errors[name] = f"Ошибка при импорте {name}: {type(exc).__name__}: {exc}"
            return
        register = getattr(module, "register", None)
        if not callable(register):
            self.extension_errors[name] = f"В {name} нет функции register(registry)"
            return
        try:
            register(self)
        except Exception as exc:  # noqa: BLE001
            self.extension_errors[name] = f"Ошибка в {name}.register: {type(exc).__name__}: {exc}"

    # --- status -------------------------------------------------------------------------
    @property
    def specs(self) -> tuple[SystemSpec, ...]:
        return SYSTEM_SPECS

    def is_registered(self, system_id: str) -> bool:
        return system_id in self._builders

    def status(self, system_id: str) -> SystemStatus:
        spec = SPECS.get(system_id)
        if spec is None:
            return SystemStatus(system_id, False, "Неизвестная система")
        if system_id not in self._builders:
            details = "; ".join(self.extension_errors.values())
            reason = f"Ещё не подключена (участник {spec.owner})" + (f": {details}" if details else "")
            return SystemStatus(system_id, False, reason)
        problems = []
        searchable = False
        if spec.kind == "rag":
            data = self._data_problem()
            if data:
                problems.append(data)
            searchable = not data and system_id in ("dense", "hybrid_rerank")
        problems.extend(self._llm_problems(system_id))
        return SystemStatus(system_id, not problems, "; ".join(problems) or None, searchable)

    def statuses(self) -> list[SystemStatus]:
        return [self.status(spec.system_id) for spec in SYSTEM_SPECS]

    def _data_problem(self) -> str | None:
        if not self.settings.chunks_path.is_file():
            return f"Нет файла чанков {self.settings.chunks_path}"
        if not self.settings.corpus_version:
            return self.settings.manifest_error or "Не задана версия корпуса"
        return None

    def _llm_problems(self, system_id: str) -> list[str]:
        env = self.env
        main_url = env.get("QA_LLM_BASE_URL", "").strip()
        rag_model = env.get("QA_LLM_MODEL", "").strip()
        if system_id == "llm_baseline_1":
            url = env.get("QA_BASELINE_1_BASE_URL", "").strip() or main_url
            model = env.get("QA_BASELINE_1_MODEL", "").strip() or rag_model
            names = ("QA_LLM_BASE_URL", "QA_LLM_MODEL или QA_BASELINE_1_MODEL")
        elif system_id == "llm_baseline_2":
            url = env.get("QA_BASELINE_2_BASE_URL", "").strip() or main_url
            model = env.get("QA_BASELINE_2_MODEL", "").strip()
            names = ("QA_LLM_BASE_URL или QA_BASELINE_2_BASE_URL", "QA_BASELINE_2_MODEL")
        else:
            url, model = main_url, rag_model
            names = ("QA_LLM_BASE_URL", "QA_LLM_MODEL")
        problems = [f"не задан {name}" for name, value in zip(names, (url, model)) if not value]
        if system_id == "llm_baseline_2" and model:
            b1 = env.get("QA_BASELINE_1_MODEL", "").strip() or rag_model
            if model == b1:
                problems.append("у B1 и B2 должны быть разные модели")
        return problems

    # --- use ----------------------------------------------------------------------------
    def build(self, system_id: str) -> Assistant:
        if system_id not in self._assistants:
            if system_id not in SPECS:
                raise ValueError(f"Unknown system ID {system_id!r}")
            builder = self._builders.get(system_id)
            if builder is None:
                raise ValueError(self.status(system_id).reason or "System is not registered")
            self._assistants[system_id] = builder(self.context, system_id)
        return self._assistants[system_id]

    def ask(self, system_id: str, question: str, *, language: str = "ru",
            task_payload: dict[str, Any] | None = None, request_id: str | None = None) -> QAResponse:
        """Never raises: setup and unexpected failures become `response.error`."""
        request = QARequest(request_id or uuid4().hex, question, language, task_payload or {})
        start = time.perf_counter()
        try:
            assistant = self.build(system_id)
        except _BUILD_ERRORS as exc:
            return _failed(request, system_id, "system_unavailable", str(exc), start)
        try:
            response = assistant.answer(request)
        except Exception as exc:  # noqa: BLE001 - the UI and the runner must record the failure
            return _failed(request, system_id, "internal_error", f"{type(exc).__name__}: {exc}", start)
        if response.system_id != system_id or response.request_id != request.request_id:
            response.error = response.error or ResponseError(
                "contract_violation", "Ответ не содержит system_id или request_id запроса")
        return response

    def retriever(self, system_id: str) -> Retriever:
        return self.factory.retriever(system_id)

    def search(self, system_id: str, question: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        """Ranked chunks of A1/A2 without an LLM call, e.g. for a demo without an API key."""
        top_k = top_k or int(self.env.get("QA_TOP_K", "6"))
        retriever = self.retriever(system_id)
        if isinstance(retriever, HybridRetriever):
            top_k = min(top_k, retriever.candidates)
        return retriever.search(question, top_k=top_k)

    @cached_property
    def parents(self) -> ChunkStore:
        return ChunkStore(role3._read_chunks(self.settings.parents_path.read_bytes()))

    def lookup_chunk(self, chunk_id: str) -> Chunk | None:
        """A child chunk of the shared index or a parent section, whichever has this ID."""
        for loader in (lambda: self.factory.store, lambda: self.parents):
            try:
                return loader().get(chunk_id)
            except (KeyError, OSError, ValueError):
                continue
        return None

    def describe(self) -> dict[str, Any]:
        """Versions and settings shown in the UI and saved next to demo answers."""
        env = self.env
        return {
            "corpus_version": self.settings.corpus_version,
            "rag_model": env.get("QA_LLM_MODEL") or None,
            "baseline_1_model": env.get("QA_BASELINE_1_MODEL") or env.get("QA_LLM_MODEL") or None,
            "baseline_2_model": env.get("QA_BASELINE_2_MODEL") or None,
            "embedding_model": env.get("QA_EMBEDDING_MODEL") or role3.E5_MODEL,
            "reranker_model": env.get("QA_RERANKER_MODEL") or role3.RERANKER_MODEL,
            "top_k": int(env.get("QA_TOP_K", "6")),
            "registered": [key for key in SPECS if key in self._builders],
        }


def _failed(request: QARequest, system_id: str, code: str, message: str, start: float) -> QAResponse:
    response = QAResponse(request.request_id, system_id, error=ResponseError(code, message))
    response.trace.append({"stage": "error", "code": code})
    response.latency_ms = (time.perf_counter() - start) * 1000
    return response


def response_to_dict(response: QAResponse) -> dict[str, Any]:
    return json.loads(json.dumps(asdict(response), ensure_ascii=False, default=str))
