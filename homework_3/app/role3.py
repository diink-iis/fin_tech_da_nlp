"""Create or run one of the role 3 assistants."""

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import cache, cached_property
from pathlib import Path
from uuid import uuid4

from .assistants.base import BaselineAssistant, RagAssistant
from .assistants.advanced import AdvancedAssistant, SYSTEMS as ADVANCED_SYSTEMS
from .contracts import Assistant, Chunk, QAError, QARequest, Retriever, SourceSpan
from .llm.client import ChatClient
from .llm.generation import AnswerGenerator
from .retrieval.models import E5_MODEL, RERANKER_MODEL, CrossEncoderReranker, E5Encoder
from .retrieval.search import BM25Retriever, ChunkStore, DenseRetriever, HybridRetriever

SYSTEMS = ("dense", "hybrid_rerank", "llm_baseline_1", "llm_baseline_2") + ADVANCED_SYSTEMS


def _read_chunks(raw: bytes) -> list[Chunk]:
    chunks = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            chunks.append(Chunk(chunk_id=row["chunk_id"], doc_id=row["doc_id"],
                                section_path=tuple(row["section_path"]), parent_id=row["parent_id"],
                                text=row["text"], spans=tuple(SourceSpan(**span) for span in row["spans"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid chunk at JSONL line {number}: {exc}") from exc
    return chunks


@dataclass(frozen=True)
class _Corpus:
    store: ChunkStore
    index_version: str


class Role3Factory:
    """Create all systems against a shared, lazily loaded search index."""

    def __init__(self, *, chunks_path: Path | None = None, corpus_version: str | None = None,
                 env: Mapping[str, str] | None = None, parents_path: Path | None = None):
        self.env = dict(os.environ if env is None else env)
        self.chunks_path = chunks_path
        self.parents_path = parents_path or (Path(self.env["QA_PARENTS_PATH"]) if self.env.get("QA_PARENTS_PATH") else None)
        self.corpus_version = corpus_version
        cache_setting = self.env.get("QA_CACHE_DIR", ".qa-cache")
        self.cache_dir = Path(cache_setting) if cache_setting else None

    @cached_property
    def _corpus(self) -> _Corpus:
        if self.chunks_path is None or not self.corpus_version:
            raise ValueError("RAG requires --chunks and --corpus-version")
        raw = self.chunks_path.read_bytes()
        store = ChunkStore(_read_chunks(raw))
        model = self.env.get("QA_EMBEDDING_MODEL", E5_MODEL)
        revision = self.env.get("QA_EMBEDDING_REVISION") or None
        device = self.env.get("QA_RETRIEVAL_DEVICE", "cpu")
        config = json.dumps(["dense-bm25-v1", self.corpus_version, model, revision, device]).encode()
        version = "sha256:" + hashlib.sha256(config + b"\0" + raw).hexdigest()
        return _Corpus(store, version)

    @property
    def store(self) -> ChunkStore:
        return self._corpus.store

    @property
    def index_version(self) -> str:
        return self._corpus.index_version

    @cached_property
    def _dense(self) -> DenseRetriever:
        store = self.store
        encoder = E5Encoder(
            self.env.get("QA_EMBEDDING_MODEL", E5_MODEL),
            revision=self.env.get("QA_EMBEDDING_REVISION") or None,
            device=self.env.get("QA_RETRIEVAL_DEVICE", "cpu"),
        )
        return DenseRetriever(store, encoder, cache_dir=self.cache_dir, encoder_id=encoder.identity)

    @cached_property
    def _hybrid(self) -> HybridRetriever:
        store = self.store
        reranker = CrossEncoderReranker(
            self.env.get("QA_RERANKER_MODEL", RERANKER_MODEL),
            revision=self.env.get("QA_RERANKER_REVISION") or None,
            device=self.env.get("QA_RETRIEVAL_DEVICE", "cpu"),
        )
        return HybridRetriever(store, self._dense, BM25Retriever(store), reranker,
                               candidates=int(self.env.get("QA_HYBRID_CANDIDATES", "24")))

    def retriever(self, system_id: str) -> Retriever:
        """Load A1/A2 retrieval without an LLM configuration."""
        if system_id == "dense":
            return self._dense
        if system_id == "hybrid_rerank":
            return self._hybrid
        raise ValueError(f"System has no retriever: {system_id}")

    def build_assistant(self, system_id: str) -> Assistant:
        if system_id not in SYSTEMS:
            raise ValueError(f"Unknown assistant: {system_id}")
        env = self.env
        rag_model = env.get("QA_LLM_MODEL", "").strip()
        b1 = env.get("QA_BASELINE_1_MODEL", "").strip() or rag_model
        b2 = env.get("QA_BASELINE_2_MODEL", "").strip()
        prefix = {"llm_baseline_1": "QA_BASELINE_1", "llm_baseline_2": "QA_BASELINE_2"}.get(system_id)
        model = {"llm_baseline_1": b1, "llm_baseline_2": b2}.get(system_id, rag_model)
        if not model:
            model_var = f"{prefix}_MODEL" if prefix else "QA_LLM_MODEL"
            raise ValueError(f"Set {model_var} to a provider model ID")
        if prefix and b1 and b1 == b2:
            raise ValueError("B1 and B2 must have different model IDs")

        if prefix:
            generator = self._generator(system_id, model, prefix, retrieval_scope=None)
            return BaselineAssistant(system_id, generator)

        top_k = int(env.get("QA_TOP_K", "6"))
        scope = [self.index_version, top_k]
        if system_id in ("hybrid_rerank", "multi_hop", "verified_retrieval"):
            scope.extend([env.get("QA_HYBRID_CANDIDATES", "24"),
                          env.get("QA_RERANKER_MODEL", RERANKER_MODEL),
                          env.get("QA_RERANKER_REVISION")])
        if system_id in ADVANCED_SYSTEMS:
            parents = []
            index_version = self.index_version
            if system_id == "parent_child" and self.parents_path is not None:
                raw = self.parents_path.read_bytes()
                parents = _read_chunks(raw)
                index_version = "sha256:" + hashlib.sha256(index_version.encode() + b"\0" + raw).hexdigest()
            control_tokens = int(env.get("QA_ROLE4_CONTROL_TOKENS", "320"))
            max_seconds = float(env.get("QA_ROLE4_MAX_SECONDS", "180"))
            scope.extend(["role4-v1", index_version, control_tokens, str(max_seconds)])
            retriever = self.retriever("dense" if system_id == "parent_child" else "hybrid_rerank")
            if isinstance(retriever, HybridRetriever) and not 1 <= top_k <= retriever.candidates:
                raise ValueError("Invalid final retrieval limit")
            generator = self._generator(system_id, model, None, retrieval_scope=scope)
            return AdvancedAssistant(system_id, retriever, self.store, generator, parents=parents,
                                     corpus_version=self.corpus_version, index_version=index_version,
                                     top_k=top_k, control_tokens=control_tokens, max_seconds=max_seconds)
        generator = self._generator(system_id, model, None, retrieval_scope=scope)
        retriever = self.retriever(system_id)
        return RagAssistant(system_id, retriever, self.store, generator,
                            corpus_version=self.corpus_version, index_version=self.index_version, top_k=top_k)

    def _generator(self, system_id: str, model: str, prefix: str | None,
                   *, retrieval_scope: list[str | int | None] | None) -> AnswerGenerator:
        env = self.env
        api_url = env.get("QA_LLM_BASE_URL", "").strip()
        api_key = env.get("QA_LLM_API_KEY") or None
        token_field = env.get("QA_LLM_TOKEN_FIELD", "max_tokens")
        json_mode = env.get("QA_LLM_JSON_MODE", "0")
        temperature = env.get("QA_LLM_TEMPERATURE", "").strip()
        if prefix:
            specific_url = env.get(f"{prefix}_BASE_URL", "").strip()
            if specific_url:
                if specific_url.rstrip("/") != api_url.rstrip("/"):
                    api_key = None
                api_url = specific_url
            api_key = env.get(f"{prefix}_API_KEY") or api_key
            token_field = env.get(f"{prefix}_TOKEN_FIELD") or token_field
            json_mode = env.get(f"{prefix}_JSON_MODE") or json_mode
        if not api_url:
            raise ValueError("Set QA_LLM_BASE_URL or the baseline-specific API URL")
        if json_mode not in {"0", "1"}:
            raise ValueError("JSON mode must be 0 or 1")
        scope = json.dumps([env.get("QA_CACHE_SCOPE", ""), system_id, retrieval_scope])
        client = ChatClient(api_url, api_key=api_key, token_field=token_field,
                            json_mode=json_mode == "1",
                            temperature=float(temperature) if temperature else None,
                            timeout=float(env.get("QA_LLM_TIMEOUT", "45")),
                            max_attempts=int(env.get("QA_LLM_ATTEMPTS", "3")),
                            cache_path=self.cache_dir / "llm.sqlite3" if self.cache_dir is not None else None,
                            cache_scope=scope)
        return AnswerGenerator(client, model,
                               max_output_tokens=int(env.get("QA_MAX_OUTPUT_TOKENS", "900")),
                               max_context_units=int(env.get("QA_MAX_EVIDENCE_BYTES", "12000")),
                               retry_format=env.get("QA_RETRY_ANSWER_FORMAT", "0") == "1",
                               constrain_baseline_format=env.get("QA_BASELINE_JSON_SCHEMA", "0") == "1")


def build_assistant(system_id: str, *, chunks_path: Path | None = None,
                    corpus_version: str | None = None,
                    env: Mapping[str, str] | None = None, parents_path: Path | None = None) -> Assistant:
    """Create one system. Use a Role3Factory when building multiple systems."""
    return Role3Factory(chunks_path=chunks_path, corpus_version=corpus_version,
                        env=env, parents_path=parents_path).build_assistant(system_id)


@cache
def _benchmark_factory(use_corpus: bool) -> Role3Factory:
    if not use_corpus:
        return Role3Factory()
    chunks_path = Path(os.environ.get("QA_CHUNKS_PATH") or "data/chunks.jsonl")
    corpus_version = os.environ.get("QA_CORPUS_VERSION", "").strip()
    if not corpus_version:
        manifest_path = chunks_path.with_name("manifest.json")
        try:
            corpus_version = json.loads(manifest_path.read_text(encoding="utf-8"))["corpus_version"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Set QA_CORPUS_VERSION or supply a manifest at {manifest_path}") from exc
        if not isinstance(corpus_version, str) or not corpus_version.strip():
            raise ValueError(f"Invalid corpus_version in {manifest_path}")
    parents_path = chunks_path.with_name("parents.jsonl")
    if os.environ.get("QA_PARENTS_PATH") or not parents_path.is_file():
        parents_path = None
    return Role3Factory(chunks_path=chunks_path, corpus_version=corpus_version, parents_path=parents_path)


def make_assistant(system_id: str) -> Assistant:
    """Adapter entry point for the team benchmark runner."""
    if system_id not in SYSTEMS:
        raise ValueError(f"Unknown assistant: {system_id}")
    return _benchmark_factory(not system_id.startswith("llm_baseline_")).build_assistant(system_id)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--question", required=True)
    parser.add_argument("--chunks", type=Path)
    parser.add_argument("--parents", type=Path, help="optional parent sections JSONL for A3")
    parser.add_argument("--corpus-version")
    parser.add_argument("--language", default="ru")
    parser.add_argument("--task-payload", type=json.loads, default=None)
    parser.add_argument("--search-only", action="store_true",
                        help="show ranked source spans for A1/A2 without calling an LLM")
    args = parser.parse_args()
    if args.task_payload is not None and not isinstance(args.task_payload, dict):
        parser.error("--task-payload must be a JSON object")
    if not args.question.strip():
        parser.error("--question must not be empty")
    factory = Role3Factory(chunks_path=args.chunks, corpus_version=args.corpus_version, parents_path=args.parents)
    try:
        if args.search_only:
            retriever = factory.retriever(args.system)
            hits = retriever.search(args.question, top_k=int(factory.env.get("QA_TOP_K", "6")))
            result = {"system_id": args.system, "corpus_version": factory.corpus_version,
                      "index_version": factory.index_version,
                      "hits": [{**asdict(hit), "spans": [asdict(span) for span in
                                                        factory.store.get(hit.chunk_id).spans]}
                               for hit in hits]}
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        assistant = factory.build_assistant(args.system)
    except (OSError, ValueError, ImportError, QAError) as exc:
        action = "search" if args.search_only else "initialize assistant"
        print(f"Cannot {action}: {exc}", file=sys.stderr)
        return 2
    result = assistant.answer(QARequest(uuid4().hex, args.question, args.language, args.task_payload or {}))
    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))
    return int(result.error is not None)


if __name__ == "__main__":
    raise SystemExit(main())
