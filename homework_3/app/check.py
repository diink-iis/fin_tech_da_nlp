"""Pre-demo check: data, versions, dependencies and the configuration of every system.

    python -m app.check            # offline: files, versions, settings
    python -m app.check --search   # also load the retrieval models and run one A1/A2 search
    python -m app.check --live     # also ask every available system one question (uses the API)
"""

import argparse
import importlib.util
import json
import sys
from collections import Counter

from .config import load_settings, runtime_env
from .contracts import QAError
from .registry import SYSTEM_SPECS, Registry
from .role3 import _read_chunks

CHECK_QUESTION = "Что NTSB назвал вероятной причиной происшествия с рейсом US Airways 1549?"
OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def _line(level: str, text: str) -> None:
    print(f"[{level}] {text}")


def check_data(registry: Registry) -> int:
    settings = registry.settings
    failures = 0
    if settings.manifest_error:
        _line(FAIL, settings.manifest_error)
        return 1
    pages = settings.total_pages
    _line(OK if pages > 500 else FAIL,
          f"Манифест: {len(settings.documents)} отчётов, {pages} страниц PDF, версия {settings.corpus_version}")
    failures += pages <= 500
    try:
        chunks = _read_chunks(settings.chunks_path.read_bytes())
    except (OSError, ValueError) as exc:
        _line(FAIL, f"Чанки {settings.chunks_path}: {exc}")
        return failures + 1
    per_doc = Counter(chunk.doc_id for chunk in chunks)
    unknown = sorted(set(per_doc) - set(settings.documents))
    _line(FAIL if unknown else OK, f"Чанки: {len(chunks)} из {len(per_doc)} отчётов"
          + (f"; нет в манифесте: {', '.join(unknown)}" if unknown else ""))
    failures += bool(unknown)

    page_text = {}
    try:
        with settings.pages_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    page_text[(row["doc_id"], row["pdf_page"])] = row["text"]
    except (OSError, ValueError, KeyError) as exc:
        _line(FAIL, f"Страницы {settings.pages_path}: {exc}")
        return failures + 1
    # Every chunk must open on the right page: its text equals the page slices it points to.
    broken = [chunk.chunk_id for chunk in chunks
              if "\n".join(page_text.get((s.doc_id, s.pdf_page), "")[s.start_char:s.end_char]
                           for s in chunk.spans) != chunk.text
              and "".join(page_text.get((s.doc_id, s.pdf_page), "")[s.start_char:s.end_char]
                          for s in chunk.spans) != chunk.text]
    _line(FAIL if broken else OK, f"Страницы: {len(page_text)}; чанков, не совпадающих со страницей: "
          f"{len(broken)}" + (f" (например {broken[0]})" if broken else ""))
    failures += bool(broken)
    _line(OK if settings.parents_path.is_file() else WARN, f"Родительские разделы для A3: {settings.parents_path}")
    return failures


def check_packages() -> int:
    failures = 0
    for module, purpose in (("numpy", "поиск"), ("sentence_transformers", "эмбеддинги и reranker"),
                            ("streamlit", "интерфейс"), ("fitz", "пересборка корпуса (PyMuPDF)")):
        found = importlib.util.find_spec(module) is not None
        required = module != "fitz"
        _line(OK if found else (FAIL if required else WARN), f"Пакет {module} ({purpose})")
        failures += required and not found
    version = sys.version_info
    _line(OK if version[:2] >= (3, 12) else WARN, f"Python {version.major}.{version.minor}")
    return failures


def check_systems(registry: Registry) -> int:
    ready = 0
    for spec in SYSTEM_SPECS:
        status = registry.status(spec.system_id)
        level = OK if status.available else (WARN if not spec.required or "участник" in (status.reason or "") else FAIL)
        _line(level, f"{spec.code} {spec.system_id}: " + ("готова" if status.available else status.reason))
        ready += status.available
    for message in registry.extension_errors.values():
        _line(FAIL, message)
    required_missing = sum(1 for spec in SYSTEM_SPECS if spec.required and spec.owner == 3
                           and not registry.status(spec.system_id).available)
    return required_missing + len(registry.extension_errors)


def check_search(registry: Registry) -> int:
    failures = 0
    for system_id in ("dense", "hybrid_rerank"):
        try:
            hits = registry.search(system_id, CHECK_QUESTION, top_k=3)
        except (OSError, ValueError, ImportError, QAError) as exc:
            _line(FAIL, f"Поиск {system_id}: {exc}")
            failures += 1
            continue
        top = registry.lookup_chunk(hits[0].chunk_id) if hits else None
        where = f"{top.doc_id}, стр. {top.spans[0].pdf_page}" if top else "нет результатов"
        _line(OK if hits else FAIL, f"Поиск {system_id}: первый результат — {where}")
        failures += not hits
    return failures


def check_live(registry: Registry) -> int:
    failures = 0
    for spec in SYSTEM_SPECS:
        if not registry.status(spec.system_id).available:
            continue
        response = registry.ask(spec.system_id, CHECK_QUESTION)
        if response.error:
            _line(FAIL, f"{spec.code}: {response.error.code}: {response.error.message}")
            failures += 1
        else:
            pages = sorted({(c.spans[0].doc_id, c.spans[0].pdf_page) for c in response.citations if c.spans})
            _line(OK, f"{spec.code}: {response.latency_ms / 1000:.1f} с, "
                      f"{'отказ' if response.abstained else 'ответ'}, цитаты {pages or 'нет'}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", action="store_true", help="загрузить модели поиска и проверить A1/A2")
    parser.add_argument("--live", action="store_true", help="задать вопрос каждой доступной системе")
    args = parser.parse_args()
    env = runtime_env()
    registry = Registry(load_settings(env), env)
    print("== Данные"); failures = check_data(registry)
    print("== Окружение"); failures += check_packages()
    print("== Системы"); failures += check_systems(registry)
    if args.search or args.live:
        print("== Поиск"); failures += check_search(registry)
    if args.live:
        print("== Живые ответы"); failures += check_live(registry)
    print("Готово к демо." if not failures else f"Проблем: {failures}.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
