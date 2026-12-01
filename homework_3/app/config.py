"""Paths and corpus metadata shared by the UI, the registry and the benchmark runner."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(env: Mapping[str, str], name: str, default: str, root: Path) -> Path:
    raw = env.get(name, "").strip() or default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else root / path


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    title: str
    source_url: str
    report_number: str | None = None
    incident_date: str | None = None
    report_date: str | None = None
    pdf_page_count: int | None = None

    def page_url(self, pdf_page: int) -> str:
        """Link that opens the original PDF on a physical page (counted from 1)."""
        return f"{self.source_url}#page={pdf_page}"


@dataclass(frozen=True)
class Settings:
    root: Path
    chunks_path: Path
    parents_path: Path
    pages_path: Path
    manifest_path: Path
    results_dir: Path
    saved_answers_dir: Path
    cache_dir: Path | None
    corpus_version: str | None
    documents: dict[str, DocumentInfo] = field(default_factory=dict)
    manifest_error: str | None = None

    @property
    def total_pages(self) -> int:
        return sum(doc.pdf_page_count or 0 for doc in self.documents.values())

    def assistant_env(self, env: Mapping[str, str]) -> dict[str, str]:
        """Environment for Role3Factory with the cache anchored to the project root."""
        result = dict(env)
        result["QA_CACHE_DIR"] = str(self.cache_dir) if self.cache_dir is not None else ""
        return result


def _read_manifest(path: Path) -> tuple[str | None, dict[str, DocumentInfo], str | None]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, {}, f"Нет манифеста корпуса: {path}"
    except (OSError, ValueError) as exc:
        return None, {}, f"Не удалось прочитать манифест {path}: {exc}"
    documents = {}
    for row in manifest.get("documents", []):
        try:
            doc = DocumentInfo(
                doc_id=row["doc_id"], title=row["title"], source_url=row["source_url"],
                report_number=row.get("report_number"), incident_date=row.get("incident_date"),
                report_date=row.get("report_date"), pdf_page_count=row.get("pdf_page_count"),
            )
        except (KeyError, TypeError):
            return None, {}, f"В манифесте {path} есть документ без doc_id, title или source_url"
        documents[doc.doc_id] = doc
    version = manifest.get("corpus_version")
    if not isinstance(version, str) or not version:
        return None, documents, f"В манифесте {path} нет corpus_version"
    return version, documents, None


def read_env_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines of a .env file (comments, `export` and quotes allowed)."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key.isidentifier():
            values[key] = value
    return values


def runtime_env(root: Path = ROOT) -> dict[str, str]:
    """Process environment on top of `<root>/.env`: an exported variable wins over the file."""
    return {**read_env_file(root / ".env"), **os.environ}


def load_settings(env: Mapping[str, str] | None = None, *, root: Path = ROOT) -> Settings:
    env = os.environ if env is None else env
    manifest_path = _path(env, "QA_MANIFEST_PATH", "data/manifest.json", root)
    version, documents, error = _read_manifest(manifest_path)
    # An explicit version wins, e.g. to reproduce a run made before a manifest update.
    version = env.get("QA_CORPUS_VERSION", "").strip() or version
    cache_setting = env.get("QA_CACHE_DIR", ".qa-cache")
    return Settings(
        root=root,
        chunks_path=_path(env, "QA_CHUNKS_PATH", "data/chunks.jsonl", root),
        parents_path=_path(env, "QA_PARENTS_PATH", "data/parents.jsonl", root),
        pages_path=_path(env, "QA_PAGES_PATH", "data/pages.jsonl", root),
        manifest_path=manifest_path,
        results_dir=_path(env, "QA_RESULTS_DIR", "results", root),
        saved_answers_dir=_path(env, "QA_SAVED_ANSWERS_DIR", "results/saved_answers", root),
        cache_dir=_path(env, "QA_CACHE_DIR", ".qa-cache", root) if cache_setting else None,
        corpus_version=version,
        documents=documents,
        manifest_error=error,
    )
