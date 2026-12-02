"""Read benchmark runs for the UI and keep explicitly marked saved demo answers.

Two layouts are recognised anywhere under the results folder:

* the role 2 runner (`python -m benchmark.runner ... --out results/benchmark`):
  `<run_id>_manifest.json`, `<run_id>_scores.jsonl`, `<run_id>_summary.csv` with one row
  per item, `<run_id>_predictions.jsonl` and `<run_id>_<system>_d3_refusal.json`;
* a folder `<run_id>/` with `summary.csv` (per item or already aggregated) and `config.json`.

Per-item scores are aggregated into `system_id × dataset_id × split` rows that keep the
denominator of every metric (`n_<metric>`), so N/A is never shown as zero.
"""

import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .contracts import (Citation, QAResponse, ResponseError, RetrievedChunk, SourceSpan,
                        TokenUsage)
from .registry import response_to_dict

SAVED_DIR_NAME = "saved_answers"
GROUP_KEYS = ("system_id", "dataset_id", "split")
NOT_METRICS = {"item_id", "error", *GROUP_KEYS}
LINK_FIELDS = ("commit", "corpus_version", "benchmark_version", "index_version", "judge_model")


@dataclass
class RunInfo:
    run_id: str
    path: Path
    config: dict[str, Any]
    rows: list[dict[str, Any]]
    config_error: str | None = None
    files: list[str] = field(default_factory=list)
    item_rows: list[dict[str, Any]] = field(default_factory=list)
    modified: float = 0.0

    @property
    def started_at(self) -> str | None:
        for key in ("started_at", "created_at", "timestamp"):
            if isinstance(self.config.get(key), str):
                return self.config[key]
        return None

    @property
    def missing_links(self) -> list[str]:
        """Fields from docs/CONTRACTS.md §4 that tie the numbers to a configuration."""
        return [key for key in LINK_FIELDS if not self.config.get(key)
                and not (key == "judge_model" and self.config.get("evaluation_method") == "deterministic")]


def _coerce(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text == "" or text.lower() in {"none", "null", "nan", "n/a"}:
        return None
    if text in {"True", "true"}:
        return True
    if text in {"False", "false"}:
        return False
    try:
        number = float(text)
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in text and "e" not in text.lower() else number


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [{key: _coerce(value) for key, value in row.items()} for row in csv.DictReader(handle)]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def aggregate(item_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean of each numeric metric over items where it applies, with its denominator."""
    grouped: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in item_rows:
        grouped[tuple(row.get(key) for key in GROUP_KEYS)].append(row)
    result = []
    for key, rows in sorted(grouped.items(), key=lambda pair: tuple(str(x) for x in pair[0])):
        out: dict[str, Any] = dict(zip(GROUP_KEYS, key))
        out["n_items"] = len(rows)
        out["n_errors"] = sum(bool(row.get("error")) for row in rows)
        metrics = sorted({name for row in rows for name, value in row.items()
                          if name not in NOT_METRICS and _is_number(value)})
        for name in metrics:
            values = [row[name] for row in rows if _is_number(row.get(name))]
            out[name] = sum(values) / len(values)
            out[f"n_{name}"] = len(values)
        result.append(out)
    return result


def _load_json(path: Path) -> tuple[dict[str, Any], str | None]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {}, f"Некорректный {path.name}: {exc}"
    if not isinstance(loaded, dict):
        return {}, f"{path.name} должен содержать объект"
    return loaded, None


def _runner_run(manifest_path: Path) -> RunInfo:
    folder = manifest_path.parent
    config, error = _load_json(manifest_path)
    run_id = str(config.get("run_id") or manifest_path.name.removesuffix("_manifest.json"))
    names = config.get("files") if isinstance(config.get("files"), dict) else {}
    scores = folder / names.get("scores", f"{run_id}_scores.jsonl")
    summary = folder / names.get("summary", f"{run_id}_summary.csv")
    items: list[dict[str, Any]] = []
    try:
        items = _read_jsonl(scores) if scores.is_file() else _read_csv(summary)
    except (OSError, ValueError, csv.Error) as exc:
        error = f"Не удалось прочитать оценки прогона: {exc}"
    rows = aggregate(items)
    suffix = "_d3_refusal.json"
    for path in folder.glob(f"{run_id}_*{suffix}"):
        system_id = path.name[len(run_id) + 1:-len(suffix)]
        refusal, refusal_error = _load_json(path)
        error = error or refusal_error
        for row in rows:
            if row["system_id"] == system_id and row["dataset_id"] == "D3":
                row.update({key: value for key, value in refusal.items() if _is_number(value) or value is None})
    files = sorted(path.name for path in folder.iterdir() if path.name.startswith(run_id))
    return RunInfo(run_id, folder, config, rows, error, files, items, manifest_path.stat().st_mtime)


def _folder_run(folder: Path) -> RunInfo:
    summary = folder / "summary.csv"
    config, error = {}, None
    if (folder / "config.json").is_file():
        config, error = _load_json(folder / "config.json")
    else:
        error = "Нет config.json: результат нельзя связать с конфигурацией запуска"
    items: list[dict[str, Any]] = []
    try:
        rows = _read_csv(summary)
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        rows, error = [], f"Не удалось прочитать summary.csv: {exc}"
    if rows and "item_id" in rows[0]:
        items, rows = rows, aggregate(rows)
    files = sorted(item.name for item in folder.iterdir() if item.is_file())
    return RunInfo(str(config.get("run_id") or folder.name), folder, config, rows, error, files, items,
                   summary.stat().st_mtime)


def list_runs(results_dir: Path) -> list[RunInfo]:
    """All runs under results_dir, newest first (by start time in the config, else file time)."""
    if not results_dir.is_dir():
        return []
    runs = [_runner_run(path) for path in results_dir.rglob("*_manifest.json")
            if SAVED_DIR_NAME not in path.parts]
    runs += [_folder_run(path.parent) for path in results_dir.rglob("summary.csv")
             if SAVED_DIR_NAME not in path.parts]
    runs.sort(key=lambda run: (run.started_at or "", run.modified), reverse=True)
    return runs


def save_answer(response: QAResponse, question: str, directory: Path,
                metadata: dict[str, Any] | None = None) -> Path:
    """Store a real answer for a fallback demo. The UI always marks it as saved, not live."""
    directory.mkdir(parents=True, exist_ok=True)
    saved_at = datetime.now(timezone.utc)
    slug = re.sub(r"[^a-z0-9_]+", "-", response.system_id.lower())
    path = directory / f"{saved_at:%Y%m%dT%H%M%S}-{slug}-{response.request_id[:8]}.json"
    record = {"saved_at": saved_at.isoformat(timespec="seconds"), "question": question,
              "metadata": metadata or {}, "response": response_to_dict(response)}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def response_from_dict(data: dict[str, Any]) -> QAResponse:
    """Inverse of `response_to_dict` for saved answers and predictions.jsonl rows."""
    def spans(items):
        return tuple(SourceSpan(**item) for item in items or [])

    usage, error = data.get("usage"), data.get("error")
    return QAResponse(
        request_id=data["request_id"], system_id=data["system_id"], answer=data.get("answer"),
        structured_answer=data.get("structured_answer"),
        citations=[Citation(item["claim"], item["chunk_id"], spans(item.get("spans")))
                   for item in data.get("citations") or []],
        abstained=bool(data.get("abstained")),
        retrieved_chunks=[RetrievedChunk(**item) for item in data.get("retrieved_chunks") or []],
        context_spans=list(spans(data.get("context_spans"))),
        trace=list(data.get("trace") or []),
        latency_ms=float(data.get("latency_ms") or 0),
        usage=TokenUsage(**usage) if isinstance(usage, dict) else None,
        error=ResponseError(**error) if isinstance(error, dict) else None,
        corpus_version=data.get("corpus_version"), index_version=data.get("index_version"),
    )


def list_saved(directory: Path) -> list[dict[str, Any]]:
    if not directory.is_dir():
        return []
    records = []
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and isinstance(record.get("response"), dict):
            record["path"] = str(path)
            records.append(record)
    return records
