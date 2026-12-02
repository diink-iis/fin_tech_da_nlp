"""Benchmark data contracts and JSONL I/O."""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Any
import json
from pathlib import Path

DATASET_IDS = {"D1", "D2", "D3", "D4", "D5"}
SPLITS = {"dev", "test", "candidate", "rejected"}
BEHAVIORS = {"answer", "refuse", "correct_premise"}
REVIEW_STATUSES = {"unreviewed", "approved", "rejected"}


@dataclass
class EvidenceAlternative:
    doc_id: str
    pdf_page: int
    start_char: int | None = None
    end_char: int | None = None

    def validate(self):
        if not self.doc_id or self.pdf_page < 1:
            raise ValueError("evidence alternative needs doc_id and 1-based pdf_page")
        if (self.start_char is None) != (self.end_char is None):
            raise ValueError("start_char and end_char must both be null or both set")
        if self.start_char is not None and not (0 <= self.start_char < self.end_char):
            raise ValueError("invalid character span")

@dataclass
class BenchmarkItem:
    id: str
    dataset_id: str
    split: str
    group_id: str
    question: str
    language: str = "ru"
    expected_behavior: str = "answer"
    reference_answer: str | None = None
    required_facts: list[str] = field(default_factory=list)
    evidence_groups: list[list[dict[str, Any]]] = field(default_factory=list)
    task_payload: dict[str, Any] = field(default_factory=dict)
    reference_structured: dict[str, Any] | list[Any] | None = None
    negative_type: str | None = None
    unanswerability_reason: str | None = None
    generation_model: str | None = None
    generation_prompt_version: str | None = None
    review_status: str = "unreviewed"
    reviewer: str | None = None
    review_notes: str | None = None
    corpus_version: str | None = None

    def validate(self, *, require_review: bool = False):
        if not self.id.strip() or not self.group_id.strip() or not self.question.strip():
            raise ValueError("id, group_id and question must be nonempty")
        if self.dataset_id not in DATASET_IDS: raise ValueError(f"unknown dataset: {self.dataset_id}")
        if self.split not in SPLITS: raise ValueError(f"unknown split: {self.split}")
        if self.expected_behavior not in BEHAVIORS: raise ValueError("invalid expected_behavior")
        if self.review_status not in REVIEW_STATUSES: raise ValueError("invalid review_status")
        if self.expected_behavior in {"refuse", "correct_premise"} and not self.unanswerability_reason:
            raise ValueError("refusal/correct-premise items require an unanswerability_reason")
        if require_review and self.review_status != "approved":
            raise ValueError("item is not approved")
        if self.dataset_id == "D4":
            events = self.task_payload.get("events", [])
            if len(events) < 2: raise ValueError("D4 requires >=2 events")
            order = (self.reference_structured or {}).get("order") if isinstance(self.reference_structured, dict) else None
            if not order: raise ValueError("D4 reference_structured.order is required")
            if require_review:
                event_ids = [event["id"] for event in events]
                if len(set(event_ids)) != len(event_ids) or sorted(order) != sorted(event_ids):
                    raise ValueError("D4 order must contain each event ID exactly once")
                if event_ids == order:
                    raise ValueError("D4 event list must not reveal the reference order")
        if self.dataset_id == "D5":
            cases = self.task_payload.get("cases", [])
            if len(cases) != 2: raise ValueError("D5 requires exactly two cases")
            if not isinstance(self.reference_structured, dict): raise ValueError("D5 requires structured comparison")
        for group in self.evidence_groups:
            if not group: raise ValueError("evidence group cannot be empty")
            for alt in group: EvidenceAlternative(**alt).validate()
        return self


def item_from_dict(d: dict[str, Any]) -> BenchmarkItem:
    return BenchmarkItem(**d)

def load_jsonl(path: str | Path, *, require_review: bool = False) -> list[BenchmarkItem]:
    p = Path(path)
    items = []
    with p.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip(): continue
            try: item = item_from_dict(json.loads(line))
            except Exception as e: raise ValueError(f"{p}:{lineno}: JSON parse error: {e}") from e
            item.validate(require_review=require_review)
            items.append(item)
    ids = [x.id for x in items]
    if len(ids) != len(set(ids)): raise ValueError(f"duplicate item ids in {p}")
    return items

def dump_jsonl(items, path: str | Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            d = asdict(item) if isinstance(item, BenchmarkItem) else item
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
