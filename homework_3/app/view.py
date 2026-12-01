"""Turn a QAResponse into what the UI shows: status, sources with PDF pages and fragments."""

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from .config import DocumentInfo, Settings
from .contracts import Chunk, QAResponse, RetrievedChunk, SourceSpan

ERROR_HINTS = {
    "system_unavailable": "Система не настроена или ещё не подключена.",
    "llm_http": "Провайдер LLM вернул ошибку HTTP: проверьте ключ, модель и лимиты.",
    "llm_network": "Нет связи с API LLM: проверьте сеть и QA_LLM_BASE_URL.",
    "llm_response": "Модель вернула пустой или обрезанный ответ.",
    "answer_format": "Модель нарушила формат ответа (JSON или ссылки на источники).",
    "invalid_request": "Пустой вопрос.",
    "internal_error": "Внутренняя ошибка системы, подробности в trace.",
    "control_format": "Модель нарушила формат служебного шага A4/A5 (подзапросы или проверка).",
    "role4_timeout": "Исчерпан лимит времени A3–A5 (QA_ROLE4_MAX_SECONDS).",
}


class PageStore:
    """Normalized page texts from pages.jsonl; spans index into these strings."""

    def __init__(self, path: Path):
        self.path = path
        self._pages: dict[tuple[str, int], dict] | None = None

    def _load(self) -> dict[tuple[str, int], dict]:
        if self._pages is None:
            pages = {}
            try:
                with self.path.open(encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            row = json.loads(line)
                            pages[(row["doc_id"], int(row["pdf_page"]))] = row
            except FileNotFoundError:
                pass
            self._pages = pages
        return self._pages

    def __len__(self) -> int:
        return len(self._load())

    def page(self, doc_id: str, pdf_page: int) -> dict | None:
        return self._load().get((doc_id, pdf_page))

    def fragment(self, span: SourceSpan) -> str | None:
        page = self.page(span.doc_id, span.pdf_page)
        return page["text"][span.start_char:span.end_char] if page else None


@dataclass
class SourceView:
    doc_id: str
    title: str
    report_number: str | None
    pages: list[int]
    printed_pages: list[str | None]
    urls: list[str]
    text: str
    claims: list[str] = field(default_factory=list)
    rank: int | None = None
    score: float | None = None
    stage: str | None = None

    @property
    def page_label(self) -> str:
        labels = []
        for page, printed in zip(self.pages, self.printed_pages):
            labels.append(f"стр. PDF {page}" + (f" (в отчёте {printed})" if printed and printed != str(page) else ""))
        return ", ".join(labels)


def status_of(response: QAResponse) -> tuple[str, str]:
    """('error' | 'abstained' | 'answered', human label)."""
    if response.error is not None:
        return "error", f"Ошибка: {response.error.code}"
    if response.abstained:
        return "abstained", "Отказ: недостаточно данных"
    return "answered", "Ответ"


def error_hint(response: QAResponse) -> str | None:
    return ERROR_HINTS.get(response.error.code) if response.error else None


def _document(settings: Settings, doc_id: str) -> DocumentInfo:
    return settings.documents.get(doc_id) or DocumentInfo(doc_id, doc_id, "")


def _source(settings: Settings, pages: PageStore, spans: Iterable[SourceSpan],
            fallback_text: str | None = None) -> SourceView | None:
    spans = sorted(dict.fromkeys(spans), key=lambda s: (s.pdf_page, s.start_char))
    if not spans:
        return None
    doc = _document(settings, spans[0].doc_id)
    page_numbers = sorted({span.pdf_page for span in spans})
    fragments = [pages.fragment(span) for span in spans]
    text = "\n".join(f for f in fragments if f) if all(fragments) else (fallback_text or "")
    printed = [(pages.page(doc.doc_id, number) or {}).get("printed_page") for number in page_numbers]
    urls = [doc.page_url(number) for number in page_numbers] if doc.source_url else []
    return SourceView(doc.doc_id, doc.title, doc.report_number, page_numbers, printed, urls, text)


def citation_views(response: QAResponse, settings: Settings, pages: PageStore,
                   lookup: Callable[[str], Chunk | None] | None = None) -> list[SourceView]:
    """One entry per cited chunk with all claims that rely on it, in citation order."""
    grouped: dict[str, tuple[tuple[SourceSpan, ...], list[str]]] = {}
    for citation in response.citations:
        spans, claims = grouped.setdefault(citation.chunk_id, (citation.spans, []))
        if citation.claim not in claims:
            claims.append(citation.claim)
    views = []
    for chunk_id, (spans, claims) in grouped.items():
        chunk = lookup(chunk_id) if lookup else None
        view = _source(settings, pages, spans, chunk.text if chunk else None)
        if view:
            view.claims = claims
            views.append(view)
    return views


def retrieved_views(hits: Iterable[RetrievedChunk], settings: Settings, pages: PageStore,
                    lookup: Callable[[str], Chunk | None]) -> list[SourceView]:
    views = []
    for hit in hits:
        chunk = lookup(hit.chunk_id)
        if chunk is None:
            continue
        view = _source(settings, pages, chunk.spans, chunk.text)
        if view:
            view.rank, view.score, view.stage = hit.rank, hit.score, hit.stage
            views.append(view)
    return views


def usage_label(response: QAResponse) -> str:
    usage = response.usage
    if usage is None:
        return "токены: н/д"
    parts = [f"{name} {value}" for name, value in (("вход", usage.input_tokens),
                                                   ("выход", usage.output_tokens),
                                                   ("всего", usage.total_tokens)) if value is not None]
    return "токены: " + (", ".join(parts) if parts else "н/д")


def from_cache(response: QAResponse) -> bool:
    return any(step.get("cached") for step in response.trace if isinstance(step, dict))
