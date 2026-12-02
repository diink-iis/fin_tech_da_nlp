"""Shared interfaces for the corpus, assistants, benchmark and UI."""

from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Any, Protocol


@dataclass(frozen=True)
class SourceSpan:
    doc_id: str
    pdf_page: int
    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        if not self.doc_id or self.pdf_page < 1 or not 0 <= self.start_char < self.end_char:
            raise ValueError("Expected a document, a 1-based PDF page and a nonempty span")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section_path: tuple[str, ...]
    parent_id: str | None
    text: str
    spans: tuple[SourceSpan, ...]

    def __post_init__(self) -> None:
        if not self.chunk_id or not self.text.strip() or not self.spans:
            raise ValueError("A chunk must have an ID, text and source spans")
        if any(span.doc_id != self.doc_id for span in self.spans):
            raise ValueError("Chunk and source spans must refer to the same document")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    rank: int
    score: float
    stage: str


@dataclass(frozen=True)
class Citation:
    claim: str
    chunk_id: str
    spans: tuple[SourceSpan, ...]


@dataclass(frozen=True)
class QARequest:
    request_id: str
    question: str
    language: str = "ru"
    task_payload: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def combine(cls, usages: Sequence["TokenUsage | None"]) -> "TokenUsage | None":
        if not any(item is not None for item in usages):
            return None

        def total(field_name: str) -> int | None:
            values = [getattr(item, field_name) for item in usages if item is not None]
            known = [value for value in values if value is not None]
            return sum(known) if len(known) == len(usages) else None

        return cls(total("input_tokens"), total("output_tokens"), total("total_tokens"))


@dataclass(frozen=True)
class GenerationResult:
    text: str
    usage: TokenUsage | None = None
    attempts: int = 1
    cached: bool = False


class QAError(Exception):
    def __init__(self, code: str, message: str, *, attempts: int | None = None):
        super().__init__(message)
        self.code = code
        self.attempts = attempts


@dataclass(frozen=True)
class ResponseError:
    code: str
    message: str


@dataclass
class QAResponse:
    request_id: str
    system_id: str
    answer: str | None = None
    structured_answer: dict[str, Any] | list[Any] | None = None
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    context_spans: list[SourceSpan] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    usage: TokenUsage | None = None
    error: ResponseError | None = None
    corpus_version: str | None = None
    index_version: str | None = None


class Assistant(Protocol):
    def answer(self, request: QARequest) -> QAResponse: ...


class Retriever(Protocol):
    def search(self, query: str, *, top_k: int,
               filters: dict | None = None) -> list[RetrievedChunk]: ...


class LLMClient(Protocol):
    def generate(self, messages: list[dict], *, model: str,
                 max_output_tokens: int, response_schema: dict | None = None) -> GenerationResult: ...
