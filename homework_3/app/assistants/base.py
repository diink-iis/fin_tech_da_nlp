import time
from dataclasses import asdict

from ..contracts import QAError, QARequest, QAResponse, ResponseError, Retriever
from ..llm.generation import AnswerGenerator
from ..retrieval.search import ChunkStore, HybridRetriever


class BaselineAssistant:
    def __init__(self, system_id: str, generator: AnswerGenerator):
        self.system_id = system_id
        self.generator = generator

    def answer(self, request: QARequest) -> QAResponse:
        start = time.perf_counter()
        response = QAResponse(request.request_id, self.system_id)
        try:
            _validate_request(request)
            self.generator.fill(response, request)
        except QAError as exc:
            _set_error(response, exc)
        response.latency_ms = (time.perf_counter() - start) * 1000
        return response


class RagAssistant:
    def __init__(self, system_id: str, retriever: Retriever, store: ChunkStore,
                 generator: AnswerGenerator, *, corpus_version: str, index_version: str,
                 top_k: int = 6):
        if top_k < 1 or isinstance(retriever, HybridRetriever) and top_k > retriever.candidates:
            raise ValueError("Invalid final retrieval limit")
        self.system_id = system_id
        self.retriever = retriever
        self.store = store
        self.generator = generator
        self.corpus_version = corpus_version
        self.index_version = index_version
        self.top_k = top_k

    def answer(self, request: QARequest) -> QAResponse:
        start = time.perf_counter()
        response = QAResponse(request.request_id, self.system_id, corpus_version=self.corpus_version,
                              index_version=self.index_version)
        try:
            _validate_request(request)
            if isinstance(self.retriever, HybridRetriever):
                hits, stages = self.retriever.search_with_stages(request.question, top_k=self.top_k)
            else:
                hits, stages = self.retriever.search(request.question, top_k=self.top_k), []
            response.retrieved_chunks = hits
            response.trace.append({"stage": "retrieval", "query": request.question,
                                   "intermediate_hits": [asdict(hit) for hit in stages]})
            self.generator.fill(response, request, chunks=(self.store.get(hit.chunk_id) for hit in hits))
        except QAError as exc:
            _set_error(response, exc)
        response.latency_ms = (time.perf_counter() - start) * 1000
        return response


def _validate_request(request: QARequest) -> None:
    if not request.question.strip():
        raise QAError("invalid_request", "Question must not be empty")


def _set_error(response: QAResponse, exc: QAError) -> None:
    response.error = ResponseError(exc.code, str(exc))
    response.trace.append({"stage": "error", "code": exc.code, "attempts": exc.attempts})
