import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol
from unicodedata import normalize

import numpy as np

from ..contracts import Chunk, QAError, RetrievedChunk, Retriever


class Encoder(Protocol):
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> Sequence[float]: ...


def normalize_vectors(vectors: np.ndarray, rows: int) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != rows or matrix.shape[1] == 0:
        raise QAError("embedding_shape", "Unexpected number or dimension of embeddings")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0) or not np.isfinite(norms).all():
        raise QAError("embedding_values", "Invalid embeddings: expected finite nonzero vectors")
    return matrix / norms


class ChunkStore:
    def __init__(self, chunks: Sequence[Chunk]):
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        if not self.chunks or len(self.chunks) != len(chunks):
            raise ValueError("The corpus must contain chunks with unique IDs")

    def get(self, chunk_id: str) -> Chunk:
        return self.chunks[chunk_id]

    def allowed(self, filters: dict | None = None) -> set[str]:
        if not filters:
            return set(self.chunks)
        if set(filters) != {"doc_id"}:
            raise ValueError("Only doc_id filters are supported")
        raw = filters["doc_id"]
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, (list, tuple, set)) or not all(isinstance(x, str) for x in raw):
            raise ValueError("doc_id must contain a document ID or a list of IDs")
        ids = set(raw)
        return {key for key, chunk in self.chunks.items() if chunk.doc_id in ids}


def _rank(scores: dict[str, float], stage: str, top_k: int) -> list[RetrievedChunk]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
    return [RetrievedChunk(chunk_id, rank, score, stage)
            for rank, (chunk_id, score) in enumerate(ordered, 1)]


class DenseRetriever:
    def __init__(self, store: ChunkStore, encoder: Encoder, *,
                 cache_dir: Path | None = None, encoder_id: str | None = None):
        self.store = store
        self.encoder = encoder
        self.ids = tuple(sorted(store.chunks))
        passages = [store.get(key).text for key in self.ids]
        if cache_dir is None:
            self.matrix = normalize_vectors(encoder.encode_passages(passages), len(passages))
            return
        if not encoder_id:
            raise ValueError("Specify the encoder identity to cache the index")
        identity = json.dumps(["dense-v1", encoder_id, self.ids, passages], ensure_ascii=False).encode()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"{hashlib.sha256(identity).hexdigest()}.npy"
        try:
            self.matrix = normalize_vectors(np.load(cache, allow_pickle=False), len(passages))
        except (FileNotFoundError, ValueError, EOFError, QAError):
            self.matrix = normalize_vectors(encoder.encode_passages(passages), len(passages))
            with NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
                temp_path = Path(tmp.name)
                try:
                    np.save(tmp, self.matrix, allow_pickle=False)
                    tmp.flush()
                    os.replace(temp_path, cache)
                finally:
                    temp_path.unlink(missing_ok=True)

    def search(self, query: str, *, top_k: int,
               filters: dict | None = None) -> list[RetrievedChunk]:
        allowed = self.store.allowed(filters)
        if not query.strip() or not allowed:
            return _rank({}, "dense", top_k)
        vector = normalize_vectors(self.encoder.encode_queries([query]), 1)[0]
        if vector.size != self.matrix.shape[1]:
            raise QAError("embedding_shape", "Query and index embeddings have different dimensions")
        similarities = self.matrix @ vector
        return _rank({key: float(score) for key, score in zip(self.ids, similarities)
                      if key in allowed}, "dense", top_k)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", normalize("NFKC", text).casefold())


class BM25Retriever:
    def __init__(self, store: ChunkStore):
        self.store = store
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        self.lengths: dict[str, int] = {}
        for key, chunk in store.chunks.items():
            tokens = _tokens(chunk.text)
            self.lengths[key] = len(tokens)
            for token, frequency in Counter(tokens).items():
                self.postings[token][key] = frequency
        self.avg_length = max(1.0, sum(self.lengths.values()) / len(self.lengths))

    def search(self, query: str, *, top_k: int,
               filters: dict | None = None) -> list[RetrievedChunk]:
        allowed = self.store.allowed(filters)
        scores: dict[str, float] = defaultdict(float)
        for token in dict.fromkeys(_tokens(query)):
            postings = self.postings.get(token, {})
            df = len(postings)
            idf = math.log1p((len(self.lengths) - df + 0.5) / (df + 0.5))
            for key, tf in postings.items():
                if key in allowed:
                    length_factor = 0.25 + 0.75 * self.lengths[key] / self.avg_length
                    scores[key] += idf * (2.5 * tf) / (tf + 1.5 * length_factor)
        return _rank(scores, "bm25", top_k)


class HybridRetriever:
    def __init__(self, store: ChunkStore, dense: Retriever, lexical: Retriever,
                 reranker: Reranker, *, candidates: int = 24, rrf_k: int = 60):
        if candidates < 1 or rrf_k < 1:
            raise ValueError("Candidate and RRF limits must be positive")
        self.store = store
        self.dense = dense
        self.lexical = lexical
        self.reranker = reranker
        self.candidates = candidates
        self.rrf_k = rrf_k

    def search(self, query: str, *, top_k: int,
               filters: dict | None = None) -> list[RetrievedChunk]:
        hits, _ = self.search_with_stages(query, top_k=top_k, filters=filters)
        return hits

    def search_with_stages(self, query: str, *, top_k: int, filters: dict | None = None
                           ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        if not 1 <= top_k <= self.candidates:
            raise ValueError("top_k must be between 1 and the hybrid candidate limit")
        dense = self.dense.search(query, top_k=self.candidates, filters=filters)
        lexical = self.lexical.search(query, top_k=self.candidates, filters=filters)
        scores: dict[str, float] = defaultdict(float)
        for hit in dense + lexical:
            scores[hit.chunk_id] += 1 / (self.rrf_k + hit.rank)
        fused = _rank(scores, "rrf", self.candidates)
        if not fused:
            return [], []
        passages = [self.store.get(hit.chunk_id).text for hit in fused]
        rescored = [float(score) for score in self.reranker.score(query, passages)]
        if len(rescored) != len(fused) or not all(math.isfinite(score) for score in rescored):
            raise QAError("reranker_response", "The reranker did not return one finite score per passage")
        # For score ties preserve the previous (RRF) ranking.
        ordered = sorted(zip(fused, rescored), key=lambda pair: -pair[1])[:top_k]
        final = [RetrievedChunk(hit.chunk_id, rank, score, "rerank")
                 for rank, (hit, score) in enumerate(ordered, 1)]
        return final, dense + lexical + fused
