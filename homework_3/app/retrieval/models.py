import numpy as np

from ..contracts import QAError

E5_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class E5Encoder:
    def __init__(self, model: str = E5_MODEL, *, revision: str | None = None,
                 device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, revision=revision, device=device,
                                         trust_remote_code=False)
        self.identity = f"e5:{model}:{revision or 'unversioned'}:{device}"

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        try:
            return self.model.encode([prefix + text for text in texts], convert_to_numpy=True,
                                     show_progress_bar=False)
        except (ValueError, RuntimeError) as exc:
            raise QAError("embedding_failed", f"Embedding inference failed ({type(exc).__name__})") from None

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "query: ")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage: ")


class CrossEncoderReranker:
    def __init__(self, model: str = RERANKER_MODEL, *, revision: str | None = None,
                 device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, revision=revision, device=device, trust_remote_code=False,
                                  max_length=512)

    def score(self, query: str, passages: list[str]) -> list[float]:
        try:
            scores = self.model.predict([(query, passage) for passage in passages],
                                        show_progress_bar=False)
        except (ValueError, RuntimeError) as exc:
            raise QAError("reranker_failed", f"Reranker inference failed ({type(exc).__name__})") from None
        return np.asarray(scores, dtype=float).reshape(-1).tolist()
