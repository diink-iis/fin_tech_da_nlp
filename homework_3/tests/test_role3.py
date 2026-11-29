import io
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from app.assistants.base import BaselineAssistant, RagAssistant
from app.contracts import Chunk, GenerationResult, QARequest, SourceSpan
from app.llm.client import ChatClient
from app.llm.generation import AnswerGenerator
from app.retrieval.search import BM25Retriever, ChunkStore, DenseRetriever, HybridRetriever
from app.role3 import Role3Factory, build_assistant


def chunk(key, page, text):
    return Chunk(key, key, ("Findings",), None, text, (SourceSpan(key, page, 0, len(text)),))


class FixtureEncoder:
    identity = "fixture-encoder"

    def encode_passages(self, texts):
        return np.array([[1, 0] if "weather" in text else [0, 1] for text in texts])

    def encode_queries(self, texts):
        return np.array([[1, 0] for _ in texts])


class FixtureReranker:
    def score(self, query, passages):
        return [10 if "ZX37" in passage and "ZX37" in query else 0 for passage in passages]


class FixtureLLM:
    def __init__(self, source="S1"):
        self.source = source
        self.calls = []

    def generate(self, messages, *, model, max_output_tokens):
        request = json.loads(messages[-1]["content"])
        self.calls.append((model, request))
        evidence = request.get("evidence")
        answer = evidence[0]["text"] if evidence else "По памяти."
        citations = [{"claim": answer, "source_ids": [self.source]}] if evidence else []
        return GenerationResult(json.dumps({"answer": answer, "abstained": False, "citations": citations}))


class Role3Test(unittest.TestCase):
    def setUp(self):
        self.store = ChunkStore([chunk("weather", 3, "The weather was cloudy."),
                                 chunk("runway", 8, "Flight ZX37 landed on runway 14.")])
        self.dense = DenseRetriever(self.store, FixtureEncoder())
        self.lexical = BM25Retriever(self.store)
        self.request = QARequest("test-1", "Что произошло с ZX37?")

    def rag(self, system, search, llm, **limits):
        return RagAssistant(system, search, self.store, AnswerGenerator(llm, "fixture", **limits),
                            corpus_version="fixture-corpus", index_version="fixture-index", top_k=1)

    def test_hybrid_uses_exact_number_and_reranks_to_matching_page(self):
        self.assertEqual(self.lexical.search(self.request.question, top_k=1)[0].chunk_id, "runway")
        llm = FixtureLLM()
        simple = self.rag("dense", self.dense, llm).answer(self.request)
        hybrid = HybridRetriever(self.store, self.dense, self.lexical, FixtureReranker(), candidates=2)
        result = self.rag("hybrid_rerank", hybrid, llm).answer(self.request)
        self.assertEqual(simple.retrieved_chunks[0].chunk_id, "weather")
        self.assertIsNone(result.error)
        self.assertEqual(result.retrieved_chunks[0].chunk_id, "runway")
        self.assertEqual(result.citations[0].spans[0].pdf_page, 8)
        self.assertEqual(result.context_spans, list(result.citations[0].spans))
        self.assertEqual({hit["stage"] for hit in result.trace[0]["intermediate_hits"]}, {"dense", "bm25", "rrf"})
        filtered = hybrid.search("ZX37", top_k=2, filters={"doc_id": "weather"})
        self.assertEqual([hit.chunk_id for hit in filtered], ["weather"])

    def test_bad_citation_is_an_error_but_empty_context_is_an_abstention(self):
        client = FixtureLLM(source="S99")
        invalid = self.rag("dense", self.dense, client).answer(self.request)
        self.assertEqual(invalid.error.code, "answer_format")
        self.assertFalse(invalid.abstained)
        self.assertTrue(invalid.context_spans)
        empty = self.rag("dense", self.dense, client, max_context_units=20).answer(self.request)
        self.assertTrue(empty.abstained)
        self.assertIsNone(empty.error)
        self.assertEqual(empty.context_spans, [])
        self.assertEqual(len(client.calls), 1)

    def test_baselines_use_different_models_without_context(self):
        client = FixtureLLM()
        for idx in (1, 2):
            assistant = BaselineAssistant(f"llm_baseline_{idx}", AnswerGenerator(client, f"model-{idx}"))
            result = assistant.answer(self.request)
            self.assertEqual(result.retrieved_chunks, [])
            self.assertIsNone(result.corpus_version)
        self.assertEqual([model for model, _ in client.calls], ["model-1", "model-2"])
        self.assertTrue(all("evidence" not in request for _, request in client.calls))
        with self.assertRaisesRegex(ValueError, "different model IDs"):
            build_assistant("llm_baseline_2", env={"QA_LLM_MODEL": "same", "QA_BASELINE_2_MODEL": "same"})

    def test_suite_loads_retrieval_only_when_needed_and_shares_dense_index(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "chunks.jsonl"
            path.write_text("\n".join(json.dumps(asdict(item)) for item in self.store.chunks.values()))
            env = {"QA_LLM_BASE_URL": "https://example.invalid/v1", "QA_LLM_MODEL": "fixture-1",
                   "QA_BASELINE_2_MODEL": "fixture-2", "QA_CACHE_DIR": ""}
            factory = Role3Factory(chunks_path=path, corpus_version="fixture-corpus", env=env)
            with patch("app.role3.E5Encoder", return_value=FixtureEncoder()) as encoder:
                with patch("app.role3.CrossEncoderReranker", return_value=FixtureReranker()) as reranker:
                    factory.build_assistant("llm_baseline_2")
                    encoder.assert_not_called()
                    reranker.assert_not_called()
                    team_search = factory.retriever("dense")
                    a1 = factory.build_assistant("dense")
                    a2 = factory.build_assistant("hybrid_rerank")
                    self.assertIs(a1.retriever, team_search)
                    self.assertIs(a2.retriever.dense, team_search)
                    self.assertEqual(a1.index_version, a2.index_version)
                    encoder.assert_called_once()
                    reranker.assert_called_once()

    def test_provider_retry_cache_usage_and_authentication(self):
        payload = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
        args = {"model": "test-model", "max_output_tokens": 60}
        messages = [{"role": "user", "content": "вопрос"}]
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "llm.sqlite3"
            options = {"cache_path": cache, "token_field": "max_completion_tokens"}
            chat = ChatClient("https://example.invalid/v1", api_key="test-key", **options)
            rate_limit = HTTPError(chat.endpoint, 429, "rate limit", {}, io.BytesIO())
            responses = [rate_limit, io.BytesIO(json.dumps(payload).encode())]
            with patch.object(chat._opener, "open", side_effect=responses) as http:
                with patch("app.llm.client.time.sleep"):
                    result = chat.generate(messages, **args)
                sent = http.call_args.args[0]
                self.assertEqual(sent.full_url, "https://example.invalid/v1/chat/completions")
                self.assertEqual(sent.get_header("Authorization"), "Bearer test-key")
                self.assertEqual(json.loads(sent.data)["max_completion_tokens"], 60)
                self.assertEqual(result.attempts, 2)
                self.assertEqual(result.usage.total_tokens, 10)
            next_client = ChatClient("https://example.invalid/v1", **options)
            with patch.object(next_client._opener, "open") as http:
                cached = next_client.generate(messages, **args)
                self.assertTrue(cached.cached)
                self.assertEqual(cached.usage.total_tokens, 10)
                http.assert_not_called()
