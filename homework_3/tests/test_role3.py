import io
import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import numpy as np

from app import role3
from app.assistants.base import BaselineAssistant, RagAssistant
from app.contracts import Chunk, GenerationResult, QARequest, SourceSpan, TokenUsage
from app.llm.client import ChatClient
from app.llm.generation import AnswerGenerator
from app.retrieval.search import BM25Retriever, ChunkStore, DenseRetriever, HybridRetriever
from app.role3 import Role3Factory, build_assistant
from benchmark.runner import run
from benchmark.schema import BenchmarkItem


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

    def test_baseline_format_retry_keeps_usage_and_validates_second_response(self):
        baseline = BaselineAssistant("llm_baseline_2", AnswerGenerator(FixtureLLM(), "fixture", retry_format=True))
        invalid = GenerationResult('{"answer":"ответ"}', TokenUsage(10, 4, 14))
        valid = GenerationResult('{"answer":"нет данных","abstained":true}', TokenUsage(15, 5, 20))
        with patch.object(baseline.generator.client, "generate", side_effect=[invalid, valid]) as generate:
            response = baseline.answer(self.request)
        self.assertIsNone(response.error)
        self.assertTrue(response.abstained)
        self.assertEqual(response.usage, TokenUsage(25, 9, 34))
        self.assertEqual([step["stage"] for step in response.trace], ["generation", "format_retry", "generation"])
        self.assertIn("не прошёл проверку формата", generate.call_args.args[0][0]["content"])
        self.assertNotIn("evidence", json.loads(generate.call_args.args[0][1]["content"]))

    def test_baseline_schema_constrains_timeline_without_supplying_the_answer(self):
        baseline = BaselineAssistant("llm_baseline_2", AnswerGenerator(
            FixtureLLM(), "fixture", constrain_baseline_format=True,
        ))
        request = QARequest("timeline", "Упорядочи события", task_payload={
            "events": [{"id": "end"}, {"id": "start"}],
        })
        result = GenerationResult('{"answer":"готово","abstained":false,"structured_answer":{"order":["start","end"]}}')
        with patch.object(baseline.generator.client, "generate", return_value=result) as generate:
            response = baseline.answer(request)
        schema = generate.call_args.kwargs["response_schema"]
        order = schema["properties"]["structured_answer"]["properties"]["order"]
        self.assertEqual(order["items"]["enum"], ["end", "start"])
        self.assertEqual(response.structured_answer, {"order": ["start", "end"]})
        self.assertIsNone(response.error)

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
                    self.assertEqual(factory.store.get("runway"), self.store.get("runway"))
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

    def test_team_runner_scores_timeline_for_all_role3_systems(self):
        systems = ("dense", "hybrid_rerank", "llm_baseline_1", "llm_baseline_2", "parent_child")
        order = ["start", "finish"]
        item = BenchmarkItem(id="timeline", dataset_id="D4", split="dev", group_id="timeline",
                             question="Что произошло с ZX37?",
                             task_payload={"events": [{"id": "finish"}, {"id": "start"}]},
                             reference_structured={"order": order}, review_status="approved")
        item.validate(require_review=True)

        def completion(messages, **kwargs):
            self.assertIn('{"order":', messages[0]["content"])
            request = json.loads(messages[-1]["content"])
            self.assertEqual(request["task_payload"], item.task_payload)
            records = request.get("evidence", [])
            answer = "Восстановлен порядок событий."
            citations = [{"source_ids": [records[0]["id"]]}] if records else []
            # Keep accepting the previous response format so its cached results remain usable.
            value = {"answer": answer, "abstained": False, "structured_answer": order, "citations": citations}
            return GenerationResult(json.dumps(value))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "chunks.jsonl"
            path.write_text("\n".join(json.dumps(asdict(chunk)) for chunk in self.store.chunks.values()))
            (root / "manifest.json").write_text(json.dumps({"corpus_version": "test-corpus"}))
            env = {"QA_LLM_BASE_URL": "https://example.invalid/v1", "QA_LLM_MODEL": "fixture-1",
                   "QA_BASELINE_2_MODEL": "fixture-2", "QA_CHUNKS_PATH": str(path), "QA_CACHE_DIR": ""}
            self.addCleanup(role3._benchmark_factory.cache_clear)
            with (patch.dict(os.environ, env, clear=True),
                  patch("app.role3.E5Encoder", return_value=FixtureEncoder()) as encoder,
                  patch("app.role3.CrossEncoderReranker", return_value=FixtureReranker()),
                  patch.object(ChatClient, "generate", side_effect=completion)):
                manifest = run([item], systems, role3, root, run_id="role3-test")
                encoder.assert_called_once()
            rows = [json.loads(line) for line in (root / manifest["files"]["scores"]).read_text().splitlines()]
            self.assertEqual({row["system_id"] for row in rows}, set(systems))
            self.assertTrue(all(not row["error"] and row["timeline_exact_order"] == 1 for row in rows))
            predictions = [json.loads(line) for line in (root / manifest["files"]["predictions"]).read_text().splitlines()]
            self.assertEqual([prediction["corpus_version"] for prediction in predictions],
                             ["test-corpus", "test-corpus", None, None, "test-corpus"])
            for prediction in predictions:
                if prediction["corpus_version"]:
                    self.assertEqual(prediction["citations"][0]["claim"], prediction["answer"])

    def test_timeline_with_non_list_order_becomes_a_response_error(self):
        request = QARequest("timeline", "Что произошло?", task_payload={"events": [{"id": "first"}]})
        response = {"answer": "Порядок событий", "abstained": False, "structured_answer": {"order": None}}
        client = FixtureLLM()
        with patch.object(client, "generate", return_value=GenerationResult(json.dumps(response))):
            result = BaselineAssistant("llm_baseline_1", AnswerGenerator(client, "fixture")).answer(request)
        self.assertEqual(result.error.code, "answer_format")
        self.assertIsNone(result.structured_answer)

    def test_provider_retry_cache_usage_and_authentication(self):
        payload = {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}
        args = {"model": "test-model", "max_output_tokens": 60}
        messages = [{"role": "user", "content": "вопрос"}]
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / "llm.sqlite3"
            options = {"cache_path": cache, "token_field": "max_completion_tokens", "json_mode": True}
            chat = ChatClient("https://example.invalid/v1", api_key="test-key", **options)
            rate_limit = HTTPError(chat.endpoint, 429, "rate limit", {}, io.BytesIO())
            responses = [rate_limit, io.BytesIO(json.dumps(payload).encode())]
            with patch.object(chat._opener, "open", side_effect=responses) as http:
                with patch("app.llm.client.time.sleep"):
                    result = chat.generate(messages, **args)
                sent = http.call_args.args[0]
                self.assertEqual(sent.full_url, "https://example.invalid/v1/chat/completions")
                self.assertEqual(sent.get_header("Authorization"), "Bearer test-key")
                payload_sent = json.loads(sent.data)
                self.assertEqual(payload_sent["max_completion_tokens"], 60)
                self.assertEqual(payload_sent["response_format"], {"type": "json_object"})
                self.assertEqual(result.attempts, 2)
                self.assertEqual(result.usage.total_tokens, 10)
            next_client = ChatClient("https://example.invalid/v1", **options)
            with patch.object(next_client._opener, "open") as http:
                cached = next_client.generate(messages, **args)
                self.assertTrue(cached.cached)
                self.assertEqual(cached.usage.total_tokens, 10)
                http.assert_not_called()
