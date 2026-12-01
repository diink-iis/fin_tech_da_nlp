import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from app.assistants.advanced import AdvancedAssistant
from app.contracts import Chunk, GenerationResult, QAError, QARequest, RetrievedChunk, SourceSpan, TokenUsage
from app.llm.generation import AnswerGenerator
from app.retrieval.search import ChunkStore
from app.role3 import Role3Factory
from test_role3 import FixtureEncoder, FixtureReranker


def make_chunk(key, text, page, parent=None, doc="report", start=0):
    return Chunk(key, doc, ("Findings",), parent, text,
                 (SourceSpan(doc, page, start, start + len(text)),))


class Search:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def search(self, query, *, top_k, filters=None):
        self.calls.append(query)
        return [RetrievedChunk(key, i, 1 / i, "fixture")
                for i, key in enumerate(self.mapping.get(query, []), 1)][:top_k]


class LLM:
    def __init__(self, *controls):
        self.controls = list(controls)
        self.calls = []

    def generate(self, messages, *, model, max_output_tokens):
        body = json.loads(messages[-1]["content"])
        self.calls.append(body)
        if 'Верни один JSON-объект без Markdown' in messages[0]["content"]:
            answer = body["evidence"][0]["text"]
            value = {"answer": answer, "abstained": False, "citations": [{"claim": answer, "source_ids": ["S1"]}]}
        else:
            value = self.controls.pop(0)
        if isinstance(value, Exception):
            raise value
        return GenerationResult(json.dumps(value), TokenUsage(10, 5, 15))


class Role4Tests(unittest.TestCase):
    def setUp(self):
        self.parent = make_chunk("p", "Evidence A. Additional context.", 1)
        self.a = make_chunk("a", "Evidence A.", 1, "p")
        self.b = make_chunk("b", "Evidence B.", 2)
        self.store = ChunkStore([self.a, self.b])
        self.req = QARequest("id", "question")

    def build(self, system, search, llm, *, budget=12000, **kw):
        return AdvancedAssistant(system, search, self.store, AnswerGenerator(llm, "mock", max_context_units=budget),
                                 corpus_version="fixture", index_version="fixture-index", parents=[self.parent], **kw)

    def test_parent_expansion_and_citation(self):
        r = self.build("parent_child", Search({"question": ["a", "b"]}), LLM()).answer(self.req)
        self.assertIsNone(r.error)
        self.assertEqual(r.retrieved_chunks[0].chunk_id, "a")
        self.assertEqual(r.citations[0].chunk_id, "p")
        self.assertIn(self.parent.spans[0], r.context_spans)
        self.assertEqual(r.usage.total_tokens, 15)

    def test_parent_fallback_budget(self):
        r = self.build("parent_child", Search({"question": ["a"]}), LLM(), budget=105).answer(self.req)
        self.assertIsNone(r.error)
        self.assertEqual(r.citations[0].chunk_id, "a")

    def test_missing_parent_falls_back_to_child(self):
        assistant = AdvancedAssistant("parent_child", Search({"question": ["a"]}), self.store,
                                      AnswerGenerator(LLM(), "mock"), corpus_version="fixture", index_version="fixture")
        r = assistant.answer(self.req)
        self.assertIsNone(r.error)
        self.assertEqual(r.citations[0].chunk_id, "a")
        self.assertIn("no_valid_parent", [t.get("reason") for t in r.trace])

    def test_multi_hop_coverage_dedup_and_usage(self):
        llm = LLM({"queries": ["part 1", "part 2", "part 1"]})
        search = Search({"part 1": ["a", "b"], "part 2": ["b", "a"]})
        r = self.build("multi_hop", search, llm, top_k=2).answer(self.req)
        self.assertIsNone(r.error)
        self.assertEqual(search.calls, ["part 1", "part 2"])
        self.assertEqual([h.chunk_id for h in r.retrieved_chunks], ["a", "b"])
        self.assertEqual(len(r.context_spans), 2)
        self.assertEqual(r.usage.total_tokens, 30)

    def test_verified_retries_once_and_uses_both_sources(self):
        llm = LLM({"sufficient": False, "rewrite": "missing"}, {"sufficient": True, "rewrite": None})
        search = Search({"question": ["a"], "missing": ["b"]})
        r = self.build("verified_retrieval", search, llm).answer(self.req)
        self.assertIsNone(r.error)
        self.assertFalse(r.abstained)
        self.assertEqual(search.calls, ["question", "missing"])
        self.assertEqual(len(r.context_spans), 2)
        self.assertEqual(r.usage.total_tokens, 45)

    def test_retry_can_replace_initial_hit_at_top_k_one(self):
        llm = LLM({"sufficient": False, "rewrite": "missing"}, {"sufficient": True, "rewrite": None})
        r = self.build("verified_retrieval", Search({"question": ["a"], "missing": ["b"]}), llm, top_k=1).answer(self.req)
        self.assertIsNone(r.error)
        self.assertEqual(r.retrieved_chunks[0].chunk_id, "b")

    def test_verified_refusal_not_api_error(self):
        llm = LLM({"sufficient": False, "rewrite": "missing"}, {"sufficient": False, "rewrite": "again"})
        search = Search({"question": ["a"]})
        r = self.build("verified_retrieval", search, llm).answer(self.req)
        self.assertTrue(r.abstained)
        self.assertIsNone(r.error)
        self.assertEqual(len(llm.calls), 2)
        self.assertEqual(len(search.calls), 2)
        self.assertEqual(r.usage.total_tokens, 30)

    def test_malformed_control_and_network_error_are_errors(self):
        for value, code in [({"queries": []}, "control_format"), (QAError("llm_network", "failed"), "llm_network")]:
            r = self.build("multi_hop", Search({}), LLM(value)).answer(self.req)
            self.assertEqual(r.error.code, code)
            self.assertFalse(r.abstained)

    def test_no_evidence_cannot_be_approved(self):
        r = self.build("verified_retrieval", Search({}), LLM({"sufficient": True, "rewrite": None})).answer(self.req)
        self.assertTrue(r.abstained)
        self.assertIsNone(r.error)
        self.assertEqual(r.context_spans, [])

    def test_factory_builds_all_advanced_using_shared_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            chunks = Path(tmp) / "chunks.jsonl"
            parents = Path(tmp) / "parents.jsonl"
            chunks.write_text("\n".join(json.dumps(asdict(c)) for c in self.store.chunks.values()))
            parents.write_text(json.dumps(asdict(self.parent)))
            env = {"QA_LLM_BASE_URL": "https://example.invalid/v1", "QA_LLM_MODEL": "mock", "QA_CACHE_DIR": ""}
            factory = Role3Factory(chunks_path=chunks, corpus_version="fixture", env=env, parents_path=parents)
            with patch("app.role3.E5Encoder", return_value=FixtureEncoder()) as encoder, patch("app.role3.CrossEncoderReranker", return_value=FixtureReranker()):
                a3 = factory.build_assistant("parent_child")
                a4 = factory.build_assistant("multi_hop")
                a5 = factory.build_assistant("verified_retrieval")
                self.assertIs(a3.retriever, factory.retriever("dense"))
                self.assertIs(a4.retriever, a5.retriever)
                self.assertEqual(a3.parents["p"], self.parent)
                self.assertNotEqual(a3.index_version, factory.index_version)
                encoder.assert_called_once()
