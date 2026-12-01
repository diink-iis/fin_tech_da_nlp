"""Integration checks of role 5: registry, UI helpers, results, and the real corpus files."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import check, role3
from app.assistants.base import RagAssistant
from app.config import ROOT, load_settings, read_env_file
from app.contracts import Chunk, GenerationResult, SourceSpan, TokenUsage
from app.registry import SPECS, SYSTEM_SPECS, Registry
from app.results import list_runs, list_saved, response_from_dict, save_answer
from app.view import PageStore, citation_views, retrieved_views, status_of

PAGES = {
    ("doc_a", 1): "Report A title page.",
    ("doc_a", 2): "Probable cause: the loss of thrust in both engines after bird strikes.",
    ("doc_b", 1): "Weather was clear. The airplane overran runway 13.",
}


class FixtureEncoder:
    identity = "fixture-encoder"

    def encode_passages(self, texts):
        return np.array([[1.0, 0.1] if "cause" in text else [0.1, 1.0] for text in texts])

    def encode_queries(self, texts):
        return np.array([[1.0, 0.0] for _ in texts])


class FixtureReranker:
    def score(self, query, passages):
        return [1.0 if "runway" in passage else 0.0 for passage in passages]


class FixtureChat:
    """Stands in for the provider client: cites the first evidence source."""
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def generate(self, messages, *, model, max_output_tokens):
        body = json.loads(messages[-1]["content"])
        system = messages[0]["content"]
        if "поисковых запроса" in system:  # A4 decomposition
            return GenerationResult(json.dumps({"queries": [body["question"], "runway overrun"]}), TokenUsage(3, 2, 5))
        if "достаточно ли evidence" in system:  # A5 sufficiency check
            return GenerationResult(json.dumps({"sufficient": True, "rewrite": None}), TokenUsage(3, 2, 5))
        FixtureChat.calls.append((model, body))
        evidence = body.get("evidence")
        answer = evidence[0]["text"] if evidence else "Ответ по памяти модели."
        citations = [{"claim": answer, "source_ids": ["S1"]}] if evidence else []
        return GenerationResult(json.dumps({"answer": answer, "abstained": False, "citations": citations}),
                                TokenUsage(10, 5, 15))


def write_fixture(root: Path) -> None:
    data = root / "data"
    data.mkdir()
    manifest = {"corpus_version": "fixture-v1", "documents": [
        {"doc_id": "doc_a", "title": "Flight A", "source_url": "https://example.org/a.pdf",
         "report_number": "AAR-01/01", "pdf_page_count": 2},
        {"doc_id": "doc_b", "title": "Flight B", "source_url": "https://example.org/b.pdf",
         "report_number": "AAR-02/02", "pdf_page_count": 1}]}
    (data / "manifest.json").write_text(json.dumps(manifest))
    with (data / "pages.jsonl").open("w") as handle:
        for (doc_id, page), text in PAGES.items():
            handle.write(json.dumps({"doc_id": doc_id, "pdf_page": page, "printed_page": None,
                                     "text": text, "extraction_method": "fixture"}) + "\n")
    children, parents = [], []
    for (doc_id, page), text in PAGES.items():
        span = SourceSpan(doc_id, page, 0, len(text))
        parent_id = f"{doc_id}:p{page}:s"
        children.append(Chunk(f"{doc_id}:p{page}:c", doc_id, ("Findings",), parent_id, text, (span,)))
        parents.append(Chunk(parent_id, doc_id, ("Findings",), None, text, (span,)))
    for name, rows in (("chunks.jsonl", children), ("parents.jsonl", parents)):
        (data / name).write_text("\n".join(json.dumps(asdict(row)) for row in rows) + "\n")


LLM_ENV = {"QA_LLM_BASE_URL": "https://llm.example.invalid/v1", "QA_LLM_MODEL": "model-main",
           "QA_BASELINE_2_MODEL": "model-other", "QA_CACHE_DIR": ""}


class IntegrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        write_fixture(self.root)
        for target, value in (("app.role3.E5Encoder", FixtureEncoder),
                              ("app.role3.CrossEncoderReranker", FixtureReranker),
                              ("app.role3.ChatClient", FixtureChat)):
            patcher = patch(target, lambda *a, _v=value, **k: _v())
            patcher.start()
            self.addCleanup(patcher.stop)
        FixtureChat.calls = []

    def registry(self, env=None, extensions=()):
        env = dict(LLM_ENV if env is None else env)
        return Registry(load_settings(env, root=self.root), env, extensions=extensions)

    def test_all_seven_systems_are_declared_once(self):
        self.assertEqual([spec.code for spec in SYSTEM_SPECS], ["A1", "A2", "A3", "A4", "A5", "B1", "B2"])
        self.assertEqual(len(SPECS), 7)
        self.assertLessEqual(set(role3.SYSTEMS), set(SPECS))
        self.assertEqual(sum(spec.kind == "rag" and spec.required for spec in SYSTEM_SPECS), 3)
        self.assertEqual(sum(spec.kind == "baseline" for spec in SYSTEM_SPECS), 2)

    def test_status_explains_missing_configuration_without_loading_models(self):
        registry = self.registry(env={"QA_CACHE_DIR": ""})
        dense = registry.status("dense")
        self.assertFalse(dense.available)
        self.assertIn("QA_LLM_BASE_URL", dense.reason)
        self.assertTrue(dense.searchable)
        self.assertIn("QA_LLM_BASE_URL", registry.status("parent_child").reason)
        self.assertFalse(registry.status("parent_child").searchable)
        same = self.registry(env={**LLM_ENV, "QA_BASELINE_2_MODEL": "model-main"})
        self.assertIn("разные модели", same.status("llm_baseline_2").reason)
        self.assertTrue(all(self.registry().status(key).available
                            for key in ("dense", "hybrid_rerank", "llm_baseline_1", "llm_baseline_2")))

    def test_unavailable_system_returns_an_error_response_instead_of_raising(self):
        registry = self.registry(env={"QA_CACHE_DIR": ""})
        for system_id in ("dense", "parent_child", "llm_baseline_2"):
            response = registry.ask(system_id, "Что случилось?")
            self.assertEqual(response.error.code, "system_unavailable")
            self.assertEqual(status_of(response)[0], "error")
            self.assertFalse(response.abstained)

    def test_rag_answer_opens_the_cited_pdf_page_with_the_exact_fragment(self):
        registry = self.registry()
        for system_id, expected_doc in (("dense", "doc_a"), ("hybrid_rerank", "doc_b")):
            response = registry.ask(system_id, "Какова вероятная причина?")
            self.assertIsNone(response.error, response.error)
            self.assertEqual(response.corpus_version, "fixture-v1")
            views = citation_views(response, registry.settings, PageStore(registry.settings.pages_path),
                                   registry.lookup_chunk)
            self.assertEqual(views[0].doc_id, expected_doc)
            page = views[0].pages[0]
            self.assertEqual(views[0].urls[0], f"https://example.org/{expected_doc[-1]}.pdf#page={page}")
            self.assertEqual(views[0].text, PAGES[(expected_doc, page)])
            self.assertEqual(views[0].claims, [response.answer])
        hits = registry.search("dense", "причина", top_k=2)
        shown = retrieved_views(hits, registry.settings, PageStore(registry.settings.pages_path),
                                registry.lookup_chunk)
        self.assertEqual([view.rank for view in shown], [1, 2])

    def test_role4_systems_answer_through_registry_with_parent_sections(self):
        registry = self.registry()
        pages = PageStore(registry.settings.pages_path)
        for system_id, stage in (("parent_child", "parent_expansion"), ("multi_hop", "subqueries"),
                                 ("verified_retrieval", "verification_decision")):
            self.assertTrue(registry.status(system_id).available)
            response = registry.ask(system_id, "Какова вероятная причина?")
            self.assertIsNone(response.error, response.error)
            self.assertIn(stage, [step.get("stage") for step in response.trace])
            views = citation_views(response, registry.settings, pages, registry.lookup_chunk)
            self.assertTrue(views)
            self.assertEqual(views[0].text, PAGES[(views[0].doc_id, views[0].pages[0])])
        a3 = registry.ask("parent_child", "Какова вероятная причина?")
        expansion = [step for step in a3.trace if step.get("stage") == "parent_expansion"]
        self.assertEqual(expansion[0]["reason"], "expanded")  # parents.jsonl reached A3 via settings
        self.assertTrue(a3.citations[0].chunk_id.endswith(":s"))
        self.assertIsNotNone(registry.lookup_chunk(a3.citations[0].chunk_id))
        self.assertEqual(registry.ask("multi_hop", "Q").usage.total_tokens, 20)  # control + answer calls

    def test_baselines_use_two_models_and_no_documents(self):
        registry = self.registry()
        for system_id in ("llm_baseline_1", "llm_baseline_2"):
            response = registry.ask(system_id, "Что случилось с рейсом?")
            self.assertIsNone(response.error)
            self.assertEqual(response.citations, [])
            self.assertIsNone(response.corpus_version)
        self.assertEqual([model for model, _ in FixtureChat.calls], ["model-main", "model-other"])
        self.assertTrue(all("evidence" not in body for _, body in FixtureChat.calls))

    def test_role4_extension_registers_a_system_with_shared_index_and_generator(self):
        def register(registry):
            def build(ctx, sid):
                self.assertEqual(ctx.parents.get("doc_a:p2:s").parent_id, None)
                return RagAssistant(sid, ctx.factory.retriever("dense"), ctx.factory.store,
                                    ctx.generator(sid, ["parent-v1"]), corpus_version=ctx.corpus_version,
                                    index_version=ctx.factory.index_version)
            registry.add_builder("parent_child", build)

        good = types.ModuleType("fixture_role4")
        good.register = register
        broken = types.ModuleType("fixture_broken")
        broken.register = lambda registry: registry.add_builder("not_a_system", lambda ctx, sid: None)
        with patch.dict(sys.modules, {"fixture_role4": good, "fixture_broken": broken}):
            registry = self.registry(extensions=("fixture_role4", "fixture_broken", "fixture_absent"))
        self.assertTrue(registry.status("parent_child").available)
        self.assertEqual(list(registry.extension_errors), ["fixture_broken"])
        response = registry.ask("parent_child", "Какова вероятная причина?")
        self.assertIsNone(response.error)
        self.assertEqual(response.system_id, "parent_child")
        self.assertTrue(response.citations)

    def test_crashing_assistant_is_recorded_as_error(self):
        registry = self.registry()

        class Crashing:
            def answer(self, request):
                raise RuntimeError("boom")

        registry.add_builder("multi_hop", lambda ctx, sid: Crashing())
        response = registry.ask("multi_hop", "Вопрос")
        self.assertEqual(response.error.code, "internal_error")
        self.assertIn("boom", response.error.message)

    def test_results_runs_and_saved_answers_round_trip(self):
        results = self.root / "results"
        run = results / "run-2026-12-01"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"run_id": "r42", "commit": "abc123",
                                                     "started_at": "2026-12-01T10:00:00Z"}))
        (run / "summary.csv").write_text("system_id,dataset_id,n,accuracy\ndense,factual,50,0.62\n"
                                         "llm_baseline_1,factual,50,0.40\n")
        (results / "incomplete").mkdir()
        runs = list_runs(results)
        self.assertEqual([item.run_id for item in runs], ["r42"])
        self.assertEqual(runs[0].rows[0]["accuracy"], 0.62)
        self.assertIsNone(runs[0].config_error)

        response = self.registry().ask("dense", "Какова вероятная причина?")
        path = save_answer(response, "Какова вероятная причина?", results / "saved_answers", {"k": 1})
        self.assertTrue(path.is_file())
        saved = list_saved(results / "saved_answers")
        self.assertEqual(saved[0]["question"], "Какова вероятная причина?")
        self.assertEqual(response_from_dict(saved[0]["response"]), response)
        self.assertEqual(list_runs(results)[0].run_id, "r42")  # saved answers are not a run

    def test_per_item_scores_are_aggregated_with_denominators(self):
        rows = [{"item_id": "1", "system_id": "dense", "dataset_id": "D1", "split": "test", "error": False,
                 "exact_match": 1, "token_f1": 0.5, "evidence_recall": None},
                {"item_id": "2", "system_id": "dense", "dataset_id": "D1", "split": "test", "error": True,
                 "exact_match": 0, "token_f1": 0.0, "evidence_recall": None}]
        from app.results import aggregate
        (row,) = aggregate(rows)
        self.assertEqual((row["n_items"], row["n_errors"], row["exact_match"], row["n_exact_match"]), (2, 1, 0.5, 2))
        self.assertNotIn("evidence_recall", row)  # N/A stays absent, not zero

    @unittest.skipUnless(importlib.util.find_spec("benchmark"), "role 2 benchmark package is not present")
    def test_role2_runner_through_adapter_appears_in_results(self):
        from benchmark.runner import run
        from benchmark.schema import BenchmarkItem
        from app import benchmark_adapter

        items = [
            BenchmarkItem(id="d1-1", dataset_id="D1", split="test", group_id="g1", question="Какова причина?",
                          reference_answer="bird strikes", review_status="approved"),
            BenchmarkItem(id="d3-1", dataset_id="D3", split="test", group_id="g2", question="Сколько стоил билет?",
                          expected_behavior="refuse", unanswerability_reason="нет в отчётах",
                          review_status="approved"),
        ]
        out = self.root / "results" / "benchmark"
        no_b2 = self.registry(env={**LLM_ENV, "QA_BASELINE_2_MODEL": ""})
        with patch.object(benchmark_adapter, "_registry", no_b2):
            manifest = run(items, ["dense", "llm_baseline_2", "multi_hop"], benchmark_adapter, out)
        (found,) = list_runs(self.root / "results")
        self.assertEqual(found.run_id, manifest["run_id"])
        table = {(row["system_id"], row["dataset_id"]): row for row in found.rows}
        self.assertEqual(len(table), 6)
        self.assertEqual(table[("llm_baseline_2", "D1")]["n_errors"], 1)  # not configured → error, not refusal
        self.assertEqual(table[("llm_baseline_2", "D3")]["refusal_tp"], 0)
        self.assertEqual(table[("multi_hop", "D1")]["n_errors"], 0)
        self.assertEqual(table[("dense", "D1")]["n_errors"], 0)
        self.assertIn("refusal_recall", table[("dense", "D3")])
        self.assertIn("commit", found.missing_links)

    def test_env_file_parsing(self):
        path = self.root / ".env"
        path.write_text("# comment\nexport QA_LLM_MODEL='gpt-x'\nQA_TOP_K=4 # four\n"
                        'QA_LLM_API_KEY="a#b"\nbroken line\n')
        self.assertEqual(read_env_file(path), {"QA_LLM_MODEL": "gpt-x", "QA_TOP_K": "4", "QA_LLM_API_KEY": "a#b"})
        self.assertEqual(read_env_file(self.root / "missing"), {})

    def test_settings_resolve_relative_paths_against_project_root(self):
        settings = load_settings({"QA_RESULTS_DIR": "out", "QA_CORPUS_VERSION": "pinned"}, root=self.root)
        self.assertEqual(settings.results_dir, self.root / "out")
        self.assertEqual(settings.corpus_version, "pinned")
        self.assertEqual(settings.total_pages, 3)
        self.assertEqual(settings.documents["doc_a"].page_url(2), "https://example.org/a.pdf#page=2")
        missing = load_settings({"QA_MANIFEST_PATH": "nope.json"}, root=self.root)
        self.assertIsNone(missing.corpus_version)
        self.assertIn("nope.json", missing.manifest_error)


@unittest.skipUnless((ROOT / "data" / "chunks.jsonl").is_file(), "real corpus files are not present")
class RealCorpusTest(unittest.TestCase):
    def test_real_corpus_is_consistent_for_the_ui(self):
        env = {"QA_CACHE_DIR": ""}
        registry = Registry(load_settings(env), env, extensions=())
        self.assertGreater(registry.settings.total_pages, 500)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            failures = check.check_data(registry)
        self.assertEqual(failures, 0, output.getvalue())


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "streamlit is not installed")
class StreamlitSmokeTest(unittest.TestCase):
    def test_ui_renders_and_answers_in_search_mode_without_an_llm(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temp, \
                patch("app.role3.E5Encoder", lambda *a, **k: FixtureEncoder()), \
                patch("app.role3.CrossEncoderReranker", lambda *a, **k: FixtureReranker()):
            root = Path(temp)
            write_fixture(root)
            env = {"QA_CACHE_DIR": "", "QA_RESULTS_DIR": str(root / "results"),
                   "QA_LLM_BASE_URL": "", "QA_LLM_MODEL": "", "QA_BASELINE_2_MODEL": ""}
            env.update({f"QA_{name.upper()}_PATH": str(root / "data" / f"{name}.{ext}")
                        for name, ext in (("chunks", "jsonl"), ("parents", "jsonl"),
                                          ("pages", "jsonl"), ("manifest", "json"))})
            with patch("app.config.read_env_file", lambda path: {}), patch.dict("os.environ", env):
                app = AppTest.from_file(str(ROOT / "app" / "ui.py"), default_timeout=60)
                app.run()
                self.assertFalse(app.exception, app.exception)
                self.assertEqual(app.radio[0].value, "search")
                app.text_area[0].set_value("probable cause")
                app.button[0].click()
                app.run()
                self.assertFalse(app.exception, app.exception)
                shown = " ".join(item.label for item in app.expander)
                self.assertIn("Flight A", shown)
                self.assertIn("стр. PDF 2", shown)


if __name__ == "__main__":
    unittest.main()
