import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.schema import BenchmarkItem
from benchmark.metrics import behavior_accuracy, exact_match, token_f1, refusal_metrics, retrieval_metrics, structured_task_metrics
from benchmark.review import assign_split, approve

def sample(dataset="D1", behavior="answer"):
    return BenchmarkItem(id="x",dataset_id=dataset,split="dev",group_id="grp",question="Q?",
      expected_behavior=behavior,reference_answer="Flight 1549",unanswerability_reason="Not in corpus" if behavior!="answer" else None)

def test_normalized_em():
    assert exact_match("Flight 1549!", "flight 1549") == 1
    assert exact_match("flight 1548", "flight 1549") == 0

def test_token_f1():
    assert 0 < token_f1("the engine stopped", "engine stopped") <= 1

def test_d3_refusal_controls():
    items=[sample("D3","refuse"),sample("D3","answer")]
    items[1].id="control"
    preds={"x":{"abstained":True},"control":{"abstained":False}}
    m=refusal_metrics(items,preds)
    assert m["refusal_tp"]==1 and m["refusal_fp"]==0

def test_split_deterministic():
    assert assign_split("same-group") == assign_split("same-group")

def test_review_approval():
    it=sample(); approve(it,"reviewer","checked source")
    it.validate(require_review=True)

def test_d4_schema():
    it=BenchmarkItem(id="t",dataset_id="D4",split="dev",group_id="t",question="Order events?",
      task_payload={"events":[{"id":"a"},{"id":"b"}]},reference_structured={"order":["a","b"]})
    it.validate()
    it.review_status = "approved"
    with pytest.raises(ValueError, match="must not reveal"):
        it.validate(require_review=True)

def test_recall_mrr_rank_metrics():
    from benchmark.metrics import recall_at_k, mrr
    assert recall_at_k({"a","c"}, ["x","a","c"], 2) == .5
    assert mrr({"a"}, ["x","a"]) == .5


def test_evidence_matches_page_and_containing_span_and_excludes_baselines():
    item = sample("D2")
    item.evidence_groups = [[{"doc_id": "doc", "pdf_page": 2}],
                            [{"doc_id": "doc", "pdf_page": 2, "start_char": 4, "end_char": 7}]]
    span = {"doc_id": "doc", "pdf_page": 2, "start_char": 0, "end_char": 12}
    assert retrieval_metrics(item, {"context_spans": [span]})["evidence_recall"] == 1
    assert retrieval_metrics(item, {"context_spans": [{**span, "end_char": 5}]})["evidence_recall"] == .5
    assert retrieval_metrics(item, {"system_id": "llm_baseline_1"})["evidence_recall"] is None


def test_correcting_a_false_premise_is_distinct_from_refusal():
    item = sample("D3", "correct_premise")
    item.reference_answer = "Гудзон"
    item.reference_structured = {"accepted_answers": ["река Гудзон"]}
    assert behavior_accuracy(item, {"answer": "Река Гудзон"}) == 1
    assert behavior_accuracy(item, {"abstained": True}) == 0
    assert refusal_metrics([item], {item.id: {"abstained": False}})["refusal_denominator"] == 0


def test_structured_answers_keep_errors_and_missing_fields_in_denominator():
    timeline = sample("D4")
    timeline.reference_structured = {"order": ["a", "b"]}
    assert structured_task_metrics(timeline, {"error": {"code": "timeout"}})["timeline_pair_accuracy"] == 0
    assert structured_task_metrics(timeline, {"structured_answer": {"order": None}})["timeline_exact_order"] == 0
    cross = sample("D5")
    cross.reference_structured = {"first": "A320-214", "second": "747-131"}
    assert structured_task_metrics(cross, {"structured_answer": {"first": "A320-214"}})["cross_case_field_accuracy"] == .5


def test_nested_cross_case_checks_leaf_fields_independently():
    item = sample("D5")
    item.reference_structured = {"a": {"model": "MD-88", "airport": "LGA"}, "b": {"airport": "BHM"}}
    pred = {"a": {"airport": "LGA", "model": "md-88"}, "b": {}}
    assert structured_task_metrics(item, {"structured_answer": pred}) == {
        "cross_case_field_accuracy": 2 / 3, "cross_case_fields_correct": 2, "cross_case_fields_total": 3,
    }


def test_runner_accepts_verified_short_answer_aliases():
    from benchmark.runner import score_prediction
    item = sample("D1")
    item.reference_answer = "На реку Гудзон"
    item.reference_structured = {"accepted_answers": ["Гудзон"]}
    pred = {"answer": "Гудзон", "system_id": "dense"}
    assert score_prediction(item, pred)["exact_match"] == 1
