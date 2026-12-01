import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.schema import BenchmarkItem
from benchmark.metrics import exact_match, token_f1, refusal_metrics, retrieval_metrics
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

def test_recall_mrr_rank_metrics():
    from benchmark.metrics import recall_at_k, mrr
    assert recall_at_k({"a","c"}, ["x","a","c"], 2) == .5
    assert mrr({"a"}, ["x","a"]) == .5
