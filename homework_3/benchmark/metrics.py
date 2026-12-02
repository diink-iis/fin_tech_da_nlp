"""Deterministic metrics used by benchmark runner (no external model required)."""
from __future__ import annotations
import re, unicodedata
from collections import Counter

def normalize_answer(text):
    if text is None: return ""
    s=unicodedata.normalize("NFKC", str(text)).lower().strip()
    s=re.sub(r"[ё]", "е", s)
    s=re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return " ".join(s.split())

def exact_match(prediction, reference):
    p=normalize_answer(prediction); r=normalize_answer(reference)
    return int(bool(r) and p == r)

def token_f1(prediction, reference):
    p=normalize_answer(prediction).split(); r=normalize_answer(reference).split()
    if not p or not r: return 0.0
    common=Counter(p)&Counter(r); overlap=sum(common.values())
    if not overlap: return 0.0
    precision=overlap/len(p); recall=overlap/len(r)
    return 2*precision*recall/(precision+recall)

def accepted_answers(item):
    aliases = item.reference_structured.get("accepted_answers", []) if isinstance(item.reference_structured, dict) else []
    return [answer for answer in [item.reference_answer, *aliases] if answer]


def behavior_accuracy(item, prediction):
    if prediction.get("error"):
        return 0
    abstained = bool(prediction.get("abstained"))
    if item.expected_behavior == "refuse":
        return int(abstained)
    answer = prediction.get("answer")
    expected = accepted_answers(item)
    if expected:
        return int(not abstained and any(exact_match(answer, candidate) for candidate in expected))
    if item.expected_behavior == "correct_premise":
        return None
    return int(not abstained and bool(normalize_answer(answer)))


def refusal_metrics(items, predictions):
    eligible = [item for item in items if item.expected_behavior == "refuse"]
    controls = [item for item in items if item.expected_behavior != "refuse"]

    def refused(item):
        prediction = predictions.get(item.id, {})
        return bool(prediction.get("abstained")) and not prediction.get("error")

    tp = sum(refused(item) for item in eligible)
    fn = len(eligible) - tp
    answered_controls = [item for item in controls if not predictions.get(item.id, {}).get("error")]
    fp = sum(refused(item) for item in answered_controls)
    tn = len(answered_controls) - fp
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / len(eligible) if eligible else None
    return {"refusal_precision": precision, "refusal_recall": recall,
            "false_refusal_rate": fp / len(answered_controls) if answered_controls else None,
            "refusal_tp": tp, "refusal_fp": fp, "refusal_fn": fn, "refusal_tn": tn,
            "refusal_denominator": len(eligible), "answer_control_denominator": len(answered_controls)}


def retrieval_metrics(item, prediction):
    """Cover an evidence alternative by page or by a containing context span."""
    groups = item.evidence_groups or []
    if not groups or prediction.get("system_id") in {"llm_baseline_1", "llm_baseline_2"}:
        return {"evidence_recall": None, "evidence_group_coverage": None, "evidence_group_count": 0}
    spans_by_page = {}
    evidence = prediction.get("context_spans") or prediction.get("citations") or []
    for entry in evidence:
        for span in entry.get("spans") or [entry]:
            page = (span["doc_id"], span["pdf_page"])
            spans_by_page.setdefault(page, []).append((span.get("start_char"), span.get("end_char")))

    def covered(alt):
        spans = spans_by_page.get((alt["doc_id"], alt["pdf_page"]), [])
        start, end = alt.get("start_char"), alt.get("end_char")
        if start is None or end is None:
            return bool(spans)
        return any(a is not None and b is not None and a <= start and b >= end for a, b in spans)

    count = sum(any(covered(alt) for alt in group) for group in groups)
    recall = count / len(groups)
    return {"evidence_recall": recall, "evidence_group_coverage": recall, "evidence_group_count": len(groups)}


def structured_task_metrics(item, prediction):
    pred = prediction.get("structured_answer")
    ref = item.reference_structured
    if not isinstance(ref, dict):
        return {}
    if prediction.get("error") or prediction.get("abstained") or not isinstance(pred, dict):
        pred = {}
    if item.dataset_id == "D4":
        order, expected = pred.get("order"), ref.get("order", [])
        order = order if isinstance(order, list) else []
        exact = int(order == expected) if expected else None
        pairs = [(left, right) for i, left in enumerate(expected) for right in expected[i+1:]]
        correct = sum(left in order and right in order and order.index(left) < order.index(right)
                      for left, right in pairs)
        return {"timeline_exact_order": exact, "timeline_pair_accuracy": correct / len(pairs) if pairs else None,
                "timeline_pair_denominator": len(pairs)}
    if item.dataset_id == "D5":
        fields = list(_structured_fields(ref, pred))
        match = sum(exact_match(actual, expected) for actual, expected in fields if actual is not None)
        return {"cross_case_field_accuracy": match / len(fields) if fields else None,
                "cross_case_fields_correct": match, "cross_case_fields_total": len(fields)}
    return {}


def _structured_fields(reference, prediction):
    for key, expected in reference.items():
        actual = prediction.get(key) if isinstance(prediction, dict) else None
        if isinstance(expected, dict):
            yield from _structured_fields(expected, actual)
        else:
            yield actual, expected


def recall_at_k(relevant_ids, ranked_ids, k):
    """Set-based Recall@k for chunk/span IDs. Deduplicates repeated retrieved IDs."""
    relevant=set(relevant_ids); ranked=list(dict.fromkeys(ranked_ids[:k]))
    return len(relevant.intersection(ranked))/len(relevant) if relevant else None

def mrr(relevant_ids, ranked_ids):
    """Mean reciprocal rank for a single query (reciprocal rank); aggregate by mean across queries."""
    relevant=set(relevant_ids)
    for rank, rid in enumerate(ranked_ids,1):
        if rid in relevant: return 1.0/rank
    return 0.0 if relevant else None

def aggregate_scores(rows, group_keys=("system_id","dataset_id")):
    """Aggregate numeric metrics without mixing incompatible metrics/datasets; preserve denominators."""
    from collections import defaultdict
    grouped=defaultdict(list)
    for row in rows: grouped[tuple(row.get(k) for k in group_keys)].append(row)
    output=[]
    for key, group in grouped.items():
        result=dict(zip(group_keys,key)); result["n_items"]=len(group)
        result["n_errors"]=sum(bool(r.get("error")) for r in group)
        numeric_keys=set().union(*(r.keys() for r in group))
        for metric in sorted(numeric_keys):
            vals=[r.get(metric) for r in group if isinstance(r.get(metric),(int,float)) and not isinstance(r.get(metric),bool)]
            if vals: result[f"mean_{metric}"]=sum(vals)/len(vals); result[f"n_{metric}"]=len(vals)
        output.append(result)
    return output
