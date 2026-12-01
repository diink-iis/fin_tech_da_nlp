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

def refusal_metrics(items, predictions):
    eligible=[i for i in items if i.expected_behavior in ("refuse","correct_premise")]
    controls=[i for i in items if i.expected_behavior == "answer"]
    refused=lambda p: bool(p.get("abstained",False)) or p.get("behavior") in {"refuse","correct_premise"}
    tp=sum(refused(predictions.get(i.id,{})) for i in eligible)
    fn=len(eligible)-tp
    fp=sum(refused(predictions.get(i.id,{})) for i in controls)
    tn=len(controls)-fp
    precision=tp/(tp+fp) if tp+fp else None
    recall=tp/(tp+fn) if tp+fn else None
    false_refusal_rate=fp/len(controls) if controls else None
    return {"refusal_precision":precision,"refusal_recall":recall,"false_refusal_rate":false_refusal_rate,
            "refusal_tp":tp,"refusal_fp":fp,"refusal_fn":fn,"refusal_tn":tn,
            "refusal_denominator":len(eligible),"answer_control_denominator":len(controls)}

def retrieval_metrics(item, prediction):
    """Evidence groups are OR alternatives; groups are AND requirements. Dedup spans by doc/page/range."""
    groups=item.evidence_groups or []
    retrieved=prediction.get("context_spans") or prediction.get("citations") or []
    def key(x):
        if isinstance(x,dict):
            spans=x.get("spans") or [x]
            return {(s.get("doc_id"),s.get("pdf_page"),s.get("start_char"),s.get("end_char")) for s in spans if s.get("doc_id") and s.get("pdf_page")}
        return set()
    got=set()
    for r in retrieved: got |= key(r)
    relevant=set(); covered=0
    for g in groups:
        alt_keys=set()
        for alt in g:
            alt_keys |= {(alt.get("doc_id"),alt.get("pdf_page"),alt.get("start_char"),alt.get("end_char"))}
        relevant |= alt_keys
        if got & alt_keys: covered += 1
    if not groups: return {"evidence_recall":None,"evidence_group_coverage":None,"evidence_group_count":0}
    recall=covered/len(groups)
    return {"evidence_recall":recall,"evidence_group_coverage":recall,"evidence_group_count":len(groups)}

def structured_task_metrics(item, prediction):
    pred=prediction.get("structured_answer")
    ref=item.reference_structured
    if not isinstance(pred,dict) or not isinstance(ref,dict): return {}
    if item.dataset_id=="D4":
        p=pred.get("order",[]); r=ref.get("order",[])
        exact=int(p==r) if r else None
        pairs=[(r[i],r[j]) for i in range(len(r)) for j in range(i+1,len(r))]
        denom=len(pairs); correct=sum(1 for a,b in pairs if a in p and b in p and p.index(a)<p.index(b))
        return {"timeline_exact_order":exact,"timeline_pair_accuracy":correct/denom if denom else None,"timeline_pair_denominator":denom}
    if item.dataset_id=="D5":
        keys=ref.keys(); compared=[k for k in keys if k in pred]
        match=sum(normalize_answer(pred[k])==normalize_answer(ref[k]) for k in compared)
        return {"cross_case_field_accuracy":match/len(keys) if keys else None,"cross_case_fields_correct":match,"cross_case_fields_total":len(keys)}
    return {}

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
