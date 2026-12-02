"""Shared benchmark runner. Adapter module must export make_assistant(system_id)."""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, time, uuid
from pathlib import Path
from dataclasses import asdict, is_dataclass
from .schema import load_jsonl
from .metrics import accepted_answers, behavior_accuracy, exact_match, token_f1, refusal_metrics, retrieval_metrics, structured_task_metrics

def obj_dict(obj):
    if obj is None: return {}
    if isinstance(obj,dict): return obj
    if is_dataclass(obj): return asdict(obj)
    return vars(obj)


def score_prediction(item, prediction):
    answer = None if prediction.get("error") or prediction.get("abstained") else prediction.get("answer")
    references = accepted_answers(item)
    score = {"item_id": item.id, "system_id": prediction["system_id"], "dataset_id": item.dataset_id,
             "split": item.split, "error": bool(prediction.get("error")), "latency_ms": prediction.get("latency_ms"),
             "exact_match": max((exact_match(answer, ref) for ref in references), default=None),
             "token_f1": max((token_f1(answer, ref) for ref in references), default=None)}
    if item.dataset_id == "D2":
        score.update(retrieval_metrics(item, prediction))
    if item.dataset_id == "D3":
        score["behavior_accuracy"] = behavior_accuracy(item, prediction)
    score.update(structured_task_metrics(item, prediction))
    return score


def benchmark_version(items):
    canonical = json.dumps([asdict(item) for item in items], sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


def run(items, system_ids, adapter, out_dir, run_id=None):
    if not items:
        raise ValueError("Benchmark has no questions")
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    run_id=run_id or time.strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    prediction_path=out/f"{run_id}_predictions.jsonl"; scores_path=out/f"{run_id}_scores.jsonl"
    predictions=[]; scores=[]
    assistants={sid:adapter.make_assistant(sid) for sid in system_ids}
    with prediction_path.open("w",encoding="utf-8") as pf, scores_path.open("w",encoding="utf-8") as sf:
        for sid in system_ids:
            sys_preds={}
            for item in items:
                request={"request_id":item.id,"question":item.question,"language":item.language,"task_payload":item.task_payload}
                started=time.perf_counter()
                try:
                    from app.contracts import QARequest
                    response=assistants[sid].answer(QARequest(**request))
                    r=obj_dict(response); error=r.get("error")
                    if error: error=obj_dict(error)
                    pred={"item_id":item.id,"system_id":sid,"answer":r.get("answer"),"structured_answer":r.get("structured_answer"),
                      "abstained":r.get("abstained",False),"citations":[obj_dict(x) for x in r.get("citations",[])],
                      "context_spans":[obj_dict(x) for x in r.get("context_spans",[])],"retrieved_chunks":[obj_dict(x) for x in r.get("retrieved_chunks",[])],
                      "trace":r.get("trace",[]),"latency_ms":r.get("latency_ms") or (time.perf_counter()-started)*1000,
                      "usage":obj_dict(r.get("usage")),"error":error,"corpus_version":r.get("corpus_version"),"index_version":r.get("index_version")}
                except Exception as exc:
                    pred={"item_id":item.id,"system_id":sid,"answer":None,"abstained":False,"error":{"code":"runner_exception","message":str(exc)},"latency_ms":(time.perf_counter()-started)*1000}
                pf.write(json.dumps(pred,ensure_ascii=False)+"\n"); pf.flush()
                predictions.append(pred); sys_preds[item.id]=pred
                score=score_prediction(item,pred)
                sf.write(json.dumps(score,ensure_ascii=False)+"\n"); sf.flush(); scores.append(score)
            # D3 refusal evaluation is dataset-wide to avoid confusing refusal controls.
            if any(i.dataset_id=="D3" for i in items):
                d3=[i for i in items if i.dataset_id=="D3"]
                refusal=refusal_metrics(d3,sys_preds)
                (out/f"{run_id}_{sid}_d3_refusal.json").write_text(json.dumps(refusal,ensure_ascii=False,indent=2),encoding="utf-8")
    summary_path=out/f"{run_id}_summary.csv"
    fields=sorted({k for row in scores for k in row})
    with summary_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(scores)
    manifest={"run_id":run_id,"system_ids":system_ids,"items":len(items),"benchmark_version":benchmark_version(items),
      "adapter_module":adapter.__name__,"started_at":started_at,
      "files":{"predictions":prediction_path.name,"scores":scores_path.name,"summary":summary_path.name}}
    (out/f"{run_id}_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

def cli():
    p=argparse.ArgumentParser(description="Run benchmark against assistant adapter")
    p.add_argument("dataset",nargs="+",help="approved JSONL paths")
    p.add_argument("--systems",required=True,help="comma-separated assistant IDs")
    p.add_argument("--adapter",required=True,help="Python import path exposing make_assistant(system_id)")
    p.add_argument("--out",default="results/benchmark")
    p.add_argument("--require-approved",action="store_true",default=True)
    a=p.parse_args(); items=[]
    for path in a.dataset:
        if not Path(path).is_file():
            p.error(f"Dataset not found: {path}")
        dataset = load_jsonl(path, require_review=a.require_approved)
        if not dataset:
            p.error(f"Dataset has no questions: {path}")
        items.extend(dataset)
    adapter=importlib.import_module(a.adapter); manifest=run(items,a.systems.split(","),adapter,a.out)
    print(json.dumps(manifest,ensure_ascii=False,indent=2))
if __name__=="__main__": cli()
