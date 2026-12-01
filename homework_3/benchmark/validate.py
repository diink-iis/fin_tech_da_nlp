"""Dataset QA checks, split leakage, and review-state enforcement."""
from collections import defaultdict
from .schema import load_jsonl

def validate_files(paths, require_review=False):
    all_items=[]; issues=[]
    for path in paths:
        try: all_items += load_jsonl(path, require_review=require_review)
        except Exception as exc: issues.append(f"{path}: {exc}")
    seen=defaultdict(set)
    for item in all_items: seen[item.group_id].add(item.split)
    leaked=[g for g,splits in seen.items() if "dev" in splits and "test" in splits]
    if leaked: issues.append("group leakage across dev/test: " + ", ".join(sorted(leaked)))
    return {"valid": not issues, "item_count":len(all_items), "issues":issues,
            "dataset_counts":dict(sorted(__import__('collections').Counter(i.dataset_id for i in all_items).items()))}

if __name__ == "__main__":
    import argparse, json
    p=argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--require-approved", action="store_true")
    a=p.parse_args(); result=validate_files(a.files, a.require_approved); print(json.dumps(result,ensure_ascii=False,indent=2)); raise SystemExit(0 if result["valid"] else 1)
