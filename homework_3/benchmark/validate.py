"""Dataset QA checks, split leakage, and review-state enforcement."""
from collections import Counter, defaultdict
from .schema import load_jsonl

def validate_files(paths, require_review=False):
    all_items=[]; issues=[]
    for path in paths:
        try:
            items = load_jsonl(path, require_review=require_review)
            if not items:
                issues.append(f"{path}: dataset has no questions")
            all_items += items
        except Exception as exc: issues.append(f"{path}: {exc}")
    duplicates = sorted(key for key, count in Counter(item.id for item in all_items).items() if count > 1)
    if duplicates:
        issues.append("duplicate item IDs across files: " + ", ".join(duplicates))
    seen=defaultdict(set)
    for item in all_items: seen[item.group_id].add(item.split)
    leaked=[g for g,splits in seen.items() if "dev" in splits and "test" in splits]
    if leaked: issues.append("group leakage across dev/test: " + ", ".join(sorted(leaked)))
    return {"valid": not issues, "item_count":len(all_items), "issues":issues,
            "dataset_counts":dict(sorted(Counter(i.dataset_id for i in all_items).items()))}

if __name__ == "__main__":
    import argparse, json
    p=argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--require-approved", action="store_true")
    a=p.parse_args(); result=validate_files(a.files, a.require_approved); print(json.dumps(result,ensure_ascii=False,indent=2)); raise SystemExit(0 if result["valid"] else 1)
