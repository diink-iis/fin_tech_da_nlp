# Role 2 update — benchmark question candidates v1

## Added
- `data/benchmark/README.md`
- `data/benchmark/candidates/role2_candidates_v1.jsonl` — 50 draft questions, 10 per D1–D5
- `data/benchmark/candidates/review_queue_v1.csv` — manual review queue

## Updated
- `docs/benchmark.md` — candidate batch, review status, usage restrictions
- `README.md` — pointer to the benchmark data

## Validation performed
- `python -m benchmark.validate data/benchmark/candidates/role2_candidates_v1.jsonl`: valid, 50 items, 10 per dataset
- `pytest -q`: 42 passed, 1 skipped

## Important
All generated questions remain `split=candidate`, `review_status=unreviewed`. They are not approved gold data. Verify all answers and cited pages in the original PDFs; for D3, search the full corpus before approving unanswerability. Do not score systems against unreviewed candidates or put them in dev/test as final data.
