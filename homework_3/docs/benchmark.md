# Role 2 — benchmark, dataset curation, and evaluation


## Scope

Role 2 implements five datasets D1–D5, candidate generation, review-state validation, leakage checks,
metrics, and a common runner. Dataset contents must be sourced from role 1's fixed NTSB corpus.
The current starter archive did not include that corpus or the page/chunk manifest, so the delivered
folder includes implementation and instructions but **no fabricated approved questions**.

## Dataset design

| Dataset | Purpose | Item fields | Metrics |
|---|---|---|---|
| D1 factual | Short factual QA | reference answer + atomic required facts | EM for normalized short answers; judge correctness/completeness for open text |
| D2 evidence retrieval | Find correct evidence among reports | Evidence groups, each group with accepted alternative page/span evidence | Answer quality + evidence group recall/coverage; add Recall@k/MRR using ranked retrieval IDs once qrels are exported |
| D3 unanswerable | Detect absent answer / false premise while including answerable controls | expected behavior, negative type, reason, contradiction evidence where available | refusal precision/recall, false-refusal rate; judge hallucination/unsupported claims |
| D4 timeline | Order source-supported events | event IDs and expected order | exact order, pairwise order accuracy |
| D5 cross-case | Compare two accident reports | case IDs + structured expected fields | field accuracy + judge correctness/completeness and evidence support |

## Review protocol (must be done by humans)

1. Generate candidate items from extracted passage text with exact document/page/span metadata.
2. Read the referenced page in the PDF; check every answer, fact, span and translation.
3. For D3, confirm absence/false premise using multiple query terms and a manual corpus search; a retriever miss is not proof.
4. Check for duplicate underlying facts. Assign a shared `group_id` to near-duplicates and split group-wise.
5. Keep reviewer, review notes and corpus version. Move rejected candidates to `rejected/` with reason.
6. Freeze test before running final experiments. Tune only on dev. Any test correction bumps benchmark version and requires reruns.
7. Reference fields and qrels must never be passed to assistant or included in indexed corpus.

Target from team plan: 50 test and 10 dev per dataset; smaller samples are acceptable only if documented and not presented as full target.


## Metrics and denominators

- **Exact Match (EM):** normalized prediction equals normalized reference. Normalization lowercases, Unicode-normalizes, converts ё→е, strips punctuation and collapses whitespace. Report denominator (only items with reference answers).
- **Token F1:** overlap-based token precision/recall harmonic mean; diagnostic only, not primary quality for structured tasks.
- **D2 Evidence-group coverage/recall:** number of evidence groups with at least one matched acceptable source span / number of required evidence groups. Alternative spans within a group are OR; groups are AND. Current implementation expects cited/context span doc/page/range metadata. For retrieval ranking, implement qrels by evidence IDs and compute Recall@k/MRR; no chunk-ID qrels because chunking changes.
- **D3 Refusal precision/recall:** refusal detection from `abstained` or behavior field; eligible refusal/correct-premise cases are positive, answerable controls are negative. False-refusal rate = refused controls / answerable controls.
- **D4 exact order:** predicted ID list equals reference. **Pairwise order accuracy:** correctly ordered comparable pairs / all reference comparable pairs.
- **D5 field accuracy:** exact normalized match on returned keys / reference keys. This is a conservative deterministic metric; use judge/manual scoring for natural-language field variants.
- **Failures:** API/system errors count as unsuccessful; do not score as refusals or silently drop. Always publish coverage/error count, latency, and known token usage.
- **Judge:** correctness, completeness, unsupported claims, faithfulness, expected behavior match. Calibrate on 20–30 manually scored dev answers and report agreement/disagreements; judge output is not ground truth.
- **No global average:** keep dataset-specific metrics separate; report system × dataset with denominators and applicability. B1/B2 retrieval/faithfulness metrics are N/A, not 0.

## Runner

Adapter module must expose `make_assistant(system_id)`, returning an object implementing the shared `Assistant.answer(QARequest)` contract.

Example after approved data and adapters exist:

```bash
python -m benchmark.runner data/benchmark/dev/D1.jsonl data/benchmark/test/D1.jsonl \
  --systems dense,hybrid_rerank,llm_baseline_1,llm_baseline_2 \
  --adapter my_project.adapters --out results/benchmark
```

Runner saves predictions and per-item scores as JSONL, CSV summary, manifest with `run_id`, and a separate D3 refusal summary. Do not mix dev and test results for final score; run them separately and retain benchmark split in outputs.

## Candidate workflow

1. Role 1 exports pages/chunks as JSON/JSONL with `doc_id`, `pdf_page`, text, and offsets.
2. Use `benchmark.generator.build_generation_prompt(dataset_id, passages, n)` with your chosen model client; manually capture the output.
3. Convert candidate JSON with `candidates_from_json(...)`, save under `data/benchmark/candidates/`.
4. Review in the original PDFs; approve/reject with `benchmark.review.approve/reject`; set unique `id` and stable `group_id`.
5. Assign groups to split using `assign_split(group_id, test_fraction=.2, seed='...')`; never assign individual paraphrases separately.
6. Export separate reviewed dev/test JSONL; run `benchmark.validate` and use `--require-approved` for scoring.

## Known limitations in this delivered version

- No API integration for automatic candidate generation; prompt-builder supplied, provider call remains adapter-specific.
- Deterministic metrics only. LLM judge prompt provided but judge invocation/calibration remains a team task.
- D2 rank metrics (Recall@k/MRR) need a qrels/ranked-retrieval export; evidence coverage is implemented for response citations/context spans.
- No final data/results because the PDF corpus, verified answer key, system adapters and benchmark review are not included in the original zip.


## Candidate dataset v1 (2026-12-02)

The repository now includes `data/benchmark/candidates/role2_candidates_v1.jsonl`: 50 source-grounded draft items (10 each for D1–D5) derived from the six NTSB reports in `data/manifest.json`. `review_queue_v1.csv` provides a human review checklist. Candidate evidence points to physical PDF page numbers from `pages.jsonl`.

**These 50 items are unreviewed candidates, not approved gold data.** They are intentionally stored with `split=candidate` and `review_status=unreviewed`; do not calculate or publish benchmark scores from them. In particular, D3 unanswerability claims must be checked against the full corpus (not just the cited summary page), and D4/D5 structured references need a second reviewer. After review, move approved items into group-disjoint dev/test files and set `review_status=approved`. The target remains 10 dev + 50 test per dataset; this candidate batch is a practical first expansion, not completion of that target.
