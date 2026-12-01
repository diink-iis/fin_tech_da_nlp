# Dataset generation & review prompt template v1

Generate Russian-language QA candidates grounded only in supplied passages. Avoid trivia, duplicate fact paraphrases, common-knowledge questions, ambiguity, and unsupported inference. Use JSON matching `benchmark/schema.py`.

- D1 factual: one stable answer, reference answer and atomized required facts.
- D2 evidence retrieval: identify report/evidence; alternative spans in one evidence group, multiple groups for all required facts.
- D3 unanswerable: balanced answerable controls, corpus-absent questions, and false-premise questions. Absent claims need multiple search formulations and human verification. Use `refuse` or `correct_premise` plus reason.
- D4 timeline: at least 3 distinct explicitly ordered events; event IDs in payload and reference order.
- D5 cross-case: compare two reports; common fields only if evidenced on both sides; structured stable keys.

Human review must verify wording, answer, facts, PDF page/span, payload, expected behavior, unanswerability proof, duplicates and split leakage. Only approved after review.
