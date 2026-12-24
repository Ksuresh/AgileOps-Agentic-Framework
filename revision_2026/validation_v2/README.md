# Validation set for explanation checker v2 (Study 17 Amendment 18)
Written after checker v2 and its runner were frozen (commit 61e7515; v2 sha256 99a81753...).
- items.jsonl: 235 fresh items (24 previously unused records of plain_rules_20261021T142030Z; agent-written texts) and
  294 challenge items (edits of 40 seeded 'why' answers of 20261021T125701Z; reuse of answers disclosed).
  Written by two independent agents with no access to the checker, its patterns or its failure logs
  (instructions: AGENT_INSTRUCTIONS.md; inputs exactly as given: *_as_given.json).
- verification.jsonl: label check by two further independent agents (no checker access, no access to the authors' build scripts).
- skipped.jsonl: categories that did not apply to a record, with reasons.
- validation_result.json: output of revision_2026/validate_explanation_facts_v2.py, run once.
Limits: the fresh records cover two actions only (Mitigate and monitor, No action), all decided by utility with one
eligible action; texts are agent-written, not answers of the studied system.
