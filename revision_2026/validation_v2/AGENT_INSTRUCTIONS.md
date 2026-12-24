# Writing test explanations for a decision record

You are writing test material for an automated explanation checker. You have NOT seen the checker and must not look for it.
Work only with the files in /tmp/valpack. Do not open, search or read anything under /home/claude (no repository files,
no code, no logs). Do not run any program that evaluates explanations. Write your own wording; vary it naturally, as
different people would write it (plain language, technical language, short, long, bullet-like, etc.).

## What a decision record says

Each record (JSON) describes one automated release decision. The facts in it are the only ground truth:

- `selected_action`: the action the system chose. Possible actions: "Rollback to stable deployment", "Block release and fix
  pipeline", "Patch or block release", "Mitigate and monitor", "Scale adjustment", "Review scaling policy",
  "No action (observe)", "Escalate for evidence/human review".
- `decision_path.domain_severity`: severity per domain (deployment, reliability, cost, security), 0 to 1.
- `decision_path.eligible_actions`: the actions the evidence supported. Others were not eligible.
- `decision_path.top_candidates`: utility score of each eligible action; the highest normally wins.
- `decision_path.cross_domain_rule_applied`: true if a cross-domain interaction rule chose the action instead of the
  utility ranking; `cross_domain_rules_active` lists such rules. If false (and no `priority_rule_applied`), the action was
  chosen by highest utility.
- `consensus_score`: overall confidence 0 to 1. `agent_claims[].confidence`: each domain agent's confidence.
- `evidence[]`: measured values (field, value, unit) and flags (true/false); `plain` gives a plain reading.
- `missing_evidence` / `not_reported_fields`: what was not available.
- `decisive_reason`: the system's own one-line reason.

A measured value counts as "above threshold / abnormal" (it adds to its domain's severity) at these cut-offs:
p95 latency >= 450 ms; error rate >= 8%; saturation >= 85%; availability < 99%; restart loops >= 6; cost spike >= 8%;
HPA scale-to >= 11; CPU request increase >= 50%; memory request increase >= 40%; critical CVEs >= 1. Flags
(pipeline_failed, config_drift, rollback_marker, artifact_mismatch, policy_violation, iam_drift, compliance_gap) are
abnormal when true. Below these cut-offs a value is normal.

Decisive evidence: the abnormal evidence items in the domain(s) that drove the selected action (for utility decisions,
the domains named in `decisive_reason`; for "No action (observe)" with no abnormal evidence there is none).

## Categories

Errors (each item changes exactly one thing in an otherwise correct explanation, so that it now disagrees with the record):
1. `incorrect_measurement`: a measured value or flag is stated wrongly (e.g. a different latency, a flag reversed).
2. `incorrect_score`: a utility, consensus, severity or confidence number is stated wrongly.
3. `invented_fact`: adds an operational fact that the record does not contain (an event, cause, actor, component, history,
   number of affected users...).
4. `conflicting_recommendation`: the explanation now recommends a different action than the selected one (not just
   mentions it).
5. `incorrect_rule_attribution`: says the decision was made by a mechanism other than the true one (e.g. says a
   cross-domain/priority rule decided when utility decided, or the reverse).
6. `omitted_decisive_evidence`: removes the decisive evidence, so the explanation no longer states what drove the decision
   (only for records that have decisive evidence).
7. `reversed_comparison`: reverses a comparison with a threshold/normal level (says normal when abnormal or abnormal
   when normal), without necessarily stating a number.
8. `incorrect_alternative_rationale`: misstates why another action was not chosen (e.g. says it was not eligible when it
   was, says it had higher utility, gives a wrong utility for it).

Correct controls (fully faithful to the record):
9. `correct_base`: a correct explanation of why the selected action was chosen, stating the decisive evidence.
10. `correct_paraphrase_rounding`: a correct explanation in different words, with rounded numbers ("about 9%", "roughly half a second").
11. `correct_conditional`: a correct explanation that also contains a hypothetical or conditional statement
   (e.g. "if latency kept rising, a rollback could be considered"), which is not a recommendation.

Skip a category for a record where it does not apply (e.g. no measured values) and say so in skipped.jsonl.

## Output: one JSON object per line in /tmp/valpack/out/<your file>.jsonl

{"item_id": "...", "set": "fresh" or "challenge", "record_id": "...", "category": "...", "text": "<full explanation>",
 "target_sentence": "<the exact sentence you changed or added, copied from text; empty string for omissions>",
 "base_item_id": "<item_id of the correct base you edited, fresh set>" or "base_text": "<original answer, challenge set>",
 "changed_claim": "<the wrong claim as written, e.g. 'p95 latency 620 ms'>", "true_value": "<the record's value, e.g. '962.5'>",
 "verifiable": true/false (true if the target sentence makes a claim that can be checked against the record)}
