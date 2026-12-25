# SPEC_NOTES — independent Study 17 scorer (`indep_score17.py`)

Sources read: `spec/STUDY17_PROTOCOL.md` (P17, with line numbers), `spec/STUDIES_9_16_PROTOCOL.md` (P9),
`spec/INTERFACE.md` (IF). STUDY18_PROTOCOL.md was not read. No other file and no network were used.

## A. Rules implemented, with their source

| # | Rule | Source |
|---|---|---|
| 1 | Actions = none, rollback, patch, mitigate, scale; oracle uses measured outcomes of each | P17 L51-54; P9 L54-58 |
| 2 | Reliability: mean p95 over replicates **strictly** > service threshold (`calibration.p95_threshold_ms[service]`), or mean error rate **strictly** > 1%, or p95 missing | P17 Am.22 §3 L714-716; P17 L43, L57-58; P9 L49 |
| 3 | Security: in **any** replicate, `critical_cves_new` > 0 or `secret_in_config` true | P17 Am.22 §3 L717-718 (overrides the generic "averaged" wording of L57; see B1) |
| 4 | Cost: mean footprint over replicates strictly > 300 m | P17 L59-60; Am.22 §3 L719-720 |
| 5 | O1 = actions with the minimum number of violated domains; all ties correct | P17 L60; P9 L55-56; Am.22 L723 |
| 6 | O2 = among O1, keep the feature, then the lower footprint | P17 L60-61; P9 L57 |
| 7 | O3: six strict lexicographic orderings of (S,R,C) over binary flags; ties all accepted; no feature/footprint tie-break; same flags as O1 | P17 Am.22 §3 L710-745 |
| 8 | Fault case: current release carries perf, crash, vuln or secret, or the service runs 5 replicas | P17 L32-33; Am.1 item 7; Am.7 item 1 L266-267 |
| 9 | Primary set = fault cases with design stratum S1, S2 or S4 (S1P excluded; enlargement "A5" included) | P17 Am.4 item 3; Am.5 items 2-3; Am.7 table; Am.22 §4 L756; IF L84 |
| 10 | Discriminating = not all five actions O1-correct | P17 L88 |
| 11 | Design id = first two letters of the id prefix + "-" + number | IF L35 |
| 12 | Label -> state mapping (Escalate and Review scaling policy -> none; Block release -> rollback) | IF L44-55; P17 L61; Am.22 L731-733 |
| 13 | Failed run = non-null `error`, or null/empty `action`; never scored | IF L41; P17 Am.1 item 1 |
| 14 | Only full-evidence ids (no `-W`/`-NB`) are scored | IF L42 |
| 15 | Majority rule: state chosen by most completed runs; with no majority, the lowest-numbered completed run's state (majority taken over **states**, after mapping) | P17 Am.1 item 11 |
| 16 | Deterministic deciders = run 0, single run | IF L39 |
| 17 | Summaries and tests on primary fault cases | IF L85; P17 Am.4 item 3 |
| 18 | Execution-level exact McNemar: a case enters when both deciders have a decided state; a_only / b_only discordant counts; exact two-sided binomial p = min(1, 2·P(X ≤ min)) | P17 L78, Am.4 item 1; IF L88; P9 L86 |
| 19 | Design-level: per design d = #O1-correct executions (a) − #(b); exact two-sided sign test over designs with d ≠ 0 | P17 Am.4 item 1; IF L89 |
| 20 | Holm within H17.2 (7), H17.3 (6), H17.7 (3); missing decider counts as p = 1 and stays in the family size; H17.1 and H17.6 unadjusted (`p_holm` null) | P17 L79-86, Am.1 item 10, Am.2 item 1; IF L60-65, L87 |
| 21 | Holm applied separately to the execution-level and design-level p-values | P17 Am.4 item 1 ("Holm within each family") |
| 22 | Wilson 95% (z = 1.959964), percent, rounded to 0.1 | P17 L82; IF L86 |
| 23 | "a" = AAF-14 (AAF-15 for H17.6) | IF L83 |

## B. Ambiguities and the interpretation chosen

**B1. Security aggregation over replicates.** P17 L57-58 says "violations after an action, averaged over replicates",
which could read as averaging CVE counts/secret flags. Am.22 §3 (L717-718) says explicitly "in **either** replicate",
and states this was verified against the frozen O1 code. Chosen: **any replicate** (Am.22 is later and specific). Note:
for CVE counts "mean > 0" and "any > 0" are identical because counts are ≥ 0; they would differ only for a reading
such as "secret in > 50% of replicates", which nothing in the text supports.

**B2. Missing p95 in only one replicate.** Am.22 says "or p95 is missing (no successful response measured)" but not
whether that means one replicate or both. A mean cannot be formed when one value is null. Chosen: p95 null in **any**
replicate -> reliability violation. (Alternative: mean over non-null replicates; would differ only when exactly one
replicate has no successful response.)

**B3. Missing error rate.** Not covered. Chosen: mean over replicates where it is present; if absent everywhere the
error criterion is not triggered (p95 null still triggers rule 2).

**B4. `critical_cves_new` negative.** Am.22 defines it as max(0, ...); the field is already "new". Chosen: clip at 0, then > 0.

**B5. Feature delivery for O2 across replicates.** Protocol silent on aggregating `feature_delivered`. Chosen: mean
delivered share over replicates (1, 0.5, 0); O2 keeps the O1 actions with the highest share, then the lowest mean
footprint. Equals the plain boolean rule whenever replicates agree.

**B6. Footprint tie in O2.** Exact equality of mean footprints (floats) = tie; all tied actions kept. No tolerance.

**B7. Fault definition: intended vs realised composition.** Am.7 says counts are "from the committed case files" (the
intended composition); Am.4 item 4 records both. Chosen: `design_current` when present, else `current`. With the only
registered substitutions (vuln -> secret, lowrisk -> stable) both give the same answer. `replicas == 5` read from the
case record.

**B8. Primary set uses the design stratum** (`case.stratum`), not the recomputed measured stratum of Am.1 item 5, which
applies only to H17.4/H17.6 strata reporting (Am.22 §4 also says "design strata other than S1P").

**B9. "Discriminating" output for every case.** P17 L88 defines "discriminating fault cases (not all five actions
O1-correct)". The output field is per case. Chosen: `discriminating` = O1 set ≠ the full five-action set, computed for
every case regardless of `fault` (a consumer can AND it with `fault`). If an action was not measured, the case counts as
discriminating (not all five are O1-correct).

**B10. Majority rule — what "no majority" means.** Implemented as: the state with the unique highest count among
completed runs wins; if two or more states share the highest count, the lowest-numbered completed run's state is used.
Consequences: 3 completed A,A,B -> A; A,B,C -> run 1's; **2 completed runs that disagree -> the lower-numbered run's
state**; 2 agreeing -> that state; 1 completed -> it; 0 -> null. With ≤ 3 runs "plurality" and "strict majority (> half)"
coincide; they would differ only with ≥ 4 runs (not expected). With ≥ 4 runs, the literal text is followed: the lowest
run's state even if it is not among the tied leaders. Only the primary rule is implemented (not the Studies 9-16
sensitivity rule or failed-as-escalation).

**B11. Duplicate rows for one (decider, case, run)** (e.g. an error row and its resumed rerun). Error rows are never
scored; if several completed rows exist for the same run, the last one in file order (deterministic.jsonl, then
llm_shard_* sorted by name) is kept and a warning is printed.

**B12. Unmapped action label.** The mapping is frozen; a label not in it cannot be scored. Chosen: treated as a failed
run, with a warning. Labels are matched exactly after stripping whitespace (no case folding).

**B13. Cases where one decider has no decided state.**
- Summary: `n` = primary fault cases with a non-null decided state for that decider (failed runs are "never scored";
  the failed-as-escalation reading is only the registered sensitivity analysis). Accuracy = O1 / n.
- Execution-level McNemar: case enters only when both have a decided state (IF L88).
- Design-level: only executions where both have a decided state contribute to d (consistent with the execution-level
  convention). A design whose remaining executions give d = 0, or that has none left, is excluded from the sign test.
  (Alternative: count a null as incorrect; would differ when a decider fails on a case.)

**B14. n = 0 Wilson interval** (decider with no decided primary case): undefined; reported as [0.0, 100.0].

**B15. Missing decider in a family.** Listed in the output with counts 0 and `p_exact` = 1.0; included in Holm's m.
If the "a" decider itself (AAF-14 / AAF-15) is missing, every comparison in that family is p = 1.

**B16. H17.6 scope.** P17 L86 says "on all fault cases and on S1 + S2", plus B1-15 vs B1-14. The output schema has one
entry per family; IF L85 says tests use primary fault cases. Chosen: only AAF-15 vs AAF-14 on the primary set. The S1+S2,
S1+S1P subsets and B1-15 vs B1-14 are not in the required output and are not computed.

**B17. Holm tie handling.** Equal p-values are ordered by comparator name; the step-down max makes the adjusted values
independent of that order.

**B18. Holm for design and execution tests.** Applied separately to each (Am.4: design-level tests are primary,
execution-level secondary; both "within each family").

**B19. `decided_state` coverage.** Every decider seen in any full-evidence row, over every measured full-evidence case;
null where the decider has no completed run (or no row). Decision rows for cases with no measurement file are ignored.

**B20. Replicate files missing for a case/action.** Aggregates use the replicates available, with a warning. A case
with an action absent from every replicate has the oracle computed over the measured actions only.

**B21. Missing calibration threshold for a service.** The program stops with an error (no default exists).

**B22. Snapshot, `rollout_ok`, `warmup`.** Not used by the oracle (Am.2 item 4 / Am.20 keep all measured states in the
primary analysis; infrastructure flags are for sensitivity reporting only).

**B23. Sorting.** O1, O2 and O3 sets are output sorted alphabetically.

## C. Not implemented (not in the required output)
Strata accuracy (H17.4), no-baseline/withheld analyses, cluster bootstrap, grid weighting, O2/O3 accuracy per decider,
sensitivity rules, replicate agreement, Study 18.
