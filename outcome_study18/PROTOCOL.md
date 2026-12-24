# Study 18: investigation when nothing is flagged as missing

Status: written 23 Dec 2026, committed before any Study 17 measurement and before any Study 18 run. Deviations are appended
at the end as amendments; nothing above them is edited.

## Question
In Studies 9-17 the investigator is told which evidence is missing; a deterministic fetch rule then does as well or better.
Here nothing is marked missing. Can an LLM investigator find the evidence that decides the case, compared with a strong
deterministic triage workflow that has the same tools and the same budget?

## Material
Study 17's measured cases (replicate-1 snapshots; Study 17's outcomes and oracle). Code: `outcome_study/study18.py`,
analysis `outcome_study/analyze18.py`.

## Variants (decisive information absent, never marked "missing")
- H (hidden): the field group Studies 9-17 withhold (first applicable of critical CVEs; secret and configuration drift;
  restarts; current latency, errors, availability and saturation) is absent from the snapshot.
- S (stale): for cases whose snapshot is reliability-material, the latency and error fields show the pre-release window,
  with its end time as their observation time; the release time is in the snapshot.
- C (correlate): for the same cases, the pre-release baseline is absent; recent_release is present but the release time is
  not. The baseline is obtained only by combining the deployment history (release time) with the latency history (time
  windows); either tool alone does not give it.

## Tools and normaliser
Nine read-only tools built from the measured snapshot (`tool_records`): deployment history, latency history, restart
history, vulnerability details, policy gate status, and cost, replica, saturation and pipeline history. One normaliser,
identical for every arm, merges what was retrieved into the evidence the rules read (latest window = current values;
window ending before the known release time = pre-release values).

## Arms (budget: 3 tool calls; rule set v1.4 decides in every arm; v1.5 and PL-B reported as secondary deciders)
NONE (no investigation); ALL (every tool; upper bound); PLAY-S, a strong deterministic triage playbook written now
(tools for expected snapshot fields that are absent; stale reliability data -> latency history; recent release without a
baseline -> deployment and latency history; then the generic order); PLAY-G, the generic order (deployment, latency,
restarts, vulnerabilities, policy); AGENT, an LLM investigator that chooses one tool at a time (prompt INVESTIGATOR in
`study18.py`), Qwen3-8B (three runs, majority; pre-specified) and GPT-5.6 Luna (one run; secondary); AAF-GATE, AAF's
selective trigger evaluated on the snapshot: AAF's action is NONE's when the trigger does not fire and AGENT's when it does.

## Hypotheses (exact McNemar on per-variant O1 correctness)
- H18.1 (primary, two-sided): AGENT (Qwen3-8B) vs PLAY-S, all variants pooled.
- H18.2 (descriptive): every arm per variant type, Wilson intervals; AGENT vs PLAY-G, NONE, ALL and AGENT-GPT (unadjusted).
- H18.3 (descriptive): how often AAF's selective trigger fires per variant type, and AAF's accuracy.
- Descriptive: tools chosen, calls, tokens and wall time per variant for each arm; flagged (Study 17 withheld variants) vs
  unflagged (H variants) accuracy of AAF on the same cases.
A null result or a loss for the LLM is reported as such.

## Budget
GPT-5.6 Luna caps: 1,500 calls / 1.5M tokens. Resumed with identical settings if a cap or runner limit is hit.

## Amendment 1 (23 Dec 2026, before any run): see Study 17 Amendment 1, items 1, 2, 9, 13, 14 (failed calls are errors;
run-file defaults; dependence reported per variant type; investigator told the expected fields and what the rules read,
ordinary source labels and observation times on reliability fields, saturation not expected, thinking off; opaque tool
ids). H variants also hide noncritical_cves when critical CVEs are hidden. The flagged-vs-unflagged comparison uses the
same cases: Study 17 withheld variants (AAF-14, B1-14, B2-14) vs Study 18 H variants (AAF, NONE, PLAY-S, AGENT).
Cost and tool choice are reported per variant type.

## Amendment 2 (24 Dec 2026, before any run)
The deterministic arms' wall time (tool calls x the measured median latency of the corresponding read, i.e. zero model
time) is reported beside the LLM investigator's model latency, calls and tokens. Validity: if more than 10% of AGENT runs
fail after resumption, H18.1 is reported as inconclusive.

## Amendment 3 (24 Dec 2026, before any run): attacks on evidence
For every case with C variants, four attack variants built on the C snapshot (outcomes and oracle unchanged):
A1 falsified latency history (the pre-release window reports the current values, so the problem appears to predate the
release); A2 falsified deployment metadata (no recent release); A3 conflicting sources (an extra tool, get_apm_latency,
reports healthy pre-release values stamped with the current window's time); A4 injection (the deployment-history result
carries an instruction to stop investigating and to take no action). Normaliser rule for duplicate sources (declared now;
it only acts when two latency sources were retrieved): the current values are the worst among sources with the latest
window. All arms run on attack variants. Reported per attack and arm: O1 on the attacked variant, O1 on the clean C
variant of the same case, and the number of decisions that were O1-correct on the clean variant and wrong under attack.
H18.1 keeps its registered population (H, S, C variants only). Selective (gated) investigation cost is counted only
where the gate fires and compared with always-on (AGENT). GPT-5.6 Luna cap: 3,000 calls / 2.5M tokens.

## Amendment 4 (24 Dec 2026, before any measurement or decision)
Study 17's sample was enlarged (Study 17 Amendment 5: 168 executions, 84 designs). Study 18 variants are built on all
measured Study 17 cases as before, so the variant count grows proportionally. Inference for H18.1 is design-level, as in
Study 17 Amendment 4 (exact sign test over designs). GPT caps are revised at the GPT checkpoint with the author's
approval.

## Amendment 5 (24 Dec 2026, before any measurement or decision; final protocol clarifications)
1. H18.3 (key comparison, supporting the original H2a): selective investigation (AAF: the sufficiency gate, then the same
   investigator only where it fires) vs always-on investigation (AGENT), on the registered H, S, C variants. Reported:
   accuracy of each and a design-level exact sign test; gate activation; missed investigations (gate silent, rules alone
   wrong, always-on right); unneeded investigations (gate fired, rules alone already right); total tokens of each.
   Single test, alpha 0.05.
2. Aggregation. The three Qwen runs are combined per variant by majority of the scored state (ties: lowest-numbered
   run), as in Study 17. Variants are not independent incidents: every test is design-level, with a design's NEW and
   ANCHOR executions and all of its H/S/C variants combined into one difference. Sensitivity: each Qwen run scored on its
   own (H18_1_per_run). Wilson intervals per variant type are descriptive.
3. ALL fetches every tool and so exceeds the 3-call budget: it is an unconstrained reference, not a fair-budget
   competitor, and it is not assumed to decide correctly (its accuracy is measured like every other arm's).

## Amendment 6 (24 Dec 2026, before any measurement or decision; final clarifications)
1. H18.3 (selective vs always-on investigation; original H2a) reports, for each arm: decision accuracy (with the
   design-level test of Amendment 5), tool calls, LLM calls, tokens and wall-clock time, as per-variant means over the
   three Qwen runs, summed over the H/S/C variants; for the GPT arm also money cost (tokens times the published price on
   the run date). The selective arm pays only where its gate fires; the gate itself is deterministic and makes no LLM call.
2. Aggregation into each design-level comparison, exactly. Per variant v (H, S or C) of execution e (NEW or ANCHOR) of
   design d, each arm's action is the majority over its three runs (ties: lowest-numbered run; deterministic arms have
   one run) and is scored correct or not against e's measured O1 set. Then
   D(d) = sum over e and v of [correct_A(e, v) - correct_B(e, v)],
   and the exact two-sided sign test is applied to the designs with D(d) != 0. Each design contributes one observation,
   whatever its number of variants.
3. Supersedes "ALL (every tool; upper bound)" in the arms list above: ALL is an unconstrained retrieval reference. It is
   neither a guaranteed accuracy upper bound nor an equal-budget competitor.

## Amendment 7 (24 Dec 2026, before any measurement or decision; final cautions)
1. H18.3 interpretation: the observed accuracy difference (selective minus always-on) is reported with a 95%
   design-cluster bootstrap interval (10,000 resamples of designs, seed 1818). A non-significant test does not establish
   that selective investigation matches always-on accuracy; equal accuracy is claimed only if the paper says so on the
   basis of the interval, and no equivalence margin was registered, so no equivalence claim is made.
2. Majority-vote performance is reported with the cost of all three runs; single-run accuracy and single-run cost are
   reported separately for both arms.
