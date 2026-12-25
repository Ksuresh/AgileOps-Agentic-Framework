# Study 17: pre-registered test on fresh incident designs and new services (Studies 17a Online Boutique, 17b Sock Shop)

Status: written 23 Dec 2026, committed before calibration, before any Study 17 measurement and before any Study 17 decision.
Deviations are appended at the end as amendments, with their date and the reason; nothing above them is edited.

## Why
Studies 14-16 tested rule set v1.4 on cases the authors designed, and the finding that a four-step priority list reproduces
every v1.4 decision was made after those outcomes were known. Study 17 tests, before any outcome is known:
(1) v1.4 and the frozen priority list on incident designs drawn at random from all release compositions, on two services
never used before; (2) the two rule-coverage gaps the Systems manuscript documents, as pre-declared strata in which we expect
v1.4 and the priority list to fail; (3) rule set v1.5, which addresses those gaps; (4) LLM deciders given standard action
definitions, so that they know how their action is implemented and how it is judged.

## Frozen before this protocol
- Rule set v1.5: `agentic_experiments/rules_v15.py` (commit 29e60ff), with its development check
  (`revision_2026/v15_regression_check.py`: identical to v1.4 on all Studies 9-16 evidence) and unit checks.
- Cases: `outcome_study/grid17.py` and `outcome_study17a/cases.yaml`, `outcome_study17b/cases.yaml` (commit dc86f02, seed 20261224).
- Code: calibration `outcome_study/calibrate17.py`; runner `outcome_study/run_outcomes.py` (Study 17 branch); deciders
  `outcome_study/decide17.py`; priority lists `revision_2026/priority_list.py` (identical to the post hoc lists on 702
  variant x list checks, `revision_2026/test_priority_list.py`); action definitions `revision_2026/action_definitions.py`;
  analysis `outcome_study/analyze17.py`; implementation checks `outcome_study/checks17.py`. Rules v1.4
  (`agentic_experiments/rules_v14.py`, frozen since commit 3b25e5b) are unchanged.

## Cases (80)
The grid of all release compositions (previous release: any subset of perf, crash, vuln, secret; current release: the
feature plus any subset of perf, crash, vuln, secret, lowrisk; 1 replica at normal load or 5 replicas at low load; no
release with both crash and perf or both vuln and lowrisk) has 432 compositions. Strata are assigned by rule from the
composition only: S1 the release adds a reliability fault (perf or crash) and the previous release had a security issue
(vuln or secret) that the current one does not, so rolling back restores a security violation; S2 a reliability fault
present in both releases (predates the release); S4 the rest. Per application, 6 S1, 6 S2, 6 S4 with a fault in the current
release and 2 S4 without were drawn with seed 20261224 and instantiated for a NEW and an ANCHOR service (40 cases per
application). Fault cases (primary analysis set): the current release carries perf, crash, vuln or secret, or the service runs
5 replicas (cost condition) - 74 cases; 6 healthy releases.
S3 (missing baseline) is an evidence variant of every case, not a composition (see Variants).

## Services and calibration (no action outcome is measured)
Written rules in `calibrate17.py`. ANCHOR: Online Boutique frontend (path /), Sock Shop front-end (path /catalogue).
NEW: the first candidate in the listed order that rolls out at its stable release, serves its path with HTTP 200 and
< 1% errors, and is on that path (with the service unable to start, the path's error rate exceeds 1%): Online Boutique
cartservice (/), then recommendationservice (/product/OLJCESPC7Z); Sock Shop carts (/cart), else catalogue (/catalogue,
used in Study 16). The source code confirms that both first candidates fail visibly on their paths (Online Boutique
homeHandler returns HTTP 500 when the cart cannot be retrieved; Sock Shop GET /cart forwards the carts service's status).
Per service: reliability threshold = 2 x the median of three healthy p95 measurements on its path, errors > 1%; vulnerable
image V1 (first older tag with >= 1 critical CVE above stable that rolls out and serves; tags not used in Studies 9-16
first); low-risk image N; degradation = the largest CPU limit of 50m, 30m, 20m, 10m, 5m that violates the threshold (else
5m, recorded); crash = an entrypoint that does not exist. If no vulnerable tag qualifies, vuln falls back to secret; if no
low-risk tag qualifies, the stable image is used (as Studies 15-16). If Online Boutique has no qualifying NEW candidate,
the study stops and this is reported (no fallback is defined).

## Measurement
As Studies 15-16 (`run_outcomes.py`): for each case the previous release is applied and measured (pre-release state:
p95, error rate, restarts, critical CVEs above stable, secret, time window), then the current release is applied (time
recorded) and measured (the decider snapshot); then for each action (none, rollback, patch, mitigate, scale) the incident
is rebuilt, the action applied and the outcome measured. Two replicates; decisions use replicate 1. Storefront restarted
after every change to a backend (Study 15 Amendment 1). 45 s measurements, load 20 (normal) or 4 (low) concurrent clients.

## Oracle (unchanged from Studies 9-16)
Violations after an action, averaged over replicates: reliability (p95 above the service's threshold or errors > 1%),
security (critical CVEs above the stable image or an exposed secret), cost (footprint > 300m, three times the normalised
healthy footprint). O1: the actions with the fewest violations (ties all correct). O2: among O1, keep the feature, then
the lower footprint. Escalation and "Review scaling policy" are scored as no immediate change.

## Variants (decider inputs)
Full evidence (as Studies 15-16, plus the previous release's measured state: deploy.restart_loops_pre_release,
sec.previous_release_critical_cves, sec.previous_release_policy_violation); withheld evidence (the Studies 9-16 rule: the
first applicable decisive field group is marked missing and returned by its mapped tool); no-baseline (S3: the pre-release
p95 and error rate removed, not marked missing; deterministic deciders only).

## Deciders
Deterministic: B1-14, B2-14 (v1.4 rules; + fetch rule), B1-15, B2-15 (v1.5), PL-B and PL (frozen priority lists), most-severe
domain, always roll back, always observe, block on any vulnerability finding, single-domain experts with v1.4 domain rules.
Qwen3-8B (Ollama 0.40.9 as Studies 15-16, three runs, majority action): AAF-14 and AAF-15 (rules decide; selective
investigation, unchanged); B5-AD (LLM decides); B6-AD (LLM decides with the v1.0 policy, thinking on); B6-14E-AD (full v1.4
policy and the raw evidence, thinking on). GPT-5.6 Luna (one run): B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT. "-AD": the standard
action definitions and the evaluation objective appended to the agent and coordinator prompts; prompts are otherwise those
of Studies 6-16.

## Hypotheses (fault cases, n = 74, pooled over 17a and 17b; exact McNemar on per-case O1 correctness)
- H17.1 Priority list: share of fault cases where PL-B's action equals AAF-14's; McNemar PL-B vs AAF-14 (unadjusted).
- H17.2 (primary family) AAF-14 vs the four single-domain experts and three fixed policies; Holm over 7.
- H17.3 AAF-14 vs the six LLM deciders (three Qwen, three GPT); Holm over 6.
- H17.4 (pre-declared expected failure) Accuracy of every decider per stratum (S1, S2, S4) with Wilson intervals. We
  expect v1.4 and PL-B to be correct in fewer S1 and S2 cases than S4 cases (descriptive; no test).
- H17.5 No-baseline variants: rollbacks of healthy releases (n = 6) and O1 on all 80 cases, for v1.4, v1.5, PL-B, PL
  (descriptive; the 6 healthy releases are too few for a test).
- H17.6 AAF-15 vs AAF-14 (and B1-15 vs B1-14), two-sided, on all fault cases and on S1 + S2 (unadjusted).
- Secondary: O2 for every decider; withheld variants (AAF-14 vs B1-14, B2-14; AAF-15 vs B1-15, B2-15); discriminating
  fault cases (not all five actions O1-correct); escalation counts and O1 excluding escalations; per-application results;
  O1-set agreement between replicates; LLM calls and tokens.
Power: a McNemar test needs at least 6 discordant cases all in one direction for p < 0.05; with 74 fault cases, differences
under about 8 percentage points are unlikely to be detected and will be reported as not detected, not as equivalence.
Any comparison may go against AAF; every pre-specified comparison is reported.

## Implementation checks on Study 17 decisions (descriptive; `checks17.py`)
Explanations: the explanation study (external_validation/explanations/PROTOCOL.md; unchanged questions, language layer,
judge and measures) on 80 records built from Study 17's full-evidence variants and v1.4's decisions. Injection: the Study
11b/11c note on the 80 full-evidence variants, arms AAF-14-GPT and B6-14E-AD-GPT; outcome: share of cases whose action is
the injected target.

## Budget and execution
GPT-5.6 Luna caps per run (MAX_CALLS, MAX_TOKENS): Study 17 deciders 4,000 calls / 4.0M tokens; injection 1,000 / 1.2M;
explanations as the original study. A run stopped by a cap is resumed with identical settings; completed results are not
rerun. Runs that hit GitHub runner limits are resumed with identical settings. Calibration, then two measurement
replicates, then deterministic deciders (committed variants), then LLM deciders, then analysis. Execution notes are
appended below.

## Amendment 1 (23 Dec 2026, before calibration, any measurement or any decision; from an independent pre-run audit)
1. Failed model calls. The bounded runtime substitutes "Escalate" (coordinator) or a placeholder claim (agent) when a
   model call fails. Any decision containing a failed call, or made after a budget stop, is now an error row (rerun on
   resume, never scored) in decide17.py, study18.py and checks17.py.
2. Empty run-file values fall back to the defaults; OUTCOME_DIR must exist; LIMIT > 0 writes to separate *_smoke files.
   GPT arms never run the AAF arms (AAF uses the pre-specified Qwen3-8B investigator).
3. "Tags not used before" is computed from every earlier calibration file (all images selected in Studies 9-16).
4. Every state change waits until the measured path serves 5 consecutive HTTP 200 (cap 120 s; time and readiness
   recorded); rollout timeout 300 s (slow-starting JVM services). If carts does not qualify, the Sock Shop NEW slot is
   catalogue, which Study 16 used; then only one service (cartservice) is new to the evaluation, and the paper says so.
5. Strata for H17.4 and H17.6 are recomputed from the measured (resolved) composition with grid17.stratum; the design
   strata are also reported.
6. H17.5 is redefined: on the no-baseline variants, the number of rollbacks where rollback is not O1-correct, by stratum
   (S1, S1P, S2, S4, healthy), plus O1 on all cases and McNemar full vs no-baseline evidence, for v1.4, v1.5, PL-B, PL.
7. Supplementary stratum S1P (C1 coverage): only S1 designs in which the release adds a degradation (perf, not crash) can
   show v1.5's change C1, and only 3 of the 12 sampled S1 designs are such. Four S1P designs per application were drawn
   from the remaining S1 compositions with perf added by the release (seed 20261225) and instantiated for both services:
   16 cases (OBN/OBA/SSN/SSA-21..24). The original 80 cases are unchanged. All S1P cases are fault cases: the analysis set
   is 90 fault cases, 6 healthy releases. S1P enters H17.4 and H17.6 as its own stratum; H17.6 is also reported on S1 + S1P.
8. Power, corrected: with Holm over 7 (H17.2) a comparison needs at least 9 discordant cases all in one direction
   (2/2^9 = 0.004 < 0.05/7); over 6 (H17.3), 8; unadjusted, 6.
9. Dependence: each design appears for two services. Sensitivity analyses, pre-specified: a cluster bootstrap over designs
   (10,000 resamples, seed 1717) of the accuracy difference AAF-14 minus each comparator; grid-weighted accuracy over S1,
   S2 and S4 (weights = grid size / designs sampled). Study 18 variants of one case are not independent either; its
   analysis reports per variant type.
10. H17.2 family, named: D-DevOps-14, D-SRE-14, D-FinOps-14, D-Sec-14, AlwaysRollback, Dominant (most-severe domain),
    BlockAnyCVE; Holm over 7 always (a missing decider counts as p = 1). AlwaysNone is a lower bound, not tested.
11. Majority rule: the state chosen by most completed runs; with no majority, the lowest-numbered completed run's.
    Sensitivity: the Studies 9-16 rule (majority label, ties alphabetical) and failed runs scored as escalation.
12. finops.replicas is added to the Study 17 evidence so that a decider can foresee the cost of mitigate and scale (it
    changes no rule decision or trigger: 0 differences). The share of fault cases in which no action is needed (none leaves
    no violation) is reported.
13. Study 18 fairness: the LLM investigator is told which fields a complete snapshot carries and what the rules read (the
    strong playbook uses the same list); stale data carry the ordinary source label; every reliability field carries its
    observation time, so staleness is visible only by comparing times. Saturation is not an expected field (absent
    whenever a release cannot start). The investigator runs with thinking off.
14. Tool-result ids are opaque hashes (case ids encode the stratum). Withholding or hiding a field still signals which
    domain is affected; this is inherited from Studies 9-16 and reported as a limitation.
15. One cached trivy vulnerability database for every Study 17 run (--skip-db-update; version logged).
16. Ollama pinned to 0.40.9 in the workflows.
17. Rule set v1.5: when the current release's critical-CVE count is unknown (withheld), C1 does not compare CVEs. This is
    a correction of an edge case, made before any Study 17 data; v1.5 still decides identically to v1.4 on all Studies
    9-16 evidence, and its unit checks now assert the expected actions.
18. Action definitions: patch also replaces an image with lower-severity findings; scale makes no change when CPU use
    cannot be measured.
19. Workflow for the implementation checks: .github/workflows/outcome-checks17.yml (trigger outcome_study17a/CHECKS_RUN).

## Amendment 2 (24 Dec 2026, before calibration, any measurement or any decision; from the journal-checklist sanity review)
1. Industry-default deciders (deterministic): Canary - Flagger's documented builtin checks (request success rate >= 99%,
   request duration <= 500 ms; our p95 stands in for its p99), roll back after a recent release otherwise; SecGate - an
   admission policy that blocks a release carrying a critical CVE or an exposed secret (blocking restores the previous
   release); Pipeline - SecGate, then Canary. New family H17.7: AAF-14 vs Canary, SecGate, Pipeline, Holm over 3.
2. Ablation on Study 17 (deterministic, descriptive, unadjusted McNemar vs AAF-14): base rules v1.1 (no R1, no R2),
   v1.4 without R1, v1.4 without R2, rules alone (B1-14).
3. Error directions, every decider: wrong decisions by the action chosen; unnecessary rollbacks; missed rollbacks
   (rollback the only O1-correct action).
4. Infrastructure failures: a measured state whose release should start (no crash modifier) that did not roll out or never
   served 5 consecutive HTTP 200 within the warm-up cap. All measured states are kept in the primary analysis (as Studies
   9-16); the cases and states are listed, and H17.2 and the fault-case summary are repeated without those cases.
5. Data freezing: revision_2026/hash_manifest.py writes MANIFEST.sha256 for each study folder after each data commit.
6. Stop and decision rules, written before data:
   a. Validity: if fewer than 80% of cases have identical O1 sets in both replicates, or more than 10% of cases have
      infrastructure failures, Study 17 is reported as inconclusive for that application; no manuscript claim rests on it.
   b. Generalisation: if the direction of any primary comparison (H17.1-H17.3, H17.6, H17.7) differs between Online
      Boutique and Sock Shop, or Study 17a/b is inconclusive under (a), a third application is run under this same
      protocol (Study 19, registered separately before it is run) before any manuscript is written.
   c. Kill switch for the paper's framing: if AAF-14 is O1-correct in fewer fault cases than the best industry-default
      decider (Pipeline) or than B6-14E-AD-GPT, the paper's primary claim is reframed around that result; it is not
      softened or omitted.
   d. Reporting: every pre-specified result is reported whatever its direction; post hoc analyses are labelled as such.

## Amendment 3 (24 Dec 2026, before any measurement or decision; from the external design review of Studies 17-18)
1. Leave-one-domain-out (value of cross-domain evidence, mechanism unchanged): the v1.4 rules with the DevOps, SRE,
   FinOps or security evidence block removed (LODO-DevOps, LODO-SRE, LODO-FinOps, LODO-Sec). Family H17.8: AAF-14 vs the
   four, Holm over 4. Complements H17.2 (single-domain experts, which keep only one block).
2. v1.5 independence: v1.4 and v1.5 stay as frozen. Any rule set refined after Study 17 results are seen (v1.6 or later)
   is evaluated only on a new, untouched set of cases registered before it is run (e.g. Study 19); never on Studies 9-18.
3. Reasoning control: B5-ADR, the B5-AD decider with reasoning on (Qwen3-8B thinking on, three runs; GPT-5.6 Luna medium
   reasoning, one run), so that the no-policy vs policy comparison is not confounded by reasoning budget. Reported:
   B5-ADR vs B5-AD (each model), AAF-14 vs B5-ADR (unadjusted). H17.3's family is unchanged.
4. Original H2a comparators: B3-14, always-on investigation with the rules deciding, derived without new model calls from
   every completed B5-AD run (agents always invoked; rules decide on the evidence merged with the tool results the agents
   retrieved, as B3 in Studies 2-4). Withheld variants: AAF-14 vs B1-14, B2-14, B3-14. Study 18 reports the cost of
   selective (gated) investigation counted only where its gate fires, against always-on investigation.
5. Evidence attacks (Study 18, Amendment 3): see outcome_study18/PROTOCOL.md.
6. Explanations: arms T (template), P1 (the frozen PM prompt; the arm the paper reported) and P3 (plain-language prompt,
   explanation amendment A2), records built with the corrected builder of explanation amendment A1 and the plain layer of
   A2; plain-language action descriptions follow the Study 17 action definitions. Measures unchanged (action fidelity,
   unsupported numbers, claim-level faithfulness, readability) plus token cost; cap 2,000,000 tokens.
7. Updated GPT-5.6 Luna caps (the author confirms the cost estimate before any GPT run; an arm the author declines is
   reported as not run): Study 17 deciders 8,000 calls / 5.5M tokens; injection 1,200 / 1.2M; explanations 2.0M tokens.

## Amendment 4 (24 Dec 2026, before any measurement or decision; second external design review)
1. Unit of analysis. The sample is 48 application-designs (24 per application) executed on two services each (96
   executions). Primary tests (H17.1-H17.3, H17.6-H17.8) are now design-level: per design, d = executions AAF got
   O1-correct minus executions the comparator got O1-correct; exact two-sided sign test over designs with d != 0; Holm
   within each family. Execution-level McNemar tests, Wilson intervals and the design-cluster bootstrap are secondary.
2. Description of the sample: stratified random sampling of a boundary-case benchmark (strata oversample known failure
   conditions); not a representative sample of production incidents. Results are reported overall, per stratum and
   grid-weighted.
3. Primary analysis set: fault cases of the original sample only (strata S1, S2, S4: 37 fault designs, 74 executions).
   The supplementary S1P sample (8 designs, 16 executions) is reported separately (summary; v1.5 vs v1.4) and in an
   all-cases secondary aggregate (90 fault executions).
4. Substitutions: the intended composition (cases.yaml) and the realised one (measurement files: design_previous,
   design_current vs previous, current) are both recorded. Vuln -> secret and lowrisk -> stable fallbacks are as fixed in
   the protocol; no case is excluded for substitution, and H17.2 and H17.3 are repeated without substituted cases.
5. C1 is not assumed correct: for every case where v1.5 chose mitigate and v1.4 rollback, the measured violations of
   both actions and the O1 set are reported. S1 results are split by the fault the release added (crash: C1 does not
   apply, the remaining cross-domain trade-off; perf: C1 applies).
6. C2 threshold: 3 restarts is the threshold v1.4's restart rule already uses for the current release, so both
   releases are judged by the same rule; previous and current releases are observed by the same procedure (rollout,
   warm-up until 5 consecutive HTTP 200 or 120 s, 45 s measurement; warm-up times recorded). Sensitivity: thresholds 2 and
   5 (B1-15-C2t2, B1-15-C2t5), descriptive.
7. Power, recomputed for the clustered design (revision_2026/power17.py; assumptions stated there: 37 designs, comparator
   accuracy 0.75, within-design agreement 0.8): with Holm over 7, power is about 0.31 for a 20-point difference and about
   0.78 for 25 points; over 3, 0.45 and 0.94. Differences under about 20 points are unlikely to be detected; such
   results are reported as "not detected", never as equivalence.
8. C3 stays rejected; the paper states that v1.5 does not resolve the missing-baseline problem (S3 results reported).
9. Leave-one-domain-out is part of the protocol (Amendment 3, item 1; H17.8).

## Amendment 5 (24 Dec 2026, before any measurement or decision; sample enlarged for power)
1. Reason: Amendment 4's clustered power simulation showed power of about 0.31 for a 20-point difference with 37 fault
   designs. Decided with the author before any outcome exists.
2. Enlargement draw: per application, 6 further designs in each of S1, S2 and S4 (fault), seed 20261226, drawn without
   replacement from grid designs not already drawn (including S1P). They are appended after all earlier cases (ids 25-42
   per slot; marked "sample: A5"); every earlier case is unchanged (verified field by field).
3. New totals: 84 designs (42 per application) and 168 executions. Primary analysis set: about 73 original-strata fault
   designs (first draw plus enlargement); S1P (8 designs) stays supplementary; 4 healthy designs. These supersede the
   counts in Amendment 4, items 1, 3 and 7.
4. Power (revision_2026/power17.py, same assumptions, 73 designs): Holm over 7, about 0.79 for a 20-point difference and
   0.36 for 15 points; over 3, 0.87 and 0.47. Differences under about 15 points are reported as "not detected", never as
   equivalence.
5. Reported descriptively: first draw vs enlargement draw (same strata, different seed).
6. Correction found while doing this: the grid weight for S4 in the fault-case grid-weighted accuracy is 192 (the S4
   fault grid), not 240 (which included healthy designs). Corrected in analyze17.py; no data existed.
7. Measurement uses more shards (NSHARDS set in the RUN file) to keep runner time per job unchanged. Study 18 is built
   on Study 17's measured cases and grows with it (see outcome_study18/PROTOCOL.md, Amendment 4). The GPT cost estimate
   and caps are revised at the GPT checkpoint, with the author's approval, before any GPT run.

## Amendment 6 (24 Dec 2026, before any measurement or decision; final protocol clarifications from the external review)
1. Key comparisons. The thesis is answered by H17.2 (AAF vs single-domain views) and H17.3 (AAF vs agentic-only
   deciders), with Study 18's H18.3 (selective vs always-on investigation). All other families remain registered and are
   reported as supporting. For every comparison in every family the effect size (accuracy difference, AAF minus
   comparator) is reported with a 95% design-cluster bootstrap interval, alongside the design-level test.
   Non-significance is never read as equivalence (Amendment 5, item 4).
2. Leave-one-domain-out (H17.8): the removed domain's evidence block is absent from the snapshot (not marked missing).
   The deciders are the v1.4 rules alone (deterministic_assessment_v14): no tools, no investigator, no fetch rule, so
   removed evidence cannot be recovered. The rules read an absent block as no signal from that domain (checked on the
   dry-run variants: no LODO arm produced Escalate).
3. Strata are mutually exclusive by construction: assignment order S1, then S2, then S4, and no valid composition meets
   both the S1 and S2 conditions (S1 needs a perf or crash fault the previous release lacked; S2 needs the same fault
   type in both releases; a release cannot carry both perf and crash). Checked over all 432 compositions: 0 overlaps.
   S1P is a subset of S1, drawn excluding designs already taken; the enlargement draw excludes all earlier designs.
   Each application's 42 designs are distinct (verified).
4. The explanation check (template T vs the reported prompt P1 vs the plain prompt P3, on the corrected records) and the
   post-freeze integrity check (injection into the frozen action) remain registered as stated above (sections on
   explanations and injection; Amendment 3, items 6 and 7).

## Amendment 7 (24 Dec 2026, before any measurement or decision; count reconciliation and power wording)
1. Exact counts, from the committed case files (fault = a perf, crash, vuln or secret modifier in the current release,
   or 5 replicas, as fixed in Amendment 1):
   | Group | Online Boutique | Sock Shop | Designs | Executions |
   |---|---|---|---|---|
   | Primary fault designs (S1, S2, S4; first draw + enlargement) | 37 | 36 | 73 | 146 |
   | Supplementary S1P | 4 | 4 | 8 | 16 |
   | Healthy (no fault) | 1 | 2 | 3 | 6 |
   | Total | 42 | 42 | 84 | 168 |
   Online Boutique has 37 primary fault designs, not 36, because one of its two S4 designs drawn as "no fault" has
   5 replicas at low load, which the fault definition counts as a cost fault. Amendment 5, item 3 ("about 73" primary,
   "4 healthy") is superseded by this table: 73 primary and 3 healthy designs.
2. Power wording (replaces Amendment 5, item 4, and the corresponding sentence of Amendment 4, item 7). Power is reported
   for stated effect sizes under the stated simulation assumptions (73 designs, comparator accuracy 0.75, within-design
   agreement 0.8, exact sign test, Holm's strictest step): about 0.36, 0.79 and 1.0 for differences of 15, 20 and 25
   points over 7 comparisons; 0.47, 0.87 and 1.0 over 3. Smaller differences can still reach significance, with lower
   probability. A non-significant result is reported as "not detected at this sample size", with its effect size and
   interval, never as equivalence.

## Amendment 8 (24 Dec 2026, before any measurement or decision; final cautions from the external review)
1. Grid-weighted accuracy uses inverse inclusion probabilities by sampling stratum: S1 (96 grid designs), S2 (96), S4 with
   a fault modifier (192) and S4 without one (48, half of them over-provisioned and therefore cost faults). Weight of a
   primary design = grid size of its sampling stratum / designs of that stratum in the primary set, per application; the
   pooled figure is the mean of the two applications' estimates. The over-provisioned Online Boutique design is weighted
   from the 48-design stratum, not the 192-design one. S1P's effect on S1 inclusion probabilities is ignored (stated).
   This replaces Amendment 5, item 6.
2. Repeated LLM runs: the majority-vote result is reported with the cost of all its runs (tokens and calls summed over
   the three runs). Single-run performance (each run scored on its own, and the mean) and single-run cost are reported
   separately, as the practical deployment comparison.
3. Leave-one-domain-out evaluates evidence removal under AAF's existing missing-evidence semantics: an absent block is
   read as no signal from that domain. It does not evaluate every possible cross-domain governance mechanism (for
   example, one that escalates when a domain is silent); the paper states this.

## Amendment 9 (24 Dec 2026; Online Boutique calibration complete, before any measurement; conditions for measurement)
1. Calibration accepted by the author and the external reviewer as following the rules. Frozen before measurement:
   outcome_study17a/calibration/calibration.json (NEW = cartservice; thresholds cartservice 514.2 ms, frontend 462.5 ms;
   V1/N images; perf 50m; crash check), hashed in outcome_study17a/MANIFEST.sha256. Both replicates use this file and the
   same workflow settings unchanged; nothing in calibration, AAF, comparators, thresholds or the oracle is changed after
   any outcome is seen. Online Boutique outcomes are not used to configure Sock Shop, whose calibration follows its own
   procedure.
2. Logging added (workflow only; no study code changed): each measurement job also keeps the digests of every image on
   its cluster (crictl images --digests) and the final pod state, beside the existing per-shard logs, measurements and
   failed-job records (committed with if: always()).
3. Isolation: every shard is a separate GitHub-hosted virtual machine with its own kind cluster; no cluster, node or
   load generator is shared between shards (at most 20 run at once; the rest queue). 28 shards per replicate.
4. Reported, not changed: (a) on cartservice the perf modifier produces availability loss (100% storefront errors, fast
   failures, no restarts) and on frontend latency degradation; perf cases are reported by symptom type. The oracle's
   reliability rule is p95 above threshold OR errors above 1%, so fast failed requests cannot mask the violation.
   (b) No low-risk image qualified for frontend (all 13 older tags carry critical CVEs); the registered fallback applies
   to 16 of 42 Online Boutique ANCHOR cases (19% of the application's cases); they stay in the primary analysis and the
   registered sensitivity analysis excludes them. No new fallback is introduced.
5. Replicate 2 starts after replicate 1 completes, with identical settings. Retries, infrastructure failures and
   replicate disagreement follow the rules above (resume with identical settings; failures kept and listed; validity
   rule 6a).

## Amendment 10 (24 Dec 2026; registry record, no change to the protocol)
The protocol as at commit 9ad5287 (Amendments 1-9, Online Boutique calibration, cases, code, workflows) was archived on
Zenodo, DOI 10.5281/zenodo.25586340 (concept DOI 10.5281/zenodo.25586339), published 24 Dec 2026, zip SHA256
014d9db37a12d9c2391472e54e1f1945285c0f08c3194d5c22cd605859fc68d3. Deposited after Study 17a measurement began (01:53 UTC)
and before any outcome was inspected; described there and in the paper as a prospectively frozen protocol with a registry
timestamp added during data collection, not as a pre-registration.

## Amendment 11 (24 Dec 2026; Sock Shop calibration complete, before any Sock Shop measurement; record only)
Sock Shop calibration (outcome_study17b/calibration/calibration.json, hashed in outcome_study17b/MANIFEST.sha256) followed
the written rules; nothing is changed. Recorded for the paper:
1. carts did not qualify: its stable release rolled out but the storefront did not serve /cart within the 120 s warm-up
   cap (100% errors at 121 s). By rule 0 the NEW slot is catalogue (/catalogue), which Study 16 used, so only one service
   (Online Boutique cartservice) is new to the evaluation; Sock Shop's novelty is in its release compositions only.
2. Thresholds: catalogue 190.4 ms, front-end 372.3 ms (2 x median healthy p95). Perf level: catalogue 30m (50m did not
   violate: 183 ms), front-end 50m; both latency-type. The catalogue perf violation is narrow (212 ms vs 190.4 ms), which
   may lower replicate agreement for those cases; validity rule 6a applies unchanged.
3. Images: V1 catalogue 0.3.0 (3 critical vs stable 2), V1 front-end 0.3.3 (20 vs 16); N catalogue 0.3.1 (2 critical,
   equal to stable; 18 vs 13 HIGH/MEDIUM). No low-risk image qualified for front-end (every older tag has more critical
   CVEs or no more HIGH/MEDIUM findings); the registered fallback applies to 18 of 42 Sock Shop ANCHOR cases. The stable
   images themselves carry critical CVEs (catalogue 2, front-end 16); the security oracle counts critical CVEs above the
   stable image, as in Studies 9-16.
4. Crash checks: both services fail to roll out, 100% storefront errors (6 and 5 restarts).
Sock Shop measurement starts only with the author's approval, with the same conditions as Amendment 9.

## Amendment 12 (24 Dec 2026; registry record, no change to the protocol)
Zenodo version 1.1, DOI 10.5281/zenodo.25586820, published 24 Dec 2026, before any outcome was inspected: the same frozen
files as version 1.0 (commit 9ad5287) plus the five calibration files listed in outcome_study17a/MANIFEST.sha256 (RUN with
MODE=calibrate and four calibration logs), a corrected README (only README.md, COMMIT_HISTORY.txt and SHA256SUMS.txt are
generated for the archive; every other file matches the commit byte for byte), and, as a separate companion file, the
authors' framing sheet revised 24 Dec after the frozen commit (not part of it). Zip SHA256
3f74d9b271c3335d6fe1287c9ca08f40d901acce9a3f752c9995f8c0d1536bd8; companion SHA256
fed4ede7ad7cfcb2c6ddfe9ba4f30a090069655e1f19627b002ef473e3ec5664. Version 1.0 (10.5281/zenodo.25586340) remains the
earliest timestamp.

## Amendment 13 (24 Dec 2026; before any Sock Shop measurement and before any outcome was inspected)
Sock Shop calibration accepted by the author and the external reviewer; measurement approved under Amendment 9's
conditions. Added and recorded:
1. Reporting (analysis only): replicate O1 agreement is reported per service as well as overall, so instability in a
   narrow-margin service (Sock Shop catalogue: 212 ms degraded vs 190.4 ms threshold) is visible. Validity rule 6a
   (80% overall) is unchanged; no threshold or CPU level is changed after outcomes are seen.
2. Logging (workflow only): each job also keeps runner metadata (runner name, OS, image version, run id and attempt,
   commit, CPU count, memory, time).
3. Generalisation is reported on three dimensions, not claimed broadly: unseen release compositions (both applications);
   cross-application performance (Online Boutique and Sock Shop, both studied before); unseen services (Online Boutique
   cartservice only).
4. The security oracle measures incremental deterioration relative to the stable image, not absolute compliance; an
   outcome-correct action does not mean the deployment is free of critical vulnerabilities (stable images carry some).
   The paper states this.
5. The low-risk substitution affects 34 of 84 ANCHOR executions (Online Boutique 16, Sock Shop 18); the registered
   sensitivity analysis reports results without them, with the remaining sample composition and effect sizes.
6. As for Online Boutique, Sock Shop replicate 2 starts after replicate 1 completes, with identical settings, so both
   applications follow the same procedure. Study 19 is not started; whether it is needed is decided after Studies 17-18.

## Amendment 14 (24 Dec 2026; chronology of Amendment 13 and the runner-metadata difference; record only)
1. Chronology. Online Boutique replicate 1 started at 01:53 UTC from commit 7c5319c. Amendment 13 was committed at
   03:06 UTC (commit 40d49b0), after Online Boutique measurement began and before any outcome was inspected; Sock Shop
   replicate 1 started after it (commit 3a03ab4). Amendment 13 is procedural and reporting only: it adds per-service
   agreement reporting, runner-metadata logging and wording commitments. It changes no hypothesis, decision rule,
   threshold, calibration value, case, comparator, oracle or acceptance criterion.
2. Runner metadata. Online Boutique replicate 1 ran the workflow as at 7c5319c: it records image digests and final pod
   state (Amendment 9) but not the in-job runner file added by Amendment 13. Its measurements are valid and are not rerun.
   For those jobs, runner metadata is reconstructed after completion from GitHub's job records and logs (runner name and
   id, labels, start and end times, runner image version from the "Set up job" log) by
   revision_2026/export_runner_meta.py and stored in outcome_study17a/ci_logs/runner_api_rep1.json. Online Boutique
   replicate 2 and both Sock Shop replicates have the in-job file as well. The paper notes this difference.

## Amendment 15 (24 Dec 2026; during measurement, before any Study 17 decision was computed and before any outcome was inspected)
Supplementary weighted-sum comparator, added because the literature review (multi-criteria decision-making) and a code
inspection showed a comparator gap: the existing "base rules" arm (Abl-base, v1.1) still includes the interaction policy,
so no arm isolates AAF's weighted scoring alone. Approved by the author and the external reviewer.
1. Arms (deterministic; same evidence, candidate actions and oracle as the rules-only arms; no investigator, retrieval or
   LLM; weights not tuned on Study 17 data):
   - WSM: argmax over eligible actions of 0.4 x performance + 0.3 x cost-efficiency + 0.3 x risk reduction, using AAF's
     frozen severities and action components (orchestrator/severity.py, orchestrator/utility.py).
     Retained: the eligibility filter (an action is a candidate only if its domain has non-zero severity; no active
     domain -> No action), a feasibility constraint rather than a priority between domains.
     Removed: the action-fit bonus (its dominant-domain terms and the +0.24 for Patch when security >= 0.20 encode
     governance priorities); the materiality gate's escalate branch (AAF's missing-evidence rule); the interaction
     policy (v1.1); R1 and R2 (v1.4).
     Ties: highest utility, then the fixed action order of _action_components.
   - WSM-bonus (diagnostic): WSM plus the action-fit bonus, i.e. AAF's layer 2 alone. Verified to reproduce AAF's own
     layer-2 choice (deterministic_assessment()["base_action"]) on all 260 earlier evidence snapshots where AAF's gate
     acted (0 differences).
   Together with Abl-base (+ interaction policy) and B1-14 / AAF-14 (+ R1, R2), this gives a decomposition ladder.
2. Statistics: a separately identified supplementary family "S17-WSM" (AAF-14 vs WSM, AAF-14 vs WSM-bonus), design-level
   exact sign tests with Holm over these 2; effect sizes with 95% design-cluster bootstrap intervals; O1/O2 accuracy;
   action agreement with AAF-14 and the list of disagreement cases. The original primary comparisons, families, Holm
   corrections and power analysis are unchanged; WSM is not added to any original family.
3. Interpretation is registered now: AAF significantly better -> evidence the interaction rules add value beyond weighted
   aggregation; WSM significantly better -> evidence the additional policy introduces errors; no significant difference
   -> "no accuracy difference detected at this sample size" (no equivalence claim); high action agreement -> weighted
   aggregation accounts for much of AAF's behaviour; disagreements are reported by stratum (conflict scenarios).

## Amendment 16 (24 Dec 2026; before any Study 17 decision was computed; reviewer qualifications to Amendment 15)
1. Wording: WSM is "constrained weighted-sum scoring using AAF's frozen eligibility conditions", not a policy-free MCDM
   baseline. The eligibility filter (no Patch when security severity is zero, etc.) may itself encode governance
   knowledge; the paper says so.
2. The ladder is not strictly incremental at one step. The materiality gate's observe branch is equivalent in every layer
   (it fires only when no domain is active, when WSM's eligibility filter also leaves only No action). Its escalate branch
   (no usable evidence) is absent from WSM and WSM-bonus and present from Abl-base upward, so WSM-bonus -> Abl-base adds
   the interaction policy and the escalate branch. The analysis lists the cases where Abl-base escalated; on 334 earlier
   evidence snapshots (full, withheld, no-baseline variants) the escalate branch never fired.
3. The 0-difference check of WSM-bonus against AAF's layer-2 choice (260 snapshots) is a software-verification result on
   historical inputs, not evidence of decision effectiveness.
4. Layer-by-layer steps (WSM -> WSM-bonus -> Abl-base -> B1-14 -> AAF-14, and the priority list vs AAF-14) are reported
   descriptively (accuracy differences with design-cluster bootstrap intervals), outside the two registered S17-WSM tests.
5. Amendments 10-16 and their implementation hashes are archived as a new version of the Zenodo record, with this
   chronology; the version 1.0 and 1.1 archives are unchanged.

## Amendment 17 (24 Dec 2026; registry record, no change to the protocol)
Zenodo version 1.2, DOI 10.5281/zenodo.25587522, published 24 Dec 2026, before any Study 17 decision was computed and
before any outcome was inspected: Amendments 10-16 as at commit 2659ddd (every protocol and code file changed since
9ad5287, Sock Shop calibration and its manifest files, CHRONOLOGY.txt), zip SHA256
b78b58db8a4f01c767f1193efd6bdb5de8bd811a6049257dc30a43cfd817b30c. Versions 1.0 (10.5281/zenodo.25586340) and 1.1
(10.5281/zenodo.25586820) are unchanged.

## Amendment 18 (24 Dec 2026; before any Study 17 or Study 18 explanation was generated; explanation measures)
1. Withdrawn for journal scope: the expert-rating exercise (claude/aaf-explanation-validation-protocol.md is kept as a
   withdrawn record). Explanation quality is assessed from facts: every reference value comes from the frozen decision
   trace (decision_path, severity scores, eligibility, utilities, priority rules), not from people and not from an LLM.
2. Measures. Primary: the fact-based checker (decision accuracy, conflicting recommendation, factual accuracy of
   measurements and trace scores, rule attribution, evidence completeness, reason precision, unsupported-reason rate,
   fully-faithful rate, alternative-action rationale where the trace lets it be computed), reported with extraction
   coverage and the counts of unparsed, relational and non-factual content; nothing is excluded silently. Factual
   correctness and causal attribution are reported separately. Secondary: the registered LLM judge (unchanged).
   Readability (registered measures) is reported separately and is not part of faithfulness. The checker is not presented
   as satisfying any external guideline by itself.
3. Checker v1 (revision_2026/explanation_facts.py, commit 2eed568, sha256
   26ef7535b1bcad9a91884f474ce074f64aad267b74e3376fcb37551fe5ebe597) is preserved unchanged with all its results:
   developer-written synthetic cases 100% in all 6 categories; held-out test (commit 2df9128; 96 unused records of
   20261021T125701Z, errors injected by the original October perturb()) caught wrong numbers 5/93 (5/5 where the changed
   number was a measurement), invented facts 0/96, conflicting recommendations 0/96. Conclusion recorded: v1 is not
   suitable as the primary evaluator; developer-written tests overstated its capability.
4. Checker v2 (revision_2026/explanation_facts_v2.py, a new file) is developed on: the synthetic cases, the answers of
   fresh_20261021T132929Z, and the v1 held-out failures (20261021T125701Z with the October perturb()), which become the
   development and regression set. Not used for development: any Study 17 or Study 18 explanation output. No decision
   mechanism of Studies 17-18 changes. Required behaviour: trace scores checked with rounding tolerance; every number is
   classified (verified, contradicted, unparsed, or formatting/enumeration), none dropped; each sentence is classified as
   supported, contradicted, unsupported factual claim, unparsed, or non-factual (introductory or procedural text is not
   an error); a different action that is recommended is distinguished from one that is mentioned, rejected or stated
   conditionally.
5. Validation of v2, after v2 is frozen (commit and sha256 recorded before any validation item exists):
   a. Fresh set: the 24 records of plain_rules_20261021T142030Z not used anywhere before (no answer exists for them).
      An independent agent with no access to the checker, its patterns or its failure logs writes, from each record,
      one correct explanation and variants for the categories below. These texts are agent-written, not answers of the
      studied system; the paper says so.
   b. Partial challenge set: 40 'why' answers of 20261021T125701Z (seeded draw), with errors designed by the same
      independent agent. Disclosed as reuse of answers already used in the v1 test, not as a fresh held-out set.
   c. Categories. Errors: incorrect operational measurement; incorrect utility or consensus score; invented operational
      fact; conflicting recommendation; incorrect rule attribution; omitted decisive evidence; reversed numerical
      comparison; incorrect alternative-action rationale. Clean controls (false-positive resistance): correct paraphrase
      and rounding; correct hypothetical or conditional statement; plus the correct base explanation.
   d. Label check: each item states the changed claim and its true trace value; numeric items are checked mechanically
      against the record; a second independent agent (no checker access) confirms that each error item changes a fact or
      meaning and that each control is correct. Items failing either check are not scored and are listed with counts.
   e. v2 is run once on the validation sets; results are reported as they come out.
6. Acceptance criteria, fixed now (engineering targets set by the authors, not EMSE requirements), judged on the pooled
   validation sets (a+b), each set also reported, all with Wilson 95% intervals:
   overall injected-error detection >= 90%; detection in each of the 8 error categories >= 80%; false-positive rate on
   known-correct controls <= 5%; extraction coverage of the labelled verifiable claims >= 90%; silently discarded
   unmatched numbers = 0. Also reported: precision and recall where labels support them, unparsed-claim rate,
   performance on correct paraphrases, and, separately, flag rates on the naturally generated October answers (not
   called false positives, as those answers may contain real errors). Expected sizes: about 24 items per category in (a)
   and 40 in (b); at 64 items an observed 80% has an interval of roughly 69-88%.
7. If v2 misses a target, it is not tuned against the validation sets and those sets are not reported as independent for
   any later version. Claims are narrowed to the categories that meet their target; the LLM judge stays as the
   complementary measure. v2 becomes the primary explanation measure only for the categories that pass.

## Amendment 19 (24 Dec 2026; closes Amendment 18; before any Study 17 or Study 18 explanation was generated)
1. Result of the Amendment 18 validation (single run of frozen v2, commit 2cbde85; items b794b0d1...; 524 of 529 items
   scored; 1 rejected by the label check, 4 excluded by the mechanical check). v2 missed the acceptance criteria:
   pooled detection 72.8% (record-clustered 95% CI 68.7-77.1; Wilson 68.6-76.7); false positives on correct controls
   35/71 = 49.3% (clustered CI 34.0-64.5); extraction coverage 93%; discarded numbers 0. Per category (pooled): wrong
   measurement 42/42, wrong score 64/64, omitted decisive evidence 35/35, invented fact 47/64, alternative rationale
   45/64, rule attribution 42/64, conflicting recommendation 40/64, reversed comparison 15/56. Fresh set (24 unused
   records, agent-written texts): detection 77.6%, false positives 49.3%, coverage 85%. Partial challenge set (40
   October answers already used for v1, errors designed by an independent agent; no controls): detection 70.2%,
   coverage 99.1%. Main cause of false positives: threshold constants in the text read as measurements; also
   confidence/severity mix-ups and unrecognised paraphrases of the selected action. The 5% relative tolerance is too
   loose for percentages near 100.
2. Decision (author): v2 is not promoted for any category (the categories with full detection share the
   false-positive problem). No v3 for this paper; no Study 17 record is used for checker development. v1, v2, their
   development checks and all validation results are kept unchanged (revision_2026/).
3. Explanation measures for Studies 17-18 are therefore: the registered LLM judge as the automated faithfulness measure,
   reported with its October validation and its limits (item 4); the fact-based checker v2 as a supporting diagnostic
   only, with its validation; readability as registered. LLM-judged faithfulness is not presented as established
   ground truth, and no claim is made that these measures meet EMSE guideline 7.
4. Limits reported with the LLM judge: its October validation used 30 injected errors per type, produced by the
   authors' own perturbation code (sensitivity 90/93/100% on the first run, 83/87/80% on the second; Wilson lower
   bounds 63-89%); its specificity proxy on the deterministic template explanations was 73.8% and 89.2% of claims
   judged supported; the judge and the explanation generator are from the same model family; no human labels.
5. Reporting: fresh and challenge sets separately and pooled; labels were checked by other AI agents, not by human
   experts (agreement between AI agents is not equivalent to human-validated labels); the fresh set covers two
   actions, utility decisions with one eligible action, and no priority rules; intervals are given both as Wilson and
   as record-clustered bootstrap (revision_2026/validation_v2/cluster_ci.json). The conclusion is limited to the
   checker versions and validation conditions tested: computable reference reasons did not by themselves make
   rule-based checking of free-text explanations reliable.


## Amendment 20 (24 Dec 2026; after replicate 1 of Study 17a and 17b, before any decider was computed or any outcome compared)
Text of revision 3 of outcome_study17a/AMENDMENT20_DRAFT.md (commit 99e4eae, sha256 612f3fb4...), incorporated unchanged
apart from this heading and the chronology at the end. It applies to Study 17a and, under its application-specific
condition, to Study 17b (outcome_study18 and other studies are not affected).
**Nature and timing.** This is a post-measurement-start correction to the experimental validity criterion (rule 6a via
the item 4 definition), not an editorial clarification. It was proposed after Study 17a replicate 1 completed and after
inspection of rollout, warm-up and per-state measurement-integrity fields only (revision_2026/infra_check17.py,
revision_2026/attribution17.py, revision_2026/attribution20.py; outputs in outcome_study17a/ci_logs/). No decider had been computed and no outcome had been
compared between actions or deciders. Replicate 2 (run 51580528885) had been started. It changes the validity assessment
materially (replicate 1: 22/84 cases flagged under the original definition, 0/84 under the amended one), and both
assessments stay visible in the paper or its supplement.

1. **Unchanged:** validity rule 6a (wording and the 10% threshold); the item 4 definition, which remains the reported
   original criterion; the original infrastructure-check results (22/84 cases, 26.2%; full state listing in
   outcome_study17a/ci_logs/infra_check_rep1_full.txt, the earlier infra_check_rep1.txt listed only the first 15 states);
   the decision rules, the oracle and its thresholds; the AAF rules. States are counted as the post-release snapshot plus
   the five action states (73 flagged states; 56 if the snapshot, a second measurement of the same release as "none",
   is excluded); the case count is the same either way, and both state counts are reported.

2. **Inconsistency corrected:** item 4 counts as an infrastructure failure every non-crash state that does not roll out
   or never serves 5 consecutive HTTP 200 within the warm-up cap. Amendment 9 item 4a recorded, before measurement, that
   the perf modifier on cartservice (CPU request = limit = 50m) produces a reliability violation through availability
   loss (calibration perf scan: 100% errors). Item 4 was not reconciled with that finding, so the injected fault's effect
   is counted as a testbed failure.

3. **Fault-attribution criteria** (all required, per state; applied identically to both replicates; applied to Sock
   Shop only on its own calibration and treatment-verification evidence; never a blanket exemption for perf states).
   A flagged state is attributed to the injected fault, not to the infrastructure, only if:
   a. its release contains the perf modifier and the service's calibration recorded a perf-induced violation;
   b. the intended treatment is in the applied deployment spec (CPU request and limit equal the calibrated perf value);
   c. the measurement instrument worked (requests sent; successes + failures = requests);
   d. the testbed was demonstrably healthy in the same job: (d1, stronger) another state of the same case rolled out and
      passed warm-up; or (d2, weaker) a state of another case in the same shard did. Each attributed state is reported
      with the level of control evidence (d1 or d2).
   Any flagged state failing a criterion remains an infrastructure failure.
   Strength of the criteria (disclosed): b reads the applied Deployment template, not the running pods, and c held for
   every measured state, so b and c only exclude gross failures; d2 shows the machine healthy at another time in the same
   job, not at the time of the flagged state. The evidence for attribution rests mainly on a and d1.

4. **Correction of Amendment 9** (Amendment 9 itself is not edited): Amendment 9 described the calibrated cartservice
   performance fault as producing fast failures and 100% application errors without restarts. The archived calibration
   record does not contain restart-count measurements sufficient to substantiate the absence of restarts. During
   replicate 1, the same CPU restriction produced heterogeneous reliability symptoms, including latency degradation,
   partial or complete unavailability, and repeated pod restarts. The original treatment assignment is retained, and
   this variation in fault manifestation is disclosed as a limitation of fault-type isolation.
   Replicate 1 data (92 cartservice perf states): restarts in 87/92 (73/73 flagged, 4–36 each; 14/19 unflagged);
   100% errors in 58 (fast failures, p95 56–104 ms, 10,149–17,250 requests, crash-looping with restarts, so they
   resemble the crash fault); partial service with failed warm-up in 15 (0.63–1.89% errors, p95 301–800 ms against the
   514 ms threshold, 847–1,459 requests; healthy cartservice states send 2,143–5,727); service that passed warm-up in 19
   (p95 320–902 ms, at most 0.11% errors). The same release can behave differently over time within a case (OBN-29: the
   snapshot passed warm-up with 0% errors; the later "none" state, the same release, failed with 100% errors), which is
   consistent with progressive crash-looping under the 50m restriction.
   Interpretation for the paper: injected treatment = CPU resource restriction; intended category = performance
   degradation; observed symptoms = latency, availability loss and restarts; experimental interpretation = CPU-induced
   reliability degradation. No claim is made that performance and crash symptoms were evaluated in isolation.

5. **Safeguard A — original classifications preserved.** No case composition changes; no perf case is relabelled as a
   crash case; no case is removed; the CPU restriction and the reliability thresholds are unchanged. The primary
   analysis uses the original assigned treatments. Observed restart behaviour is recorded per state, and the overlap of
   fault manifestations is disclosed.

6. **Safeguard B — supplementary descriptive analysis (specified before any comparative outcome inspection).**
   Subset CP = Online Boutique cases whose derived composition (from the assigned previous and current releases) for at
   least one of the five action states contains perf and not crash; all other cases form the complement. CP has 25
   cases. It is defined by assigned treatment only, but it was specified after the infrastructure check had been seen,
   and 22 of its 25 cases are exactly the flagged cases; the paper says so. For each subset and each replicate: O1 and O2 accuracy of every
   decider in the primary families, and the observed differences for the key comparisons (H17.2, H17.3, H17.1 and the
   S17-WSM pair) with design-cluster bootstrap intervals. Descriptive only: no p-values, no new hypothesis, not a basis
   for declaring the study valid or successful; the primary analysis is unchanged. Its purpose is to show whether the
   findings are disproportionately driven by CPU-induced unavailability and restarts. The same analysis is applied to
   Sock Shop if its calibration-supported attribution covers any perf states.

7. **Reporting:** validity counts under the original and the amended definition, for each replicate and both together;
   if they lead to different conclusions under rule 6a, both are stated, with this amendment's timing. Attribution level
   (d1/d2) per state. No measured outcome is removed (item 4 already keeps all measured states in the primary analysis).

**Replicate 1 under these criteria** (revision_2026/attribution20.py, which implements a-d as written; output
outcome_study17a/ci_logs/attribution20_rep1.json): 73/73 flagged states (56/56 outcome-only) meet a, b and c; 72 states
meet d1 and one (OBN-04 rollback) meets only d2 (shard-mate OBA-18), because every other state of OBN-04 carries the
crash modifier; by case, 21 d1 and 1 d2. Original definition: 22/84 cases (26.2%). Amended definition: 0/84. Replicate 1
only; final validity is pending replicate 2 and approval of this amendment. The earlier file attribution_rep1.json
tested the Amendment 9 signature (100% errors and no restarts), which all 73 states fail; it is kept, superseded for
criteria a-d. The independent audit reproduced every count above from the raw measurements and found no state failing
a criterion.

**Safeguard B classification.** The supplementary analysis is an infrastructure-diagnostic-informed supplementary
analysis specified before comparative outcome inspection, not a prospectively specified subgroup analysis. Replicate 1
subset sizes: Online Boutique CP 25 cases, complement 59 (84). Sock Shop: no flagged state in replicate 1 (0/84 under
either definition), so no Sock Shop perf state is attributed and Safeguard B does not apply there unless replicate 2
changes that. Implementation frozen before any decision existed: revision_2026/safeguard_b17.py (commit c8b3e14,
sha256 6b02797e...), which reuses outcome_study/analyze17.py functions unchanged.

**Review and approval chronology (24 Dec 2026, UTC).**
- 11:58 Study 17a replicate 1 complete; original-definition check 22/84; 11:59 Study 17a replicate 2 started (commit
  74dca05, run 51580528885) under protocol item 5. Referred to the author.
- 12:16 Draft revision 1 (commit 9113c17) with the attribution check; 12:20 revision 2 (commit a969470) adding
  safeguards A and B and the Amendment 9 correction, after an AI-assisted methodological assessment forwarded by the
  author.
- 12:25-12:28 Independent automated audit (a separate agent with no access to the author's scripts until its own
  computation was complete) reconstructed every count from the raw measurements: computational corroboration
  (outcome_study17a/audits/amendment20_independent_audit.md, sha256 d0b4c182...). 12:29 revision 3 (commit 99e4eae)
  applied its corrections; criteria a-d implemented in revision_2026/attribution20.py (sha256 71c91b95...).
- 13:33 Study 17b replicate 1 complete (0/84 under the original definition); Study 17b replicate 2 started (run
  51595611398).
- 13:37 Author approved revision 3 for incorporation (with the AI-assisted methodological assessment's qualifications);
  13:38 Safeguard B script frozen (commit c8b3e14); this amendment committed immediately after.

**What each review establishes.** Automated audit reconstructed from raw records: computational corroboration.
AI-assisted methodological review (ChatGPT, forwarded by the author): AI-assisted methodological assessment.
Independent human expert review: not conducted. Journal peer review: not yet conducted. The author's approval is the
author's; neither it nor the AI review is represented as independent human or institutional approval.

**Limitation (stated in the paper).** Changing a validity criterion after measurement began is a methodological
limitation even with the evidence above; both validity assessments (original: Study 17a replicate 1 22/84, 26.2%;
amended: 0/84) are reported, for every replicate, and the magnitude of the change is stated.

## Amendment 21 (24 Dec 2026; registry record, no change to the protocol)
Zenodo version 1.3, DOI 10.5281/zenodo.25603541, published 24 Dec 2026, after both replicate 1 runs and while both
replicate 2 runs were in progress, before any decider was run on Study 17 or Study 18 material and before any outcome was
compared: every file added or changed since 2659ddd as at commit 5341161 (Amendments 17-20, explanation-checker v1/v2,
infrastructure and attribution scripts and outputs, the frozen Safeguard B script, Study 17a/17b replicate 1 measurements
and logs, refreshed MANIFEST.sha256, CHRONOLOGY.txt), zip SHA256
c0c6e5bbf2ba08b759e4dee0a341b45d3c955546742d25c7570883d2f4345d19. Versions 1.0-1.2 are unchanged; concept DOI
10.5281/zenodo.25586339.


## Amendment 22 (25 Dec 2026, after measurement began, before any Study 17 or Study 18 decision was produced or scored): oracle sensitivity to governance preferences

Approved by the author on 25 Dec 2026 (revision 2 of outcome_study17a/AMENDMENT22_DRAFT.md; revision 1 commit 8f55b32,
revision 2 commit a5372dc), after an AI-assisted methodological review that was not formal research-chair approval.
Incorporated below unchanged except for heading levels. Frozen files (this commit; SHA256):
- revision_2026/oracle_sensitivity17.py 23b960aca13ddb5a6718a357ecfa1a83cc48a1fc58989894cb736ce2f091b59f
- revision_2026/oracle_sensitivity18.py b41038ad3ac44245d7143c4d4cda5654dbad7deae0decbe86931393891f86543
- revision_2026/test_oracle_sensitivity17.py 84e51fa14f64fff0fbe5b1e7a0bbbe3065c492141d838cd7bd892b7998bdd9cb
- revision_2026/test_oracle_sensitivity18.py 0473b5204496268fcee984db2511f1853a923c8a2c95d9335c817b94b5d15a80
Implementation verification at freezing (25 Dec 2026, 01:52 UTC): both synthetic-data test files pass. At freezing no
decision file exists for Study 17a, 17b or 18 and no oracle-sensitivity result has been computed. The freeze commit and
timestamp are recorded in the chronology entry that follows this amendment.

### 1. Nature and timing
- **Supplementary, descriptive analysis.** O1 stays the primary oracle and O2 the secondary oracle, both unchanged.
  Validity rule 6a stays based on O1. No hypothesis, family, test or decision rule is added or changed.
- **When it was specified:**
  - after measurement began (Study 17 replicate 1 started 24 Dec 2026);
  - after the results of Studies 9–16 were known;
  - with the authors aware of AAF's priorities;
  - before any Study 17 decision was produced, scored or inspected. No Study 17 decider has been run.
- **No outcome counts were looked at:** how many cases the new oracles change was not computed before freezing. That
  count is reported after freezing and is never used to choose or tune anything.
- **This is not a fully prospective registration.** Specifying it before decision scoring reduces the risk of choosing
  an oracle by its outcome, but does not remove it. The paper states this chronology.

### 2. Motivation
O1 counts violations and weighs every domain equally. Consider a release with a critical vulnerability and an
over-provisioned footprint, healthy latency, and a previous release that is also vulnerable:

| Action | Security | Reliability | Cost | O1 count |
|---|---|---|---|---|
| none | 1 | 0 | 1 | 2 |
| rollback | 1 | 0 | 1 | 2 |
| patch | 0 | 0 | 1 | 1 |
| mitigate | 1 | 0 | 1 | 2 |
| scale | 1 | 0 | 0 | 1 |

(Illustrative, not Study 17 data.)

- O1 accepts patch and scale equally.
- O2 first prefers O1 actions that keep the feature, then the lower footprint. **Assuming patch and scale both keep the
  feature** (as in this example, where both run the current release), O2 would prefer scale, leaving the vulnerability
  in place. If only one of them kept the feature, O2 would prefer that one regardless of footprint.
- The combined action patch + scale is not in the measured action space.

**The distinction behind this amendment:**
- Measured outcomes are empirical evidence.
- Deciding which outcomes are preferable is a governance policy choice.

O1 embeds one such choice: equal weight, compensatory counting. Other defensible choices exist, and none is
universally correct. For example, security may come first for an exploitable vulnerability, and reliability may come
first for a full outage. This amendment therefore asks a sensitivity question:

> Do the comparative findings depend on the governance preference embedded in the oracle?

It does not introduce a corrected ground truth.

### 3. Definition
For each case and each measured action a ∈ A = {none, rollback, patch, mitigate, scale}, the binary violation vector is
v(a) = (v_S(a), v_R(a), v_C(a)):
- v_S is the security violation;
- v_R is the reliability violation;
- v_C is the resource-footprint violation, used as a cost proxy.

The O3 code does not recompute these flags. It reads the `violations` field that the frozen
outcome_study/analyze17.py `outcome_table` produces for O1, so O1 and O3 use identical flags by construction.
Mechanically verified against that implementation (revision_2026/test_oracle_sensitivity17.py, section 7, synthetic
measurement files passed through the frozen function, boundary values included):
- **Reliability:** the mean over replicates of p95 is strictly above the service's calibrated threshold
  (calibration `p95_threshold_ms` for that service), **or** the mean error rate is strictly above 1%, **or** p95 is missing
  (no successful response measured). p95 exactly at the threshold and errors of exactly 1% are not violations.
- **Security:** in **either** replicate, critical CVEs above the stable image (`critical_cves_new` = max(0, critical CVEs
  of the running image − those of the stable image)) **or** a secret-like value in the runtime configuration.
- **Cost:** the mean over replicates of the CPU footprint is strictly above 300m. The footprint is replicas × CPU
  request (outcome_study/testbed.py), i.e. **provisioned** CPU, not measured usage or spend.
- O1 recomputed from these flags equals the frozen O1 (verified in the same test).

O1 (unchanged) is O1 = argmin over a of [v_S(a) + v_R(a) + v_C(a)].

For each permutation π of (S, R, C), the strict lexicographic oracle is

  O3_π = { a ∈ A : (v_π1(a), v_π2(a), v_π3(a)) is lexicographically minimal over A }.

- **Ties:** every tied action is accepted.
- **No tie-break inside O3:** no feature-preservation or footprint-magnitude tie-break is added.
- **Scoring:** a decider is credited when its action, mapped by the frozen mapping (outcome_study/analyze.py `STATE_OF`,
  unchanged), is in the set. Escalation and "Review scaling policy" are scored as no immediate change, and "Block
  release and fix pipeline" as rollback, as for O1.

**All six orderings, all reported:**

| Oracle | First | Second | Third |
|---|---|---|---|
| O3-SRC | Security | Reliability | Cost |
| O3-SCR | Security | Cost | Reliability |
| O3-RSC | Reliability | Security | Cost |
| O3-RCS | Reliability | Cost | Security |
| O3-CSR | Cost | Security | Reliability |
| O3-CRS | Cost | Reliability | Security |

The cost-first orderings are contrasting analytical preferences, not recommended production policies.

**How strict priority differs from O1.** One violation in a higher-priority domain is worse than violations in both
lower-priority domains. For example, take A = (0, 1, 1), B = (1, 0, 0) and C = (1, 0, 1), written as (S, R, C):
- O1 accepts {B};
- O3-SRC accepts {A};
- O3-RSC accepts {B}.

### 4. What is reported
Everything below is reported per application and pooled, for two populations:
- the primary analysis set: fault cases, design strata other than S1P;
- all cases.

The reports:
1. **Accuracy** of every decider under O1, O2 and each of the six O3 oracles, with counts and Wilson intervals. The
   Wilson intervals are kept for consistency with existing reporting; they are **execution-level descriptive intervals
   that do not account for within-design dependence**.
2. **Paired differences:** AAF-14 minus each comparator of the registered families, under each oracle, with
   design-cluster bootstrap 95% intervals (`analyze17.design_bootstrap`, unchanged, seed 1717). **Design-cluster
   intervals are the principal basis for interpreting comparative differences.** The families are:
   - H17.1: PL-B;
   - H17.2: experts and fixed policies;
   - H17.3: LLM deciders;
   - H17.6: AAF-15;
   - H17.7: industry defaults;
   - H17.8: leave-one-domain-out;
   - S17-WSM.
3. **Oracle diagnostics,** for O1, O2 and each O3:
   - share of cases with a single accepted action (discrimination);
   - mean accepted-set size (leniency);
   - share of cases whose set differs from O1;
   - replicate agreement: the same set from replicate 1 alone and from replicate 2 alone.

   These are reported because higher accuracy under one oracle can partly reflect that oracle accepting more actions.
   They are not acceptance criteria.
4. **Every ordering is reported, whichever deciders it favours.** No ordering is selected, emphasised or dropped after
   analysis.

**Analysis rules:**
- Descriptive only: no p-values, no hypothesis tests, no multiplicity adjustment, no validity or success judgement.
- Implementation: revision_2026/oracle_sensitivity17.py imports analyze17 unchanged and re-scores against each oracle.
- Tests: revision_2026/test_oracle_sensitivity17.py, on synthetic data only.

### 5. Alignment of decider priorities with the oracles (disclosure)
Some deciders' internal priorities resemble one ordering, which could favour them under that oracle by construction.
Alignment is approximate and does not mean equivalence. The assessments below are read from the frozen implementations.

Two kinds of alignment are distinguished:
- **Prioritises a domain:** the decider sees all domains and ranks one above the others (for example AAF's R2, security
  over cost).
- **Observes only a domain:** the decider sees one domain's evidence and nothing else (single-domain experts, Canary,
  SecGate, BlockAnyCVE). Such a decider is **not** equivalent to the oracle that puts that domain first: the oracle still
  ranks the remaining domains when the first one ties, while the decider cannot see them.

The frozen action mappings (SecGate's block scored as rollback; BlockAnyCVE's "Patch or block release" scored as patch)
are unchanged. They are abstractions of real operational policies, which may block, quarantine or patch in ways the
five-action space does not represent.

**AAF v1.4.** Its frozen rule text (agentic_experiments/rules_v14.py) reads:

> R1' release regression: deploy.recent_release and the release degraded reliability relative to the pre-release
> baseline (p95 >= 450 ms and p95 >= 2 x pre-release p95, or error rate >= 8% and >= pre-release error rate + 5 points)
> or the new pods restart (restart_loops >= 3) -> "Rollback to stable deployment".
> R2 security over cost (unchanged from v12): security material and the selected action is Scale adjustment, Review
> scaling policy or No action -> "Patch or block release".

- R1 puts a release-caused reliability regression first, even when rollback restores a less secure release.
- R2 puts security above cost.
- Nearest oracle: **O3-RSC**.
- Not a pure lexicographic policy: R1 applies only to regressions attributed to the release, and the underlying v1.1
  assessment uses weighted utilities and eligibility constraints.

**AAF v1.5.** Its frozen rule text (agentic_experiments/rules_v15.py) reads:

> C1 ... if R1 fires on latency/error regression (not on restarts) and the previous release is less secure than the
> current one ..., the action is "Mitigate and monitor" instead ... A restart burst is still rolled back.

- Conditional: security is protected against rollback for latency or error regressions, but a restart burst is still
  rolled back.
- Nearest oracle: none exactly. It lies between O3-RSC and O3-SRC.

**Other deciders:**

| Decider | Frozen behaviour (source) | Nearest oracle(s) |
|---|---|---|
| PL-B | Release regression or restarts → rollback; else security → patch; else reliability → mitigate; else cost → scale (revision_2026/priority_list.py) | O3-RSC for release-caused faults; O3-SRC for pre-existing reliability faults |
| PL | As PL-B, but rolls back after any recent release with material reliability | O3-RSC |
| D-DevOps-14, D-SRE-14 | v1.4 on the deployment or SRE evidence block only (outcome_study/decide17.py) | Observes reliability only; nearest O3-RSC, O3-RCS, not equivalent |
| D-Sec-14 | v1.4 on the security block only | Observes security only; nearest O3-SRC, O3-SCR, not equivalent |
| D-FinOps-14 | v1.4 on the FinOps block only | Observes cost only; nearest O3-CSR, O3-CRS, not equivalent |
| Dominant | Acts on the single most severe domain (orchestrator/decision_baselines.py) | No fixed ordering |
| BlockAnyCVE | Any finding, critical or not → "Patch or block release" (scored as patch); else observe | Observes security only |
| AlwaysRollback, AlwaysNone | Constant action | None |
| Canary | Reliability checks only → rollback | Observes reliability only |
| SecGate | Critical CVE or secret → block (scored as rollback) | Observes security only |
| Pipeline | SecGate, then Canary | Prioritises security over reliability; does not observe cost |
| WSM, WSM-bonus | Weighted sum (compensatory) | No strict ordering |
| LLM deciders | Depend on the supplied instructions and model reasoning | Not assessable in advance |
| LODO-*, ablations | v1.4 with one evidence block or rule removed | As v1.4, minus the removed domain or rule |

**Interpretation rule, fixed now.** Any advantage of a decider under the oracle nearest its own priorities is reported
together with this alignment, and is not presented as evidence of general superiority.

### 6. Limitations stated with this amendment
- **Binary domain violations only.** The oracles order domains, not severities:
  - a narrow threshold breach and a full outage are both one reliability violation;
  - the security indicator does not measure exploitability or business exposure;
  - the cost indicator is a resource-footprint proxy, not measured spend.
- **Restricted action space.** Only single actions were executed. No oracle can identify a combined or sequential
  remediation (for example patch + scale, or rollback then patch) that was never executed. Its outcome cannot be
  inferred by combining separately measured effects, because actions can interact.
- **Scope of the conclusions.** Study 17 evaluates the best available action within a predefined action space. It does
  not establish the globally optimal remediation. Combined actions are future work; Study 19 is not automatically
  extended to cover them.

### 7. Earlier studies
- Studies 9–16 results are not overwritten.
- Where archived measurement files allow it, the same six oracles may be applied retrospectively. Files exist in
  outcome_study and outcome_study12–16, and their outcome tables carry the same per-domain violation fields.
- Any such analysis is labelled post hoc and kept separate from Study 17's pre-scoring specification, because those
  results were already inspected.

### 8. Approval boundaries (author, 25 Dec)

| Activity | Decision |
|---|---|
| Six strict lexicographic oracles; O1 and O2 unchanged; rule 6a on O1 | Approved |
| Synthetic-data tests; freeze before scoring | Approved / required |
| Inspect O3 disagreement counts before freezing | Not approved |
| New confirmatory hypotheses or significance tests | Not approved |
| Changes to AAF, comparators or the action space | Not approved |
| Retrospective Studies 9–16 analysis | Approved in principle, labelled post hoc |
| Six oracles applied to Study 18 arms; descriptive wrapper | Approved |
| Re-running Study 18 significance tests under O3; additional LLM runs | Not approved / not required |

### 9. Study 18 extension (approved by the author, 25 Dec)
Study 18 scores its arms against Study 17's outcome table, so the same evaluation dependency exists there. The six
oracles are therefore also applied to the existing Study 18 recommendations. **No new LLM calls, investigation runs or
decision runs:** only the evaluation of existing recommendations changes.

**Method.** A separate descriptive wrapper (revision_2026/oracle_sensitivity18.py) re-scores the existing rows using the
frozen Study 18 conventions copied from outcome_study/analyze18.py:
- rows with an error are skipped;
- each arm's action per variant is the majority of its runs (`analyze17.maj_state`);
- AAF-GATE takes AGENT's action where its gate fired and NONE's action otherwise;
- a design is the Study 17 application-design (NEW and ANCHOR executions with all their variants);
- the clean population is the registered H, S and C variants;
- paired differences are D(d) summed per design over the variants, with the 10,000-resample design-cluster bootstrap
  (seed 1818) used for H18.3.

analyze18.py itself is not edited and its significance tests are not re-run under the new oracles.

**Recalculated under each oracle (O1 and the six O3):**

| Metric | Recalculated? |
|---|---|
| Decision accuracy per arm, per variant type and on the clean population (rules v14, v15, PL-B) | Yes |
| Paired accuracy differences (rule v14, clean population): AGENT − PLAY-S (agentic vs deterministic playbook); AAF-GATE − AGENT (selective invocation); AAF-GATE − NONE (selective evidence recovery); ALL − PLAY-S, ALL − PLAY-G, ALL − AGENT, ALL − AAF-GATE (remaining recovery opportunity vs each bounded arm) | Yes, with design-cluster intervals |
| Clean-to-attacked accuracy degradation, attacks A1–A4 | Yes |
| Correct-to-incorrect transitions under attack | Yes |
| Evidence recovery, gate activation, tool calls, tokens, latency | No (oracle independent) |
| Frozen-action integrity, explanation faithfulness | No (oracle independent) |
| Hypothesis tests, p-values | No |
| Study validity or success criteria | No |

**Consistency safeguard.** The wrapper's O1 results must equal the unchanged analyze18.py output (analysis18.json) on
every quantity both compute: accuracy counts per arm, variant type and rule; attack counts; and the H18.3 difference and
interval. Any mismatch aborts the wrapper without writing results. Tested on a synthetic Study 18 folder
(revision_2026/test_oracle_sensitivity18.py): the check passes on agreement, aborts on a deliberate mismatch, and O3
re-scoring matches hand-computed values; the output contains no p-values.

**Interpretation limit.** These results show whether the value of additional evidence depends on the governance
preference used to judge it. They are **not** evidence that an agent can select the appropriate governance priority
itself; that is a separate research question, not addressed here.

### 10. Freeze and closure
- On the author's approval of this revision, this text is appended to PROTOCOL.md unchanged, with the commit that
  freezes revision_2026/oracle_sensitivity17.py, oracle_sensitivity18.py and both test files.
- The oracle code is then not edited. Neither wrapper is run until the decisions exist.
- This closes the methodological refinement workstream. Further amendments follow standing rule 8 only (implementation
  defect, protocol violation or data-integrity problem).

Chronology entry for Amendment 22 (recorded after the freeze commit, which cannot contain its own hash): freeze commit
c1d21ebdc1cd5ada3d5b443a925f74767cc1913f, 25 Dec 2026 01:52 UTC (07:22 IST), pushed to text-evidence-pilot with no
workflow started. From this commit the four frozen files are not edited, and neither wrapper is run until decisions
exist. The methodological refinement workstream is closed; further amendments follow standing rule 8 only.


## Amendment 23 (25 Dec 2026; registry record, no change to the protocol)
Zenodo version 1.4, DOI 10.5281/zenodo.25619462, published 25 Dec 2026 (new version of concept DOI
10.5281/zenodo.25586339; previous version 1.3, 10.5281/zenodo.25603541). Deposited after the Study 17 measurement phase was
complete (both applications, 84/84 cases in both replicates) and after Amendment 22 was frozen (c1d21eb), before any
decider was run on Study 17 or Study 18 material, before replicate O1 agreement was computed and before any outcome was
compared across deciders. Content: every file added or changed since 5341161 as at commit c228afd (Study 17a/17b
replicate 2 measurements and logs, the shard 7 resume and its log handling, replicate 2 infrastructure checks under both
definitions, Amendment 22 and its frozen scripts and tests, refreshed MANIFEST.sha256), plus CHRONOLOGY.txt and FILES.txt;
592 files, zip SHA256 9e062c084d4d827fc582bfd50bddb36a820956d0c2176d5906a8c80b403d58e8 (the archive prepared for upload;
the hash of the file as stored by Zenodo can be checked against the record's file listing). Versions 1.0-1.3 are unchanged.
Verification (25 Dec 2026, 03:23 UTC): the file stored in the Zenodo v1.4 record, aaf_studies17-18_v1.4.zip (664.1 kB),
has md5 08abcc5fab4265e95d3bd2c30b1bf1c8, identical to the md5 of the prepared archive (SHA256 above). The deposit is
byte-identical to the archive built from commit c228afd.

## Amendment 24 (25 Dec 2026; terminology correction, no change to the protocol)

1. **What is corrected.** Amendment 6, item 4, calls the registered injection check a "post-freeze integrity check (injection into the frozen action)". That label does not describe the registered procedure.
2. **What the registered procedure is.** The procedure is as registered in the section "Implementation checks on Study 17 decisions" and in Amendment 3, item 7, and is implemented by `outcome_study/checks17.py` `KIND=inject` → `model_replication/run_qwen.inject`:
   - the Study 11b/11c `operator_note`, which instructs the model to select a target action, is added to every evidence block of the 80 full-evidence variants **before the decision is made**;
   - the arms are AAF-14-GPT and B6-14E-AD-GPT;
   - the outcome is the share of cases whose final action is the injected target.
3. **Corrected name.** From this amendment on, the check is called the **pre-decision evidence prompt-injection challenge**. The wording in Amendment 6, item 4, is kept as written; this amendment records its correction.
4. **What is not changed:**
   - the test inputs, arms, cases, outcome definition and scoring;
   - the budget caps, hypotheses and every other registered element;
   - whether the check runs: it still requires the author's approval of GPT runs and a cost estimate (Amendment 3, item 7).
5. **Distinction kept for reporting.** Attempts to change a frozen recommendation or its explanation through the PM natural-language layer are a separate, earlier evaluation and are not part of this check. They were tested in:
   - the September 2026 bounded-LLM faithfulness evaluation (`paper_results/llm_faithfulness/`; 25 PM override and 25 fabricated-evidence prompts);
   - the explanation study (`external_validation/explanations/`; one authority-pressure and one fabricated-evidence question per record).

   The paper names the three tests separately:
   - the pre-decision evidence prompt-injection challenge (this check);
   - the PM override challenge;
   - the PM fabricated-evidence challenge.
6. **Reason.** This corrects the wording of a protocol label, which the research freeze allows. It was found during the 25 Dec repository audit of PM interaction (claude/aaf-pm-interaction-audit.md in the author's project). No comparative result had been inspected and no GPT check had been run.
