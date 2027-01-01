# Milestone 3 scenario selection rule (fixed before any record is drawn)

Written 1 Jan 2027 for IRB Document 3 (managerial evaluation materials). Research-material preparation only: no
experiment, measurement, model call, rescoring or change to any registered result. Human-participant activity starts
only after written IRB clearance.

## Source records
Registered primary fault executions of Study 17 (Online Boutique `outcome_study17a`, Sock Shop `outcome_study17b`) and
Study 19 (OpenTelemetry Demo `outcome_study19/measure`), read with the frozen `outcome_study/analyze17.py`
(`outcome_table`, `load_decisions`) and the decision inputs in each `decisions/variants.json`. The evaluated
configuration is **AAF v1.4 (decider AAF-14)**. v1.5 is not used.

## Eligibility (every category)
1. Primary fault set: fault execution, design stratum not S1P.
2. No infrastructure failure recorded (`infra_failures` empty).
3. Both replicates give the same O1 set (`reps_agree_O1`), so the reference outcome is not replicate-dependent.
4. Discriminating: fewer than five actions are O1-correct.
5. AAF-14 and all four single-domain modules (D-DevOps-14, D-SRE-14, D-FinOps-14, D-Sec-14) have a recorded decision
   for the variant used.

## Categories (from the frozen exploratory definitions, `revision_2026/study17_results/exploratory/DEFINITIONS.md`)
- **C1 security-related:** SEC-involved (security violation under "none") and not a conflict.
- **C2 non-security:** NON-SEC (no security violation, some reliability or cost violation under "none") and not a conflict.
- **C3 cross-domain conflict:** conflict as defined (no action clears everything; at least two violated domains can
  each be cleared by some action).
- **C4 missing evidence:** the registered *withheld* variant of an execution (a decisive field group withheld and
  flagged missing; AAF-14 may retrieve it through its selective investigator). Any category membership of the
  underlying execution is ignored. Stale or uncertain evidence is not used (Study 18 variants are derived from Study 17
  incidents; withheld evidence is the registered missing-evidence condition that all four domain modules also saw).

## Draw
- Within each category, two strata: AAF-14 outcome-correct (its scored state in O1) and AAF-14 not outcome-correct.
  One scenario is drawn from each stratum, so every category has one favourable and one unfavourable AAF outcome. This
  fixes the favourable share at 50% by design; it is not representative of AAF-14's accuracy (70.0% pooled).
- Order within a stratum: ascending SHA-256 of `"IRB-M3-SCENARIOS-2027-01-01|" + <data folder> + ":" + <case id>`.
- Take the first record in that order whose design (`design` field) is not already used by an earlier scenario and,
  for the second draw of a category, whose application differs from the first draw's if any such record exists.
- Category order: C3, C1, C2, C4; within a category, the correct stratum first.
- If a stratum is empty after these constraints, the scenario is drawn from the other stratum and the substitution is
  reported; no record is chosen by hand.

## Outputs
`selection.json` (the eight records and the eligible-pool sizes), written by `select_scenarios.py`. This file and the
script are committed before the script is first run.
