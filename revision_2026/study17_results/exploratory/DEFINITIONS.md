# Study 17 boundary-condition analysis: definitions (EXPLORATORY, post-unblinding)

Written 29 Dec 2026, after the Study 17 results were unblinded and seen. This analysis is **exploratory**:
- not registered;
- no hypothesis tests;
- no p-values;
- intervals are descriptive (design-cluster bootstrap, 10,000 resamples, seed 1717, via the frozen `analyze17.design_bootstrap`).

These definitions were fixed in this file, and its SHA256 recorded, **before** `boundary17.py` was run. They were chosen from the oracle's own violation fields, not from any decider's results. However, the authors already knew the aggregate results, so the choice of cut-points cannot be called blind. Unchanged:
- hypotheses;
- primary results;
- the oracle (O1, O2, the O3 orderings);
- scoring (`STATE_OF`, majority rule);
- the experimental design.

Everything is computed with the frozen `outcome_study/analyze17.py` functions (`outcome_table`, `load_decisions`, `STATE_OF`, `design_bootstrap`), imported unchanged.

## Population

The registered primary fault set: 146 executions in 73 designs (fault cases, design strata other than S1P). Also reported for completeness:
- all fault cases including S1P (162);
- the 6 healthy executions, separately.

## Incident profile (exploratory; from the measured violations of the "none" action)

"None" leaves the released state in place, so its violation vector v(none) = (S, R, C) describes the incident as released. It is averaged over both replicates, exactly as the oracle computes it.

| Profile | Definition |
|---|---|
| P-S | security violation only |
| P-R | reliability violation only |
| P-C | cost violation only |
| P-SR | security and reliability |
| P-SC | security and cost |
| P-RC | reliability and cost |
| P-SRC | all three |
| P-0 | no violation under "none" (no action needed) |

**Grouping for the question asked:**
- **SEC-involved:** S = 1 under "none" (P-S, P-SR, P-SC, P-SRC).
- **NON-SEC:** S = 0 under "none" and at least one other violation (P-R, P-C, P-RC).
- **P-0:** reported separately.

## Cross-domain conflict (exploratory; from all five measured actions)

A case is a **conflict** if no measured action leaves zero violations (minimum violations over the five actions ≥ 1), **and** at least two different domains can each be cleared by some action. For two domains d1 ≠ d2 with v_d(none) = 1, there must be an action a1 with v_d1(a1) = 0 and an action a2 with v_d2(a2) = 0. That is, each problem is fixable on its own, but no single available action fixes all of them.

**Rollback–security conflict:** a case where rollback clears a reliability violation present under "none" but leaves a security violation (v_R(none) = 1, v_R(rollback) = 0, v_S(rollback) = 1). Rollback clears reliability but restores, or keeps, a security problem.

The registered stratum S1 (composition-based: "rolling back restores a security violation") is reported beside these measured definitions.

## Registered subgroups also reported, labelled as registered

- Strata S1, S2, S4 (H17.4).
- S1 split by the fault the release added: crash or perf (Amendment 4 item 5).
- Error directions: unnecessary rollbacks, and missed rollbacks where rollback is the only O1 action (Amendment 2 item 3).
- O2 (secondary oracle).
- Grid-weighted accuracy (Amendment 8).
- Safeguard B CP subset (Amendment 20).
- O3 orderings (Amendment 22).

## Deciders compared

**AAF and its variants:** AAF-14 (registered primary), AAF-15, Abl-noR1, Abl-base, Abl-noR2.

**Single-domain:**
- experts D-DevOps-14, D-SRE-14, D-FinOps-14, D-Sec-14;
- security policies BlockAnyCVE and SecGate;
- reliability policy Canary.

**Simple cross-domain comparators:** PL-B, PL, Dominant, Pipeline, WSM, WSM-bonus, AlwaysRollback.

**Reference:** AlwaysNone. Also, the two policy-guided LLM deciders B6-AD and B6-14E-AD.

## Measures, per decider and group

1. **O1 correctness** (count, share); O2 correctness.
2. **Unnecessary rollback:** chose rollback, and rollback is not O1-correct.
3. **Missed rollback:** rollback is the only O1 action, and the decider did not choose it.
4. **Unresolved violations:** violations left by the chosen action, split by domain (S, R, C), and the excess over the case's best achievable count (chosen action's violations minus the O1 minimum).
5. **Feature preservation:**
   - share of decisions whose chosen action keeps the feature (`delivered`);
   - among cases where some O1 action keeps the feature, the share where the decider chose an O1 action that keeps it.

## Sensitivity to the distribution of incident types (exploratory)

Overall O1 accuracy is recomputed under different mixes of the profile groups. Each decider's per-group accuracy is held fixed and the group weights are varied:
- **(a)** the observed sample mix;
- **(b)** equal weight for SEC-involved and NON-SEC;
- **(c)** the share of SEC-involved incidents swept from 0% to 100% in steps of 10 percentage points. The crossover share is reported where two deciders' lines cross.
- Also reported: the registered grid-weighted figure, and leave-one-profile-out accuracy.

These are re-weightings of observed per-group accuracies, **not** new data. They show how much the aggregate ranking depends on the mix. They do not show which mix holds in practice: the protocol calls the sample "a boundary-case benchmark … not a representative sample of production incidents" (Amendment 4 item 2).

## Reporting rules

- Every group and every decider is reported, whichever direction favours. No subset is selected or dropped after seeing it.
- Findings against the research premise, including any group where a single-domain policy matches or beats AAF, are reported in full.
- Nothing here changes or qualifies the registered results. It describes where they come from.
