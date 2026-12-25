# Amendment 22 (DRAFT for author review): oracle sensitivity to governance preferences

Status: draft, 25 Dec 2026. Not yet part of PROTOCOL.md. On approval it is appended to PROTOCOL.md unchanged, with the
freeze commit recorded, before any Study 17 decision is scored.

## 1. Nature and timing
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

## 2. Motivation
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
- O2, which prefers the lower footprint among O1 actions, would prefer scale, leaving the vulnerability in place.
- The combined action patch + scale is not in the measured action space.

**The distinction behind this amendment:**
- Measured outcomes are empirical evidence.
- Deciding which outcomes are preferable is a governance policy choice.

O1 embeds one such choice: equal weight, compensatory counting. Other defensible choices exist, and none is
universally correct. For example, security may come first for an exploitable vulnerability, and reliability may come
first for a full outage. This amendment therefore asks a sensitivity question:

> Do the comparative findings depend on the governance preference embedded in the oracle?

It does not introduce a corrected ground truth.

## 3. Definition
For each case and each measured action a ∈ A = {none, rollback, patch, mitigate, scale}, the binary violation vector is
v(a) = (v_S(a), v_R(a), v_C(a)):
- v_S is the security violation;
- v_R is the reliability violation;
- v_C is the resource-footprint violation, used as a cost proxy.

Each is computed exactly as for O1 (outcome_study/analyze17.py, `outcome_table`, unchanged):
- **Reliability:** mean p95 over replicates above the service's calibrated threshold, or mean error rate above 1%.
- **Security:** critical CVEs above the stable image, or an exposed secret, in either replicate.
- **Cost:** mean CPU footprint above 300m.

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

## 4. What is reported
Everything below is reported per application and pooled, for two populations:
- the primary analysis set: fault cases, design strata other than S1P;
- all cases.

The reports:
1. **Accuracy** of every decider under O1, O2 and each of the six O3 oracles, with counts and Wilson intervals.
2. **Paired differences:** AAF-14 minus each comparator of the registered families, under each oracle, with
   design-cluster bootstrap 95% intervals (`analyze17.design_bootstrap`, unchanged, seed 1717). The families are:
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

## 5. Alignment of decider priorities with the oracles (disclosure)
Some deciders' internal priorities resemble one ordering, which could favour them under that oracle by construction.
Alignment is approximate and does not mean equivalence. The assessments below are read from the frozen implementations.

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
| D-DevOps-14, D-SRE-14 | v1.4 on the deployment or SRE evidence block only (outcome_study/decide17.py) | Reliability-first orderings (O3-RSC, O3-RCS); sees no security or cost evidence |
| D-Sec-14 | v1.4 on the security block only | Security-first (O3-SRC, O3-SCR) |
| D-FinOps-14 | v1.4 on the FinOps block only | Cost-first (O3-CSR, O3-CRS) |
| Dominant | Acts on the single most severe domain (orchestrator/decision_baselines.py) | No fixed ordering |
| BlockAnyCVE | Any finding, critical or not → "Patch or block release" (scored as patch); else observe | Security-first |
| AlwaysRollback, AlwaysNone | Constant action | None |
| Canary | Reliability checks only → rollback | Reliability-first; ignores security and cost |
| SecGate | Critical CVE or secret → block (scored as rollback) | Security-first; ignores reliability and cost |
| Pipeline | SecGate, then Canary | O3-SRC with cost ignored |
| WSM, WSM-bonus | Weighted sum (compensatory) | No strict ordering |
| LLM deciders | Depend on the supplied instructions and model reasoning | Not assessable in advance |
| LODO-*, ablations | v1.4 with one evidence block or rule removed | As v1.4, minus the removed domain or rule |

**Interpretation rule, fixed now.** Any advantage of a decider under the oracle nearest its own priorities is reported
together with this alignment, and is not presented as evidence of general superiority.

## 6. Limitations stated with this amendment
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

## 7. Earlier studies
- Studies 9–16 results are not overwritten.
- Where archived measurement files allow it, the same six oracles may be applied retrospectively. Files exist in
  outcome_study and outcome_study12–16, and their outcome tables carry the same per-domain violation fields.
- Any such analysis is labelled post hoc and kept separate from Study 17's pre-scoring specification, because those
  results were already inspected.

## 8. Approval boundaries (author, 25 Dec)

| Activity | Decision |
|---|---|
| Six strict lexicographic oracles; O1 and O2 unchanged; rule 6a on O1 | Approved |
| Synthetic-data tests; freeze before scoring | Approved / required |
| Inspect O3 disagreement counts before freezing | Not approved |
| New confirmatory hypotheses or significance tests | Not approved |
| Changes to AAF, comparators or the action space | Not approved |
| Retrospective Studies 9–16 analysis | Approved in principle, labelled post hoc |

## 9. Open item for the author
**Study 18.** Study 18 scores its arms against Study 17's outcome table (outcome_study/analyze18.py, O1 field). Should
the six oracles also be reported for the Study 18 arms (NONE, PLAY-S, PLAY-G, AGENT, AAF-GATE, ALL)?

- **If yes:** a separate wrapper runs analyze18.py unchanged, with the O1 field replaced by each O3 set, writing to a
  separate output folder. This would be specified in this amendment before freezing.
- **If no:** the paper states that the oracle sensitivity analysis covers Study 17 only.
