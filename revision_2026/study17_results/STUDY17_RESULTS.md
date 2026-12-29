# Study 17 — results after unblinding (frozen analysis, both applications)

Date: 29 Dec 2026. Unblinding authorised by the author at 06:50 IST.
Revision 2 (29 Dec, after author review at 07:38 IST), with no change to any number:
- governance-preference wording corrected (§0, §6, §8);
- rule 6b categories separated (§1);
- Study 17 GPT record and the three vs four GPT arms (§1);
- failures-as-escalation implementation described (§5);
- author decisions recorded (§10).

Revision 3 (29 Dec, 09:15 IST): §5 explains how the 107 failed attempts relate to the completeness report's 310. No number changed. The Study 19 determination is in `aaf-study19-determination-note.md`, §6.
Data: repo head 5687b44 (text-evidence-pilot); 17a 2,951/2,952 and 17b 2,952/2,952 LLM decisions; all deterministic decisions.
Code:
- frozen `outcome_study/analyze17.py` (last changed at 2659ddd, Amendment 16, before any decision existed; unchanged);
- frozen `revision_2026/oracle_sensitivity17.py` (SHA256 matches Amendment 22);
- frozen `revision_2026/safeguard_b17.py` (SHA256 6b02797e…, matches Amendment 20).

Nothing in scoring, hypotheses, architecture or protocol was changed. Labels used: **registered** means specified in the protocol before decisions existed; **post hoc** means added after unblinding and descriptive only.

Abbreviations used throughout:
- **AAF-14 / AAF-15:** AAF with rule set v1.4 / v1.5.
- **D-Sec-14:** the security-only expert, i.e. v1.4 applied to the security evidence block only.
- **OB / SS:** Online Boutique (17a) / Sock Shop (17b).
- **Effect:** O1 accuracy difference, AAF minus comparator, in percentage points, with a 95% design-cluster bootstrap interval (seed 1717).
- **p_Holm:** the design-level exact sign test, Holm-adjusted within the family (the registered primary test, Amendment 4).

---

## 0. Bottom line

1. **AAF with rule set v1.4 (AAF-14), the paper's registered primary arm,** is O1-correct in **100/146 fault executions (68.5%)**.
   - It is significantly better than three of the four single-domain experts, all three industry defaults, AlwaysRollback, Dominant and the plain LLM decider (B5-AD).
   - It is **not** better than the security-only expert (D-Sec-14, 82.9%) or BlockAnyCVE (81.5%). Both point estimates go against AAF (−14.4 and −13.0 points; both intervals exclude 0), though neither is significant on the registered design-level test after Holm (p_Holm 0.107 and 0.108).
   - Against the policy-guided LLM deciders (B6-AD, B6-14E-AD), no difference survives Holm.
2. **The cause is one rule.**
   - v1.4's release-regression rollback rule R1 makes 42 unnecessary rollbacks.
   - These are concentrated in the strata the protocol pre-declared as v1.4's expected failures (S1, where rollback restores an insecure release; S2, where the fault predates the release). 40 of the 42 rollbacks left a security violation in place.
   - v1.4 without R1 (Abl-noR1) scores 88.4%.
3. **AAF with rule set v1.5 (AAF-15),** frozen before Study 17 to close those gaps, scores **127/146 (87.0%)**: +18.5 points over AAF-14, with 19 designs better and 0 worse (p = 3.8×10⁻⁶). It is the best registered AAF arm.
   - Post hoc, AAF-15 shows no detectable difference from D-Sec-14 (+4.1 [−5.5, +14.4]).
   - It is 18–25 points above PL-B and the policy-guided LLM deciders.
4. **The priority list reproduces AAF-14 prospectively:** the same action in 145/146 executions.
5. **On full evidence, investigation adds nothing:** AAF-14 = rules alone = rules + fetch = always-on investigation, identically on all 146 executions.
6. **The comparison with the security deciders depends on the governance preference** built into the oracle (Amendment 22).
   - The security deciders' advantage is large under O1, the security-first orderings and C-S-R.
   - Under the reliability-first orderings it shrinks to near zero. Under R-C-S, AAF-14's point estimates are small and positive (+0.7 vs D-Sec-14, +2.1 vs BlockAnyCVE), with intervals that include zero; under C-R-S they are 0.0 and +1.4.
   - No ordering shows a detectable advantage for AAF-14 over these two deciders.
   - AAF-14's advantages over the other comparators hold under all seven oracles.
7. **Validity:**
   - Replicate agreement is 94% (≥ 80% required).
   - Infrastructure failures (17a) are 25/84 = 29.8% under the original definition, which would make 17a inconclusive, but 0/84 under the approved Amendment 20 definition. 17b has 0/84 under both.
   - Both assessments must be reported (§1).
8. **Study 18 remains scientifically justified** (§10).
   - Study 17's withheld-evidence results already show deterministic fetching (B2-14, 111/160) beating AAF's selective LLM investigation (98/160). That is the question Study 18 tests properly.
   - Study 18's v1.4 results must be read against v1.4's 68.5% full-evidence accuracy; its registered ALL arm and the v1.5 scoring cover this.

---

## 1. Completeness and validity (registered rules)

| Check | 17a Online Boutique | 17b Sock Shop | Rule | Result |
|---|---|---|---|---|
| Cases with 2 replicates | 84/84 | 84/84 | — | complete |
| Replicate O1 agreement | 77/84 (91.7%) | 81/84 (96.4%) | 6a: ≥ 80% | pass |
| Agreement per service | cartservice 38/42, frontend 39/42 | catalogue 41/42, front-end 40/42 | Am. 13 | reported |
| Infrastructure failures, original definition (Am. 2 item 4) | **25/84 (29.8%)** | 0/84 | 6a: ≤ 10% | **17a fails** |
| Infrastructure failures, Amendment 20 definition | 0/84 (rep 1: 22 → 0; rep 2: 19 → 0) | 0/84 | 6a: ≤ 10% | pass |
| Fault executions whose "none" leaves a violation | 140/146 | | Am. 1 item 12 | reported |

**What this means.**
- Amendment 20 was approved before any decider was computed, and keeps the original assessment visible.
- **Under the amended definition** both applications are valid.
- **Under the original definition** 17a is inconclusive. By rule 6b this would require Study 19 before any manuscript is written.
- The paper must state both. Section 9 describes how much the 17a subset affected by this distinction (Safeguard B) changes the findings.

**Generalisation rule 6b** (direction of H17.1–H17.3, H17.6 and H17.7 compared between applications). The results fall into three groups, reported separately:

| Category | Comparisons | Detail (designs + / −) |
|---|---|---|
| **Genuine direction reversal** (opposite non-zero signs) | **none** | — |
| **Zero in one application, non-zero in the other** | H17.1 AAF-14 vs PL-B | OB 0/0 (zero); SS 0/1 (PL-B ahead) |
| | H17.3 AAF-14 vs B6-AD | OB 5/5 (zero); SS 7/4 (AAF ahead) |
| **Same non-zero direction in both** | all other comparisons with data (H17.2 ×7, H17.3 B5-AD and B6-14E-AD, H17.6, H17.7 ×3) | see §3 |
| **No data** | H17.3 GPT comparators ×3 | not run |

- **The registered wording is ambiguous.** It says "if the direction of any primary comparison … differs between Online Boutique and Sock Shop" and does not say how a zero difference counts.
  - If a zero counts as no direction, there is no reversal and this clause of 6b is not triggered.
  - If any change between zero and non-zero counts as "differs", the clause is triggered by two comparisons.
- The ambiguity is preserved as written. Which reading applies is the author's decision, recorded before Study 19 is decided (see the separate Study 19 determination note).
- The three GPT comparators have no data in either application, so their direction cannot be compared.

**Kill switch 6c — incomplete.**
- **Pipeline half:** AAF-14 (100/146) is above Pipeline (62/146), so this half is not triggered.
- **B6-14E-AD-GPT half:** cannot be evaluated. The 6c assessment is **not complete**.
- **What the record shows about the Study 17 GPT arms** (retrieved 29 Dec; no reason inferred):
  - Amendment 3 item 7 makes any GPT run conditional on the author confirming a cost estimate. Arms the author declines are "reported as not run".
  - Project documents of 25 Dec list the Study 17 GPT deciders as **"Registered; pending authorisation"** (`aaf-literature-consolidation.md`, §4) and **"not yet authorised"** (`aaf-claims-audit-proposal.md`, R3-5).
  - The Study 17 GPT workflow (`outcome-decisions17-gpt.yml`, committed 23 Dec in 7934a37) is triggered by `outcome_study/GPT17_RUN`. That file has never existed in the repository history, and GitHub has no run of that workflow on the branch.
  - No GPT checkpoint, cost approval or decision to decline the Study 17 GPT arms appears in the execution chronology, the protocol amendments or the project documents.
  - **Status, in the record's own terms:** registered, never authorised and never run. No decline is recorded, so these arms are not "declined arms". They are unexecuted registered arms, and their status is for the author to settle.
- **Three versus four GPT arms:**
  - H17.3 registers **three** GPT comparators: B5-AD-GPT, B6-AD-GPT and B6-14E-AD-GPT.
  - The **fourth**, B5-ADR-GPT, is the GPT half of the reasoning control added by Amendment 3 item 3. It has two unadjusted comparisons (B5-ADR-GPT vs B5-AD-GPT; AAF-14 vs B5-ADR-GPT) and is **not** part of the H17.3 family or its Holm correction.
  - Also unrun, and separate from both: the registered GPT implementation checks (the injection challenge with AAF-14-GPT and B6-14E-AD-GPT, and the explanation check).
- **6d:** 6c does not cover D-Sec-14 or BlockAnyCVE, but under 6d their advantage over AAF-14 must be reported prominently.

**Other notes:**
- **Persistent failure:** one 17a B6-AD decision failed in every attempt and is missing (see the completeness report). No decider–variant pair is without a completed run.
- **LLM call counts** are not recorded (call_audit is empty), so cost is reported in tokens only.

---

## 2. Accuracy, primary fault set (146 executions, 73 designs; O1 primary, O2 secondary)

| Decider | O1 pooled | 95% Wilson | OB (n 74) | SS (n 72) | Grid-weighted | O2 pooled |
|---|---|---|---|---|---|---|
| Abl-noR1 (v1.4 without R1) | 129 (88.4%) | 82.1–92.6 | 69 | 60 | 0.867 | 110 |
| **AAF-15** (= B1-15 = B2-15) | **127 (87.0%)** | 80.6–91.5 | 69 | 58 | 0.874 | 95 |
| D-Sec-14 | 121 (82.9%) | 75.9–88.1 | 59 | 62 | 0.786 | 109 |
| BlockAnyCVE | 119 (81.5%) | 74.4–87.0 | 58 | 61 | 0.776 | 107 |
| LODO-DevOps | 119 (81.5%) | 74.4–87.0 | 67 | 52 | 0.817 | 100 |
| Abl-base (v1.1) | 115 (78.8%) | 71.4–84.6 | 61 | 54 | 0.780 | 98 |
| PL-B | 101 (69.2%) | 61.3–76.1 | 49 | 52 | 0.741 | 61 |
| **AAF-14** (= B1-14 = B2-14 = B3-14) | **100 (68.5%)** | 60.6–75.5 | 49 | 51 | 0.731 | 60 |
| LODO-SRE | 97 (66.4%) | 58.4–73.6 | 45 | 52 | 0.713 | 62 |
| LODO-FinOps | 97 (66.4%) | 58.4–73.6 | 48 | 49 | 0.688 | 53 |
| B6-AD (Qwen, v1.0 policy) | 95 (65.1%) | 57.0–72.3 | 49 | 46 | 0.670 | 70 |
| Abl-noR2 | 92 (63.0%) | 54.9–70.4 | 46 | 46 | 0.671 | 53 |
| B6-14E-AD (Qwen, v1.4 policy) | 90 (61.6%) | 53.6–69.1 | 48 | 42 | 0.658 | 59 |
| PL | 87 (59.6%) | 51.5–67.2 | 41 | 46 | 0.638 | 46 |
| WSM-bonus | 86 (58.9%) | 50.8–66.6 | 51 | 35 | 0.594 | 73 |
| B5-AD (Qwen, no policy) | 78 (53.4%) | 45.3–61.3 | 34 | 44 | 0.558 | 38 |
| WSM | 73 (50.0%) | 42.0–58.0 | 43 | 30 | 0.475 | 42 |
| SecGate | 68 (46.6%) | 38.7–54.7 | 32 | 36 | 0.419 | 30 |
| LODO-Sec | 65 (44.5%) | 36.7–52.6 | 37 | 28 | 0.457 | 25 |
| Dominant | 64 (43.8%) | 36.0–51.9 | 41 | 23 | 0.447 | 36 |
| B5-ADR (Qwen, reasoning on) | 63 (43.2%) | 35.4–51.3 | 33 | 30 | 0.421 | 18 |
| Pipeline | 62 (42.5%) | 34.7–50.6 | 32 | 30 | 0.417 | 14 |
| AlwaysRollback | 55 (37.7%) | 30.2–45.8 | 28 | 27 | 0.359 | 11 |
| D-DevOps-14 | 54 (37.0%) | 29.6–45.1 | 26 | 28 | 0.350 | 11 |
| D-SRE-14 | 54 (37.0%) | 29.6–45.1 | 35 | 19 | 0.332 | 17 |
| Canary | 50 (34.2%) | 27.0–42.3 | 27 | 23 | 0.318 | 12 |
| D-FinOps-14 | 34 (23.3%) | 17.2–30.8 | 16 | 18 | 0.248 | 34 |
| AlwaysNone (lower bound) | 29 (19.9%) | 14.2–27.1 | 14 | 15 | 0.171 | 23 |

Notes on the table:
- **Wilson intervals** are execution-level and descriptive; they do not account for designs.
- **Escalations on fault cases:** B5-ADR 11, B6-AD 1, all others 0.
- **Not run:** the GPT arms. Three are H17.3 comparators (B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT). B5-ADR-GPT is the Amendment 3 reasoning control, outside H17.3. See §1 for their status.
- **Single-run accuracy (Amendment 8),** mean of the three runs: B6-AD 0.625 (OB) / 0.630 (SS); B6-14E-AD 0.649 / 0.611; B5-AD 0.495 / 0.514; B5-ADR 0.473 / 0.426. AAF's three runs are identical on the full-evidence set: AAF-14 0.662 / 0.708; AAF-15 0.932 / 0.806.
- **Tokens per single run** (all 164 variants, full and withheld):
  - AAF arms ≈ 0.30M per application;
  - B5-AD ≈ 0.96M;
  - B5-ADR ≈ 1.79M;
  - B6-AD ≈ 1.94M;
  - B6-14E-AD ≈ 2.08M.

  On full evidence AAF's decision is made by rules (no LLM tokens); its tokens come from investigation on withheld variants.

---

## 3. Registered comparisons (design-level, the primary tests)

"+ / − / =" counts designs where AAF is better / worse / tied. OB and SS columns use the same format.

| Family | AAF vs | + / − / = | p | p_Holm | Effect, pts [95% CI] | OB | SS |
|---|---|---|---|---|---|---|---|
| H17.1 | PL-B | 0 / 1 / 72 | 1.0 | (unadj.) | −0.7 [−2.1, 0.0] | 0/0 | 0/1 |
| H17.2 | D-DevOps-14 | 34 / 1 / 38 | 2.1e-9 | 1.5e-8 | +31.5 [21.9, 41.1] | 19/0 | 15/1 |
| H17.2 | D-SRE-14 | 40 / 17 / 16 | 0.0032 | 0.013 | +31.5 [16.4, 46.6] | 17/11 | 23/6 |
| H17.2 | D-FinOps-14 | 50 / 8 / 15 | 1.6e-8 | 9.4e-8 | +45.2 [31.5, 58.2] | 26/3 | 24/5 |
| H17.2 | **D-Sec-14** | **13 / 26 / 34** | 0.053 | **0.107** | **−14.4 [−26.0, −2.7]** | 9/15 | 4/11 |
| H17.2 | AlwaysRollback | 33 / 2 / 38 | 3.7e-8 | 1.8e-7 | +30.8 [21.2, 40.4] | 17/0 | 16/2 |
| H17.2 | Dominant | 36 / 15 / 22 | 0.0046 | 0.014 | +24.7 [11.0, 39.0] | 13/9 | 23/6 |
| H17.2 | **BlockAnyCVE** | **14 / 25 / 34** | 0.108 | **0.108** | **−13.0 [−25.3, −0.7]** | 9/14 | 5/11 |
| H17.3 | B6-14E-AD | 12 / 4 / 57 | 0.077 | 0.384 | +6.8 [0.7, 13.0] | 4/3 | 8/1 |
| H17.3 | B5-AD | 21 / 3 / 49 | 2.8e-4 | 0.0017 | +15.1 [6.8, 23.3] | 13/0 | 8/3 |
| H17.3 | B6-AD | 12 / 9 / 52 | 0.664 | 1.0 | +3.4 [−4.8, 11.6] | 5/5 | 7/4 |
| H17.3 | B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT | not run | 1 | 1 | — | — | — |
| H17.6 | AAF-15 vs AAF-14 | 19 / 0 / 54 | 3.8e-6 | (unadj.) | +18.5 [11.0, 26.7] (AAF-15 better) | 15/0 | 4/0 |
| H17.7 | Canary | 34 / 1 / 38 | 2.1e-9 | 6.3e-9 | +34.2 [24.7, 43.8] | 18/1 | 16/0 |
| H17.7 | SecGate | 33 / 11 / 29 | 0.0013 | 0.0013 | +21.9 [8.9, 34.9] | 18/4 | 15/7 |
| H17.7 | Pipeline | 29 / 3 / 41 | 2.6e-6 | 5.1e-6 | +26.0 [16.4, 35.6] | 15/1 | 14/2 |
| H17.8 | LODO-DevOps | 10 / 25 / 38 | 0.017 | **0.0500** (0.05002) | **−13.0 [−23.3, −2.7]** | 4/18 | 6/7 |
| H17.8 | LODO-SRE | 7 / 4 / 62 | 0.549 | 0.549 | +2.1 [−2.1, 6.2] | 6/2 | 1/2 |
| H17.8 | LODO-FinOps | 3 / 0 / 70 | 0.25 | 0.50 | +2.1 [0.0, 4.8] | 1/0 | 2/0 |
| H17.8 | LODO-Sec | 25 / 0 / 48 | 6.0e-8 | 2.4e-7 | +24.0 [15.8, 32.2] | 10/0 | 15/0 |
| S17-WSM | WSM | 33 / 17 / 23 | 0.033 | 0.066 | +18.5 [4.1, 32.2] | | |
| S17-WSM | WSM-bonus | 28 / 22 / 23 | 0.480 | 0.480 | +9.6 [−4.8, 24.0] | | |

Execution-level McNemar tests (secondary) agree in direction everywhere. On that test, D-Sec-14 and BlockAnyCVE beat AAF-14 (p_Holm 0.013 and 0.014).

---

## 4. Findings per registered hypothesis

**H17.1 Priority list — supported.**
- PL-B chooses AAF-14's action in **145/146** fault executions (OB 74/74, SS 71/72).
- No accuracy difference: 0 vs 1 design.
- The four-step priority list, found post hoc in Studies 14–16, reproduces v1.4 prospectively on unseen compositions and a new service.

**H17.2 AAF vs single-domain experts and fixed policies — partly supported; two comparisons go against AAF.**
- AAF-14 is significantly better than D-DevOps-14, D-SRE-14, D-FinOps-14, AlwaysRollback and Dominant (+25 to +45 points; all p_Holm ≤ 0.014; same direction in both applications).
- It is **worse** than D-Sec-14 and BlockAnyCVE by 13–14 points.
  - The intervals exclude 0, and the direction is the same in both applications and both sampling draws.
  - The registered design-level test after Holm is not significant (p_Holm 0.107 and 0.108).
- Conclusion: AAF-14 is not shown to beat a security-only view, and the point estimates favour that view.

**H17.3 AAF vs LLM deciders — partly supported; half the family not run.**
- AAF-14 is significantly better than B5-AD, the LLM with no policy (+15.1, p_Holm 0.0017).
- The advantage over B6-14E-AD (+6.8 [0.7, 13.0]) does not survive Holm (0.384).
- No difference was detected against B6-AD (+3.4 [−4.8, 11.6]).
- The three GPT arms were not run.

**H17.4 Per-stratum accuracy (pre-declared expected failure) — the expected failure occurred.**

| Decider | S1 (n 48) | S2 (n 48) | S4 (n 50) |
|---|---|---|---|
| AAF-14 / B1-14 | 31 (64.6%) | 28 (58.3%) | 41 (82.0%) |
| PL-B | 31 (64.6%) | 28 (58.3%) | 42 (84.0%) |
| AAF-15 | 36 (75.0%) | **47 (97.9%)** | 44 (88.0%) |
| D-Sec-14 | 38 (79.2%) | 48 (100%) | 35 (70.0%) |
| B6-AD | 30 (62.5%) | 31 (64.6%) | 34 (68.0%) |
| B6-14E-AD | 26 (54.2%) | 27 (56.3%) | 37 (74.0%) |
| Pipeline | 25 (52.1%) | 18 (37.5%) | 19 (38.0%) |

- v1.4 and PL-B are correct in fewer S1 and S2 cases than S4 cases, as pre-declared.
- S1 split by the fault the release added:
  - crash: AAF-14 17/26, AAF-15 17/26 (C1 does not apply);
  - perf: AAF-14 27/38, AAF-15 33/38.

**H17.5 No-baseline variants (descriptive).**
- **Healthy releases:** none of the four deciders rolled back a healthy release.
- **Rollbacks where rollback is not O1-correct** (S1 / S2 / S4 / S1P):

  | Decider | S1 | S2 | S4 | S1P | Total |
  |---|---|---|---|---|---|
  | B1-14 | 20 | 24 | 12 | 6 | 62 |
  | B1-15 | 11 | 4 | 10 | 1 | 26 |
  | PL-B | 14 | 20 | 3 | 3 | 40 |
  | PL | 20 | 24 | 12 | 6 | 62 |

- **O1 accuracy on all 168 cases without the baseline:** v1.4 103, v1.5 124, PL-B 124, PL 103.
- **Full vs no-baseline, McNemar:** v1.4 worse without the baseline (16 vs 0, p = 3×10⁻⁵); v1.5 worse (23 vs 0, p = 2×10⁻⁷); PL-B no difference (1 vs 5, p = 0.22).
- As Amendment 4 item 8 states, v1.5 does not solve the missing-baseline problem.

**H17.6 v1.5 vs v1.4 — supported.**
- AAF-15 vs AAF-14: 19 designs better, 0 worse (p = 3.8×10⁻⁶); +18.5 [11.0, 26.7].
- Rules alone show the same (B1-15 vs B1-14: 27 vs 0 executions).
- On S1 + S2: 24 vs 0 executions (p = 1.2×10⁻⁷).
- On the supplementary S1P sample: 2 vs 1 designs (p = 1.0; 14/16 vs 13/16), not detected.
- **C1 check (Am. 4 item 5):** 18 executions where v1.5 chose mitigate and v1.4 chose rollback; their measured violations are in the JSON.

**H17.7 AAF vs industry defaults — supported.**
- AAF-14 is better than Canary (+34.2), SecGate (+21.9) and Pipeline (+26.0); all p_Holm ≤ 0.0013, same direction in both applications.

**H17.8 Leave-one-domain-out — mixed.**
- **Removing security evidence** costs 24 points (p_Holm 2.4×10⁻⁷).
- **Removing SRE or FinOps evidence:** no difference detected.
- **Removing DevOps evidence improves accuracy** by 13 points [2.7, 23.3]; p_Holm = 0.05002, just above 0.05, so not significant.
  - The mechanism is consistent with the ablation: the DevOps block (recent release, restarts) is what triggers R1.
  - This is strong in OB (4 vs 18 designs) and absent in SS (6 vs 7).
- Conclusion: cross-domain evidence is shown to add value for security only. Under v1.4, DevOps evidence does harm.

**S17-WSM (supplementary, Holm over 2) — no significant difference detected.**
- AAF-14 vs WSM: +18.5 [4.1, 32.2], p_Holm 0.066.
- AAF-14 vs WSM-bonus: +9.6 [−4.8, 24.0], p_Holm 0.48.
- Action agreement with AAF-14 is low (WSM 41/146, WSM-bonus 30/146), so weighted aggregation does not account for most of AAF's behaviour.
- **Ladder (descriptive):**
  - WSM → WSM-bonus: +8.9 [−1.4, 19.9];
  - → Abl-base (adds the interaction policy; the escalate branch never fired): +19.9 [11.6, 28.8];
  - → B1-14 (adds R1 and R2): −10.3 [−21.9, 1.4];
  - → AAF-14 (adds investigation): 0.0.

**Secondary, all registered:**
- **Ablation (vs AAF-14, execution-level McNemar):**
  - Abl-noR1: AAF worse, 9 vs 38 (p < 10⁻⁵); −19.9 [−30.1, −9.6].
  - Abl-noR2: AAF better, 8 vs 0 (p = 0.008); +5.5 [1.4, 10.3]. R2 helps.
  - Abl-base: AAF worse, 18 vs 33 (p = 0.049); −10.3 [−21.9, 1.4].
- **Reasoning control:** B5-ADR is worse than B5-AD (8 vs 23 executions, p = 0.011; 11 escalations). AAF-14 is better than B5-ADR (42 vs 5, p = 2×10⁻⁸).
- **Withheld variants (n 160; Studies 9–16 design):**

  | Decider | O1 correct |
  |---|---|
  | AAF-14 | 98 |
  | B1-14 (rules alone) | 84 |
  | B2-14 (rules + deterministic fetch) | **111** |
  | B3-14 (always-on investigation) | **109** |
  | AAF-15 | 114 |
  | B1-15 | 84 |
  | B2-15 | **139** |
  | BlockAnyCVE | 132 |

  - AAF-14 vs B1-14: 26 vs 12 (p = 0.034).
  - AAF-14 vs B2-14: 0 vs 13 (p = 0.0002), B2-14 better.
  - AAF-14 vs B3-14: 2 vs 13 (p = 0.007), B3-14 better.
  - AAF-15 vs B2-15: 0 vs 25 (p = 6×10⁻⁸), B2-15 better.
  - Selective LLM investigation recovers less evidence value than deterministic fetching or always-on investigation.
- **Error directions:**
  - AAF-14: 42 unnecessary rollbacks, 3 missed rollbacks.
  - AAF-15: 12 unnecessary, 3 missed.
  - D-Sec-14: 0 unnecessary, 11 missed, 17 wrong "none".
  - Pipeline: 83 unnecessary.
  - B6-14E-AD: 43 unnecessary, 6 missed.
- **Excluding escalations:** O1 unchanged except B5-ADR (62/136).
- **Discriminating fault cases:** 139/146 (not all five actions correct). Accuracies are in the JSON.

---

## 5. Primary vs sensitivity analyses (majority rule, Amendment 1 item 11)

All rows are pooled O1 out of 146.

| Decider | Primary (majority of completed runs) | Failures as escalation | Studies 9–16 rule |
|---|---|---|---|
| AAF-14 | 100 | 100 | 100 |
| AAF-15 | 127 | 127 | 127 |
| B5-AD | 78 | 78 | 74 |
| B5-ADR | 63 (esc 11) | 62 (esc 20) | 62 |
| B6-AD | 95 (esc 1) | 95 (esc 9) | 95 |
| B6-14E-AD | 90 | 88 (esc 5) | 91 |
| H17.3 B6-14E-AD: designs / p_Holm / effect | 12/4, 0.384, +6.8 | 13/3, 0.106, +8.2 [2.7, 14.4] | 11/4, 0.592, +6.2 |
| H17.3 B5-AD | 21/3, 0.0017 | 21/3, 0.0017 | 24/3, 0.0003 |
| H17.3 B6-AD | 12/9, 1.0 | 13/10, 1.0 | 12/9, 1.0 |
| H17.6 | 19/0, 3.8e-6 | 19/0, 3.8e-6 | 19/0, 3.8e-6 |

- **No conclusion changes** under either sensitivity rule. The independent scorer gets B6-AD 94 (not 95) under failures-as-escalation because of a tie-break reading (§9); this changes no conclusion.
- **Coverage difference:** one 17a B6-AD run, as stated in the completeness report.
- **What the frozen failures-as-escalation sensitivity actually does:**
  - It does **not** score only the one unresolved run (17a, B6-AD, replicate run 1).
  - It counts **every failed attempt** in the decision files as an extra "Escalate" vote, including the many attempts whose decision was later recovered on retry. These votes are added alongside each key's completed runs before the majority vote.
  - **How 107 relates to the completeness report's 310.** The completeness report counts all 310 failed attempts (17a 170 + 17b 140) across every LLM variant. The sensitivity analysis is scored on a smaller population, so only some of those attempts can affect it:

    | Subset of the 310 failed attempts | Count |
    |---|---|
    | Withheld-evidence variants (scored only in the secondary withheld analysis) | 188 (17a 96, 17b 92) |
    | Full-evidence variants | 122 (17a 74, 17b 48) |
    | – of which in the primary fault set (146 executions; excludes S1P and healthy cases) | **107** (B6-AD 53, B6-14E-AD 36, B5-ADR 18) |
    | – of which in S1P and healthy cases (outside the primary set) | 15 |

    So 107 is the number of failed attempts **inside the population the primary and sensitivity analyses are scored on**. The other 203 are kept and reported, but cannot affect those analyses.
  - As a result it changes more keys than the single persistent failure. Fault-case escalations rise from 11 / 1 / 0 to 20 / 9 / 5 (B5-ADR / B6-AD / B6-14E-AD), and B6-14E-AD falls from 90 to 88.
  - This is the registered frozen code. It was not changed. The paper should describe the sensitivity as implemented ("each failed attempt, recovered or not, counted as an escalation vote"), not as "the unresolved run scored as escalation".
  - A version that scores only the unresolved run was **not** computed. It would be a post hoc analysis and is not authorised.

**Other registered sensitivity analyses:**
- **Excluding substituted cases (29 executions; Am. 4 item 4):** same directions.
  - H17.2: D-Sec-14 p_Holm 0.067; BlockAnyCVE 0.073; all others ≤ 0.048.
  - H17.3: B5-AD 0.005; the others not significant.
- **Excluding infrastructure-flagged cases** (original definition; 125 executions, execution-level as registered):
  - AAF-14 90/125 (72.0%) vs D-Sec-14 106/125 and BlockAnyCVE 105/125.
  - Both comparisons favour the security deciders, p_Holm 0.045.
- **First draw vs enlargement draw:** same direction. AAF-14 52/74 and 48/72; D-Sec-14 59/74 and 62/72; AAF-15 67/74 and 60/72.
- **Grid-weighted (Am. 8):** the ordering is unchanged. AAF-14 0.731; AAF-15 0.874; D-Sec-14 0.786; BlockAnyCVE 0.776; B6-AD 0.670.

---

## 6. Governance-preference sensitivity (Amendment 22; descriptive, no tests)

**O1 correct out of 146 under each oracle** (S = security, R = reliability, C = cost; the order of letters gives the priority order):

| Decider | O1 | S-R-C | S-C-R | R-S-C | R-C-S | C-S-R | C-R-S |
|---|---|---|---|---|---|---|---|
| AAF-14 | 100 | 78 | 78 | 88 | 83 | 78 | 83 |
| AAF-15 | 127 | 106 | 107 | 113 | 104 | 103 | 105 |
| PL-B | 101 | 79 | 79 | 89 | 84 | 79 | 84 |
| D-Sec-14 | 121 | 125 | 126 | 93 | 82 | 110 | 83 |
| BlockAnyCVE | 119 | 123 | 124 | 91 | 80 | 108 | 81 |
| B6-AD | 95 | 87 | 88 | 77 | 70 | 78 | 71 |
| B6-14E-AD | 90 | 74 | 74 | 75 | 73 | 71 | 73 |
| B5-AD | 78 | 53 | 53 | 64 | 68 | 62 | 68 |
| Pipeline | 62 | 37 | 37 | 53 | 58 | 47 | 58 |
| WSM-bonus | 86 | 80 | 81 | 58 | 61 | 83 | 62 |

**AAF-14 minus comparator, points [95% CI]:**

| Comparator | O1 | S-R-C | R-S-C | R-C-S | C-S-R |
|---|---|---|---|---|---|
| D-Sec-14 | −14.4 [−26, −3] | −32.2 [−45, −19] | −3.4 [−16, 10] | +0.7 [−13, 15] | −21.9 [−36, −7] |
| BlockAnyCVE | −13.0 [−25, −1] | −30.8 [−44, −18] | −2.1 [−15, 11] | +2.1 [−12, 16] | −20.5 [−34, −6] |
| B6-AD | +3.4 [−5, 12] | −6.2 [−16, 3] | +7.5 [−1, 16] | +8.9 [0, 18] | 0.0 [−10, 10] |
| B6-14E-AD | +6.8 [1, 13] | +2.7 [−4, 10] | +8.9 [3, 15] | +6.8 [1, 13] | +4.8 [−1, 11] |
| AAF-15 (H17.6) | −18.5 [−27, −11] | −19.2 | −17.1 | −14.4 | −17.1 |

The other two orderings (S-C-R and C-R-S) are in the JSON.

**Reading the tables:**
- **AAF-14 beats** the non-security experts, fixed policies, industry defaults, LODO-Sec and B5-AD under **all seven** oracles.
- **The security deciders' advantage over AAF-14** is large under O1, the security-first orderings and C-S-R.
  - Under the reliability-first orderings it shrinks to near zero.
  - Under R-C-S, AAF-14's point estimates are small and positive: +0.7 [−13, 15] vs D-Sec-14 and +2.1 [−12, 16] vs BlockAnyCVE. Under C-R-S they are 0.0 [−14, 14] and +1.4 [−12, 15].
  - All these intervals include zero, so no ordering shows a detectable advantage for AAF-14 over the security deciders.
- Alignment caveat (Am. 22 §5): D-Sec-14 and BlockAnyCVE observe security only. AAF-14's nearest oracle is R-S-C, and even there it does not beat them (−3.4 and −2.1, intervals include 0).
- **AAF-15 beats AAF-14 under every oracle.**
- **Oracle diagnostics (primary set):**
  - O1 accepts 1.97 actions per case on average and is unique in 47.3% of cases.
  - The O3 orderings are stricter: 1.55–1.68 actions per case, unique in 66–70%.
  - Replicate agreement is 138–143 of 146 for every oracle.

---

## 7. Cross-application consistency

- **Every registered primary comparison has the same sign** in OB and SS, except the two zero-difference cases noted in §1.
- **Magnitudes differ:**
  - AAF-15's gain over AAF-14 is larger in OB (+27.0 vs +9.8 points);
  - AAF's advantage over D-SRE-14 and Dominant is larger in SS;
  - LODO-DevOps' advantage over AAF-14 is OB-only (−24.3 vs −1.4).
- **Safeguard B (Amendment 20; OB only; descriptive):**
  - In the 21 CPU-restriction (CP) primary executions, AAF-14 is 10/21 (48%), against 39/53 (74%) in the complement.
  - AAF-15: 18/21 and 51/53.
  - D-Sec-14: 15/21 and 44/53.
  - AAF-14's OB weakness is therefore concentrated in the cartservice CPU-restriction cases (crash-like unavailability with restarts, where R1 rolls back). The direction against D-Sec-14 is the same in both subsets.

---

## 8. Interpretation (objective)

**Where AAF adds value.**
- **Cross-domain integration beats single-view and industry-standard policies.** AAF-14 beats:
  - the DevOps, SRE and FinOps experts by 31–45 points;
  - AlwaysRollback, Dominant, Canary, SecGate and Pipeline by 22–34 points.

  These hold across both applications, both draws and all seven governance orderings.
- **Rules beat an unguided LLM.** AAF-14 beats B5-AD by 15 points; AAF-15 is 22–25 points above the policy-guided LLM deciders (post hoc).
  - AAF decides identically across runs.
  - AAF uses one third (vs B5-AD) to one seventh (vs B6-14E-AD) of the tokens.
- **Where reliability faults are new and there is no security trade-off (S4),** AAF-14 beats the security-only expert: 11 vs 5 discordant executions; 41/50 vs 35/50.
- **Security evidence is essential:** removing it costs 24 points.

**Where simpler alternatives are sufficient.**
- **A four-step priority list** reproduces v1.4 (145/146). AAF-14's decision logic adds nothing over it on these cases.
- **On full evidence, investigation adds nothing:** AAF-14 = rules alone, on all 146.
- **Removing R1 from v1.4** (Abl-noR1, 88.4%) does as well as v1.5 (87.0%); post hoc, no difference detected (−1.4 [−8.2, 6.2]).
- **A security-only view** (D-Sec-14 82.9%, BlockAnyCVE 81.5%) beats AAF-14. Post hoc, no difference was detected against AAF-15 (+4.1 [−5.5, 14.4]).
- **On withheld evidence,** a deterministic fetch rule (B2-14: 111; B2-15: 139) beats AAF's selective LLM investigation (98; 114).

**Where AAF performs poorly.**
- **S1 and S2,** the pre-declared expected failure: AAF-14 is 58–65% correct.
  - 42 unnecessary rollbacks; 40 of them left a security violation and 38 a reliability violation.
  - This is v1.4's R1 rolling back to an insecure previous release, or rolling back when the fault predates the release.
- **CPU-restriction cases** on Online Boutique: 48%.
- **O2** (keeping the feature, then lower footprint): AAF-14 60/146, AAF-15 95/146, D-Sec-14 109/146.

**What this means for the claims.**
- The registered primary arm (AAF-14) does **not** support a claim that AAF's cross-domain reasoning beats every single-domain view. A security-only expert and a block-any-CVE policy do better under O1.
- What the data support:
  1. integration beats non-security single-domain views, industry defaults and an unguided LLM;
  2. AAF's accuracy is driven by its rule set: v1.4's R1 is harmful, and v1.5, frozen before Study 17, removes most of the harm;
  3. selective investigation adds no value on full evidence and less than deterministic fetching on withheld evidence;
  4. the security-only comparison depends on the governance preference used to judge it. Under reliability-first preferences, the gap between AAF-14 and the security deciders is close to zero in either direction.
- This fits the agreed "when AAF's complexity is justified" framing. For these cases, a short rule set (v1.5 or v1.4 without R1) gives most of the value; the agentic investigation layer does not.

---

## 9. Independent scorer verification

**How the check was done.**
- A separate agent recomputed the results from the raw measurement and decision files, writing its own code from the protocol text.
- It had no access to `analyze17.py`, the wrappers or any result file. From `analyze.py` it read only the frozen action mapping `STATE_OF`.
- Its code and output are kept: `ops/s17/indep/score.py` (SHA256 65647949…) and `results.json` (SHA256 528375fb…).

**Primary analysis: full agreement.** Every quantity matches exactly:
- the populations (168 cases, 146 primary fault executions, 73 designs, strata 48 / 48 / 50);
- replicate agreement, 158/168;
- O1 and O2 counts for all 28 deciders, pooled and per application;
- per-stratum counts;
- every design-level sign test (counts, raw p, Holm p) in H17.1–H17.3, H17.6–H17.8 and S17-WSM;
- every effect size and bootstrap interval, to three decimals.

**Data checks, from the independent scorer:**
- no missing measurement files, no single-replicate cases, no unmapped labels;
- no duplicate completed (decider, case, run) rows;
- no GPT decider rows anywhere;
- AAF-14 and AAF-15 runs identical across their three runs and to the deterministic B1/B2 arms;
- B6-AD on OBN-07 has 2 completed runs (the persistent failure).

**One discrepancy, in the failures-as-escalation sensitivity only: B6-AD.**

| | Frozen code | Independent scorer |
|---|---|---|
| O1 correct | 95/146 | 94/146 |
| Designs + / − | 13 / 10 | 13 / 9 |
| Effect | +3.4 | +4.1 |

- **Cause** (traced): the two scorers break a tie differently once failed attempts are counted as escalation votes.
  - The frozen `maj_state` takes the lowest-numbered run **including** the escalation votes. A failed attempt and a completed run can share a run number; then "Escalate" sorts first alphabetically.
  - The independent scorer took the lowest-numbered **completed** run.
- **Where it matters:** two B6-AD cases, each a 3–3 tie between "none" and another state.
  - OBN-25: O1 is {none}; the frozen code's escalation is correct, the alternative (scale) is not.
  - SSA-01: both readings are wrong.
- **Which is right:** the protocol says "the lowest-numbered completed run's" (Am. 1 item 11) for the primary rule, and does not say how the tie-break applies once failed runs are counted. Both readings are defensible.
- **Effect on conclusions:** none (B6-AD p_Holm 1.0 under both).
- **Decision:** the frozen output stands as the registered result, and the paper should state the tie-break as implemented.
- The primary analysis is unaffected; there, failed attempts never vote.

**Labelling the independent scorer noted:** the protocol's hypotheses heading still says "n = 74 … exact McNemar". That is superseded by Amendments 4, 5 and 7 (146 executions, design-level sign test). The paper should cite the amended text.

---

## 10. Recommendation on Study 18

**Recommendation: Study 18 remains scientifically justified.** Execution still waits for joint review and your explicit approval.

Reasons:
1. **Study 18 asks a question Study 17 cannot answer:** whether agentic investigation finds decisive, unflagged facts better than deterministic playbooks, at equal budget, including under evidence attacks. Study 17 tests only flagged withholding.
2. **Study 17 makes the question sharper, not moot.** On withheld variants, deterministic fetching (B2) and always-on investigation (B3) already beat AAF's selective LLM investigation. A reviewer will ask whether that holds when the missing fact is not flagged. Study 18 is the registered test, and a negative Study 18 result would be as publishable as a positive one.
3. **It completes the DBA's Generative AI dimension,** whatever the direction of the result.

Cautions, all already covered by the registered design (no change proposed):
- Study 18 scores rules v1.4, v1.5 and PL-B. v1.4's full-evidence O1 is 68.5%, which compresses the headroom for v1.4-scored arms. The registered ALL (full-evidence reference) arm and the v1.5 scoring make this visible; results should be read per rule set.
- `analyze18.py` uses Study 17 decisions, which are now final, so it can run as registered.
- **Budget:** GPT ≈ $0.85 expected, ≤ $4.80 maximum if you approve the proposed cap; Qwen is free.

**Author decisions, 29 Dec 2026, 07:38 IST** (after reviewing this report):
1. Study 18 Qwen execution approved, under the registered protocol and the reviewed graceful-stop workflow, subject to all approved pre-run checks.
2. v1.4 stays the registered primary decider; v1.5 and PL-B stay in their registered secondary roles. No retrospective promotion of v1.5.
3. The Study 18 GPT arm is deferred to the checkpoint: official pricing and budget enforcement are to be verified, then separately approved.
4. The Study 19 decision follows a determination note (wording, chronology and justification of Amendment 20 and rules 6a/6b), with no waiver based on observed results.
5. Zero-vs-non-zero comparisons are reported separately from reversals, and the ambiguity of rule 6b is preserved (done in §1).
6. The Study 17 GPT record is retrieved, with no reason invented and the kill-switch assessment marked incomplete (done in §1).
7. The Study 17 outputs are committed, with a guard confirming zero workflows.
8. The governance-preference wording is corrected (done in §0, §6 and §8).
9. The failures-as-escalation implementation is described (done in §5).
10. No changes to objectives, hypotheses, protocols or framework; no new exploratory experiments.

---

## Files

**Analysis outputs** (written locally in the repo; not committed or pushed):
- `outcome_study17a/analysis17.json`, `outcome_study17b/analysis17.json`, `outcome_study17a/analysis17_pooled.json`;
- `revision_2026/results/oracle_sensitivity17.json`;
- `outcome_study17a/safeguard_b17.json`;
- `outcome_study17{a,b}/decisions/b3_derived.jsonl`, written by the frozen analyze17 as registered.

Committing them changes no workflow trigger path, but is not done without your approval.

**Supplementary and post hoc scripts** (local only; they import frozen functions unchanged):
- `ops/s17/sens_side_by_side.py`;
- `ops/s17/posthoc.py`.
