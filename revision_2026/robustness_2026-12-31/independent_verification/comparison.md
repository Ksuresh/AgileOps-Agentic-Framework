# Independent verification of the post hoc robustness exercise (SPEC.md, R-a to R-f)

**Verifier code:** `/home/claude/indep_robust/verify_robust.py` → `/home/claude/indep_robust/results_indep.json`.
It was written from SPEC.md, `outcome_study17a/PROTOCOL.md`-level definitions and the frozen `analyze17.py` / `analyze.py` (read only for the fault-set rule, the majority-state rule, design ids and STATE_OF). I reimplemented loading, majority state, oracles, threshold sweep, Pareto, chance baseline, imperfect actions, sign test, Holm and bootstrap myself, without importing the frozen module.
**Comparison code:** `/home/claude/indep_robust/compare.py`. `robustness_x.py` and `results.json` were opened only after my results were written.
**Integrity:** the SHA-256 values of SPEC.md (`86be06dd…`) and robustness_x.py (`2e126e42…`) on disk match `HASHES_BEFORE_RUN.txt`.

## Overall
- **3,712 reported numbers compared. 3,712 match** when my values are rounded to the official precision. Counts, n, design counts, ge/gt tallies and booleans match exactly. p values match to within 1e-12. Bootstrap diffs and CIs match to 3 dp. Chance-baseline expectations and CIs match to 2 dp. Expected counts in R-f match to 2 dp.
- **30 discrepancies, all in R-f `diffs_pts`, all ±0.1 pt.** They are a rounding artefact, not a bug or a deviation from the spec: details below.
- **Sanity anchors reproduced:** 220 executions (OB 74, SS 72, OTel 74) and 110 designs. Pooled O1 and O2 match the frozen `analysis17_pooled_3apps.json` (fault_cases) for every decider except B3-14 (see note 4), e.g. AAF-14 154, AAF-15 190, Abl-noR1 199, D-Sec-14 184, BlockAnyCVE 181. The frozen primary design-level tests (H17.1/2/3/6/7/8, WSM pair) and the frozen design bootstraps for D-SRE-14, D-Sec-14 and BlockAnyCVE are reproduced exactly. R-b default (2.0, 1.0, 300) = frozen; R-f q = 0 = frozen.

## Section by section
| Analysis | Compared | Result |
|---|---|---|
| top-level n, designs, frozen_check (23 deciders) | 25 | all match |
| R-a (146 exec / 73 designs): per-decider n/O1/O2 (all ALL-list deciders present), 7 families incl. p_exact/p_holm, 5 bootstraps | all | all match |
| R-b: 27 rows × 23 deciders (n, correct), 23 ranges, AAF14_ge/gt (22 each), AAF15_vs_DSec (21/19), AblnoR1_vs_DSec (27/27), default check | all | all match |
| R-c: retained OB 67/74, SS 71/72, OTel 69/74 (207; 110 designs); summary; tests; bootstraps | all | all match |
| R-d: d1/d2 × O1/O2 × pooled/OB/SS/OTel expected, CI, pct | all | all match (e.g. d1 O1 pooled 87.8 [75.48, 100.12]; d2 76.38 [64.80, 87.95]) |
| R-e: e1/e2 mean set size (2.064 / 1.955), mean O1 size 1.995, counts, tests, bootstraps | all | all match |
| R-f: 3 variants × 6 q × 23 deciders (n, expected_correct, pct) | all | all match |
| R-f diffs_pts (108 values) | 108 | 78 match, **30 differ by 0.1 pt** |

## Discrepancies
**D1. R-f `diffs_pts`, 30 of 108 values off by 0.1 percentage point.** Cause: the official script computes `round(round(pct_a,1) − round(pct_b,1), 1)`, a difference of percentages that were already rounded (robustness_x.py line 203), instead of rounding the exact difference. Example: q = 0, AAF-15 − D-Sec-14: exact (190 − 184)/220 = 2.727 → 2.7; official 86.4 − 83.6 = 2.8. When I apply the same double rounding, all 108 values match, and the largest gap between an official value and the exact value is 0.091 pt. This is a presentation-level rounding issue, not a bug in the analysis. The fix is to compute the diff from unrounded `exp/n`, or from `expected_correct` differences.

During the comparison, double rounding on my side caused 27 more apparent mismatches (bootstrap 3rd dp, R-e mean size, R-f pct). After I stopped rounding in my script, they all went away. They are not official discrepancies.

## Spec-conformance observations (no numerical consequence, but worth stating in REPORT.md)
1. **SPEC R-e statement "The Pareto set contains the O1 set" holds for e1 only.** For e1 it holds in 220/220 cases (I asserted it). For e2 it **fails in 38/220 cases**: an O1 state that loses the feature is dominated by a state with the same 3-violation vector that keeps it. This is why the mean e2 set size (1.955) is smaller than the mean O1 set size (1.995). The official script neither checks nor reports this. It is an error in how the spec describes e2, not an implementation bug; REPORT.md should say that e2 is not a superset of O1.
2. **R-e "Report Pareto-set sizes":** the official script reports only the mean set size. My distributions: e1 {1:97, 2:62, 3:25, 4:22, 5:14}; e2 {1:112, 2:56, 3:14, 4:26, 5:12}; O1 {1:107, 2:54, 3:24, 4:23, 5:12}. In 11 cases the e1 set is larger than the O1 set. Reporting is incomplete but not wrong.
3. **"Every decider" vs headline set:** R-a and R-c summaries use the frozen `summary` (the full ALL list). R-b, R-e and R-f report only the 23 headline deciders. The spec ("All deciders present…; headline set: …") is ambiguous, so this is acceptable. Note that R-e counts do not include LODO, Abl-base and others.
4. **B3-14 coverage:** there is no `b3_derived.jsonl` in `outcome_study19/measure/decisions/`, and the spec rightly forbids calling `derive_b3`. So B3-14 has n = 146 pooled (OB + SS) and n = 72 in R-a, while the frozen 3-app pooled file has n = 220. The official script and my script agree on this. It affects only the non-headline B3-14 rows in the R-a/R-c summaries. Either flag it in REPORT.md or drop B3-14 from those tables.
5. **R-b ge/gt use accuracy proportions, not counts.** I agree, and it matches the spec's "accuracy". It matters only for the GPT arms with fewer cases. B6-AD-GPT: proportions give 0/27 settings where AAF-14 ≥, counts would give 24/27. B6-14E-AD-GPT: 6 vs 27. REPORT.md should state that proportions were used.
6. **R-d "beside every decider's observed count":** results.json does not put observed counts beside the R-d block. They are available in `frozen_check`. This is a presentation point only.
7. R-e/R-b `sc_from_sets` sets O2 = O1, which is harmless because only O1-style accuracy is reported there. Do not read any O2 from those blocks.
8. Design ids: official `OB:OB-01`, mine `OB-OB-01`. These are equivalent, and the frozen ids (`OB-01`, `SS-01`, `OT-01`) are already unique to each application, so pooling causes no collisions.

## Conclusion
The official `results.json` is reproduced independently from the raw files and SPEC.md. Every count, test, Holm-adjusted p, bootstrap, chance-baseline interval, Pareto result and imperfect-action expectation matches. The only numerical differences are 30 ±0.1-pt values in R-f `diffs_pts`, caused by double rounding. I found no evidence that robustness_x.py deviates from SPEC.md in substance. The points above are a spec misstatement (e2 ⊉ O1) and reporting gaps.
