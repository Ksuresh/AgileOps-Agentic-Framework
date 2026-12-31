# Post hoc robustness exercise — report (Addendum X item 2)

**Status:** explicitly post hoc. Specified in `SPEC.md` (sha256 86be06dd…) and implemented in `robustness_x.py` (2e126e42…), both committed in 59df0857 **before** execution (31 Dec 2026). Run once on frozen data; output `results.json`. The registered primary analyses, hypotheses, case sets, comparator decisions, oracles, rule sets and scoring are unchanged, and nothing here replaces a registered result. No experiments, measurements, model calls or paid evaluations. Built-in checks passed: the default threshold setting and q = 0 both reproduce the frozen pooled counts exactly. Independent verification: 3,712/3,742 values matched; remainder ±0.1 rounding (§8).

Scope: primary fault set, 220 executions / 110 designs (OB 74, SS 72, OTel 74). Tests: design-level exact sign test, Holm within the registered families (post hoc p values); cluster bootstrap over designs (10,000, seed 1717). "AAF-14" = v1.4 (registered primary); "AAF-15" = v1.5 (pre-frozen secondary).

## 0. Terminology and reading conventions (added 31 Dec 2026, Addendum Z)
"Pareto" in SPEC.md and results.json denotes **non-dominance scoring without an explicit domain priority ordering**: an action state is acceptable if no other state is at least as good on every violation type and strictly better on one. It still depends on the registered thresholds and on treating the three violation types as the criteria, so it is not preference-free. Throughout this report, counts and differences give the **direction** of an effect; **statistical significance** is claimed only where a post hoc test is reported (design-level sign test, Holm within registered families), and similar observed accuracy is never read as equivalence (no equivalence margin exists).

## 1. Summary of what changed and what did not

| Finding in the registered analysis | R-a excl. OB | R-b 27 thresholds (direction only) | R-c replicate-agreeing | R-e non-dominance (3 types) | R-f imperfect actions (direction only) | Verdict |
|---|---|---|---|---|---|---|
| v1.4 beats DevOps-, SRE-, FinOps-only, always-rollback, most-severe-domain, the three industry defaults, unguided Qwen | holds (all p_Holm ≤ 0.0034, security gate highest; SRE-only and most-severe-domain now significant) | holds in 27/27 settings | holds | holds (non-dominance + feature loss: SRE-only and most severe domain no longer distinguishable, p_Holm 0.16) | n/a (descriptive) | **Robust, one exception** |
| Security-only and BlockAnyCVE ahead of v1.4 | holds (−13.7 [−25.3, −2.1]; p_Holm 0.12) | holds in 27/27 (v1.4 never ≥ either) | holds (−14.0 [−24.3, −3.9]; p_Holm 0.098) | same direction; **becomes significant** (12/34 designs, p_Holm 0.0033; −16.4 [−25.5, −7.3]) | shrinks as patching becomes unreliable; ≈0 at 50% patch failure | **Direction robust (R-a–R-e); significant only under non-dominance scoring; reverses marginally (+0.4) at 50% hypothetical patch failure** |
| v1.5 more accurate than v1.4 (H17.6) | holds (9/0) | holds 27/27 | holds (23/0) | holds (24/0) | holds | **Robust** |
| v1.5 overall ahead of security-only (190 vs 184; descriptive) | **reverses** (121 vs 125; −2.7 [−13.0, 8.2]) | v1.5 ≥ security-only in 21/27, > in 19/27 | 178 vs 172 (+2.9 [−6.2, 11.9]) | **tie** (191 vs 191) | grows with patch failure; shrinks with mitigation failure | **Direction not robust (depends on Online Boutique, thresholds and scoring); never significant** |
| R1 ablation the most accurate rule set | holds (130/146) | holds 27/27 (> security-only in 27/27) | holds (+7.2 [1.0, 13.7] vs security-only) | holds (206) | declines with patch failure | **Robust (still misses every rollback-only case)** |
| Plain weighted sum worse than v1.4 (pooled p_Holm 0.041) | holds (p_Holm 0.040) | v1.4 > WSM 27/27 | holds (p_Holm 0.027) | p_Holm 0.055 | n/a | **Mostly robust** |
| Removing DevOps evidence raises v1.4's accuracy | weakens (8/18, p_Holm 0.23) | — | holds (p_Holm 0.0033) | strengthens | n/a | **Robust except without OB** |
| No difference from GPT given the full policy | holds | v1.4 ≥ it in 6/27 settings only | holds | holds | n/a | **Robust (no detected difference); GPT's accuracy on its decided cases is slightly higher in most settings** |

## 2. R-a: excluding Online Boutique (SS + OTel; 146 executions, 73 designs)
O1 (of 146): R1 ablation 130; security-only 125; BlockAnyCVE 123; v1.5 121; priority list 106; v1.4 105; Qwen full policy 91; WSM-bonus 88; WSM 78; most severe domain 65; SRE-only 54; Canary 49; always none 35.
Design-level, v1.4 vs: DevOps-only 30/2; SRE-only 37/10 (p_Holm 0.0004); FinOps-only 45/7; security-only 9/20 (p 0.061, p_Holm 0.12); always rollback 36/3; most severe domain 37/11 (p_Holm 0.0007); BlockAnyCVE 11/20 (p_Holm 0.15); Canary 32/0; SecGate 29/10; Pipeline 28/3; unguided Qwen 25/4; Qwen v1.4 policy 12/2 (p 0.013, p_Holm 0.065); Qwen v1.0 policy 13/10; GPT deciders 1/1, 24/10, 9/11 (n.s.); WSM 26/11 (p_Holm 0.040); WSM-bonus 27/17 (0.17); without DevOps evidence 8/18 (p_Holm 0.23); without security evidence 27/0. v1.5 vs v1.4 9/0 (p 0.0039). Bootstraps: v1.4 − security-only −13.7 [−25.3, −2.1]; v1.4 − BlockAnyCVE −12.3 [−24.7, −0.7]; v1.4 − SRE-only +34.9 [19.9, 49.3]; **v1.5 − security-only −2.7 [−13.0, 8.2]**; R1 ablation − security-only +3.4 [−2.7, 10.3].
**Reading:** every registered direction holds without OB. v1.5's overall lead over security-only in the three-application data comes from OB; without it security-only is slightly ahead, not significantly.

## 3. R-b: 27-setting oracle-threshold sweep
Grid: reliability factor 1.5/2.0/3.0 × healthy median p95; error threshold 0.5/1/2%; cost threshold 200/300/400 m. Decisions unchanged.
Range of pooled O1 (of 220): v1.4 146–156; v1.5 182–191; R1 ablation 199–206; security-only 181–188; BlockAnyCVE 179–187; priority list 147–157; SRE-only 85–89; most severe domain 102–117; WSM 115–122; WSM-bonus 136–150; Canary 64–78; Qwen full policy 135–141; GPT full policy 129–137 (of its decided cases); always none 41–53.
v1.4 ≥ (and >) comparator in: SRE-, DevOps-, FinOps-only, always rollback, most severe domain, Canary, SecGate, Pipeline, WSM, WSM-bonus, unguided Qwen, Qwen full policy, unguided GPT, always none — 27/27; Qwen v1.0 policy 24/27 (> 20/27); GPT full policy 6/27; GPT v1.0 policy 0/27; security-only, BlockAnyCVE, v1.5, R1 ablation, priority list 0/27.
v1.5 ≥ security-only in 21/27 settings (> in 19); the six settings in which security-only is ahead are all at the strictest reliability factor (1.5). R1 ablation > security-only in 27/27.
**Reading:** the registered ordering is stable across thresholds; the v1.5-versus-security-only comparison is threshold-sensitive.

## 4. R-c: replicate-agreeing cases (207 of 220; OB 67/74, SS 71/72, OTel 69/74)
O1 (of 207): R1 ablation 187; v1.5 178; security-only 172; BlockAnyCVE 171; priority list 144; v1.4 143; WSM-bonus 130; Qwen full policy 128; WSM 111; most severe domain 97; SRE-only 80; Canary 68; always none 42.
v1.4 vs security-only 18/33 (p 0.049, p_Holm 0.098); vs BlockAnyCVE 19/33 (p_Holm 0.098); all other registered directions and significance as in the full set (WSM p_Holm 0.027; without DevOps evidence 12/35, p_Holm 0.0033). Bootstraps: v1.4 − security-only −14.0 [−24.3, −3.9]; v1.5 − security-only +2.9 [−6.2, 11.9]; R1 ablation − security-only +7.2 [1.0, 13.7].
**Reading:** measurement noise in the 13 disagreeing executions does not drive any conclusion.

## 5. R-d: analytical random-chance baseline
| Distribution | Expected O1 (of 220) [95%] | % | Expected O2 | % |
|---|---|---|---|---|
| d1: uniform over 5 measured states | 87.8 [75.5, 100.1] | 39.9 | 56.8 [44.7, 68.9] | 25.8 |
| d2: uniform over 8 labels (frozen mapping) | 76.4 [64.8, 88.0] | 34.7 | 46.5 [35.8, 57.2] | 21.1 |
Per application (d1, O1): OB 29.4 (39.7%), SS 28.0 (38.9%), OTel 30.4 (41.1%).
**Reading:** chance is high because O1 sets average 2.0 of 5 states. v1.4 (154), v1.5 (190) and the security-first policies (181–184) are far above chance. Several comparators are at or below chance (d1): below its interval are FinOps-only 55, always none 49 and always rollback 74; within it are Canary 76, DevOps-only 82, SRE-only 89 and Pipeline 92; SecGate 102 is just above. Advantages over these comparators therefore show that they are weak, not that v1.4 is strong.

## 6. R-e: non-dominance scoring without an explicit domain priority ordering (SPEC: "Pareto")
- **e1 (three violation types):** mean acceptable-set size 2.06 (O1 2.00). O1-style accuracy (of 220): R1 ablation 206; v1.5 191; security-only 191; BlockAnyCVE 188; priority list 156; v1.4 155; Qwen full policy 143; WSM-bonus 140; WSM 122; most severe domain 107; SRE-only 91; Canary 76; always none 50. **v1.4 vs security-only 12/34 designs, p 0.0016, p_Holm 0.0033; vs BlockAnyCVE 14/33, p_Holm 0.0079**; v1.4 − security-only −16.4 [−25.5, −7.3]; v1.5 − security-only 0.0 [−8.2, 8.2]; R1 ablation − security-only +6.8 [0.9, 13.2]. All advantages of v1.4 over the weaker comparators hold; WSM p_Holm 0.055.
- **e2 (adds feature loss):** mean set size 1.96. R1 ablation 213; security-only 198; BlockAnyCVE 195; v1.5 186; WSM-bonus 145; priority list 132; v1.4 131. v1.4 vs security-only 8/49 (p_Holm 1.1×10⁻⁷); v1.5 − security-only −5.5 [−13.2, 2.3]; v1.4 no longer distinguishable from SRE-only (45/29, p_Holm 0.16) or most severe domain (42/28, p_Holm 0.16); GPT v1.0 policy ahead of v1.4 (5/34, p_Holm 1.2×10⁻⁵).
**Reading:** under non-dominance scoring without an explicit domain priority ordering, the security-first policies' advantage over v1.4 becomes statistically significant (post hoc), and v1.5 only ties them; when delivery counts, policies that never roll back gain further. This is contradictory evidence for v1.4 and must be reported prominently.

## 7. R-f: hypothetical imperfect patch and mitigation
Assumption: each patch (and/or mitigation) independently fails with probability q, leaving the system as measured under *none*. Expected pooled O1 accuracy (%):
| Variant, q | v1.4 | v1.5 | R1 ablation | Security-only | BlockAnyCVE | SRE-only | v1.4 − sec.-only | v1.5 − sec.-only |
|---|---|---|---|---|---|---|---|---|
| any, 0 | 70.0 | 86.4 | 90.5 | 83.6 | 82.3 | 40.5 | −13.6 | +2.8 |
| both, 0.2 | 70.7 | 84.0 | 85.3 | 79.9 | 78.8 | 45.1 | −9.2 | +4.1 |
| both, 0.5 | 72.5 | 81.2 | 78.4 | 75.0 | 74.3 | 53.1 | −2.5 | +6.2 |
| patch only, 0.2 | 70.1 | 84.1 | 85.6 | 78.1 | 77.0 | 46.9 | −8.0 | +6.0 |
| patch only, 0.5 | 70.2 | 80.7 | 78.4 | 69.8 | 69.1 | 56.6 | +0.4 | +10.9 |
| mitigation only, 0.2 | 70.4 | 86.0 | 89.9 | 85.2 | 83.8 | 38.4 | −14.8 | +0.8 |
| mitigation only, 0.5 | 70.9 | 85.5 | 89.1 | 87.5 | 86.1 | 35.2 | −16.6 | −2.0 |
**Reading:** the security-only advantage over v1.4 relies on patches being reliable; it disappears at about 50% patch failure. Unreliable mitigation has the opposite effect. These are hypothetical, untested assumptions about action reliability, not measurements.

## 8. Independent verification
A separate agent implemented R-a to R-f from SPEC.md and the raw files without reading `robustness_x.py` or `results.json` first (`independent_verification/`). It matched **3,712 of 3,742** compared values; the other 30 are R-f point differences that differ by ±0.1 because the script subtracts percentages already rounded to one decimal (e.g. v1.5 − security-only at q = 0 is 2.73, reported 2.8). The hashes of SPEC.md and robustness_x.py on disk match HASHES_BEFORE_RUN.txt, and both built-in checks reproduce the frozen counts. Notes from the verifier, none changing a number:
1. SPEC R-e states that the Pareto set contains the O1 set. This holds for e1 (220/220) but not for e2 (fails in 38/220 cases): an O1 action that loses the feature is dominated by an action with the same three violations that keeps it. Hence the e2 mean set size (1.955) is below the O1 mean (1.995). The spec sentence is corrected here, not in SPEC.md (frozen).
2. Pareto set-size distributions (cases with 1/2/3/4/5 acceptable states): e1 97/62/25/22/14; e2 112/56/14/26/12.
3. B3-14 has no OTel derived decisions (the frozen `derive_b3` was deliberately not run), so its rows cover 146 pooled cases; it is not a headline decider.
4. R-b compares accuracy proportions; for GPT deciders with fewer decided cases, counts would give different tallies (v1.4 ≥ GPT v1.0 policy in 24/27 by count vs 0/27 by proportion; ≥ GPT full policy 27/27 vs 6/27). Proportions are the appropriate basis.
5. R-b, R-e and R-f report the 23 headline deciders; R-a and R-c report all.

## 8a. Correction (31 Dec 2026, after the independent claim check of manuscript v0.7)
The §1 summary row originally stated "all p_Holm ≤ 0.0007" for R-a; the security gate's value is 0.0034 (§2 lists SecGate 29/10, p_Holm 0.0034). The same row now also records the e2 exception from §6. No result changed.

## 9. Implications for the manuscript (post hoc; separate from the confirmatory results)
1. The arbitration findings against single-domain, simple fixed, compensatory and default policies are robust to every perturbation tested.
2. v1.4's deficit against the security-first policies keeps its direction in every analysis of the measured outcomes (R-a to R-e) and becomes significant under non-dominance scoring; under hypothetical imperfect patching it narrows and reverses marginally at q = 0.5 (+0.4 points); it narrows only if patching is assumed unreliable.
3. v1.5's lead over the security-only rules is not robust in direction and was never shown to differ (bootstrap intervals all include zero; no test registered for this pair): it depends on Online Boutique, on the reliability threshold and on the scoring. The manuscript reports similar observed accuracy (not equivalence), with v1.5 more balanced across incident types. v1.5's advantage over v1.4 kept its direction in every analysis and was significant in every analysis in which it was tested (R-a, R-c, R-e).
4. Several comparators perform at or below random chance; advantages over them are evidence that they are weak.
5. Analytical expansion is closed after this exercise (Addendum X).
