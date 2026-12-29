# Study 17: boundary conditions of cross-domain arbitration (supplementary, post-unblinding)

Date: 29 Dec 2026, requested by the author at 08:54 IST.

**Status: EXPLORATORY.**
- Not registered; done after unblinding.
- Descriptive only: no hypothesis tests or p-values. Intervals are 95% design-cluster bootstrap intervals (seed 1717).
- Nothing here changes the registered hypotheses, primary results, oracle, scoring or design. The registered results in `STUDY17_RESULTS.md` stand as reported.

**Method record:**
- **Definitions:** `DEFINITIONS.md`, hashed before the first run (`HASHES_BEFORE_RUN.txt`: DEFINITIONS 7c1f7222…, boundary17.py a912994f…). The authors already knew the aggregate results, so the definitions cannot be called blind.
- **Code:** `boundary17.py` and `residuals17.py`. The latter was added after the first run and is labelled as such. Both import the frozen `analyze17.py` unchanged.
- **Population:** the registered primary fault set, 146 executions in 73 designs.

**Labels:**
- **[R] Registered subgroup or measure:**
  - strata S1/S2/S4 (H17.4);
  - S1 split by the fault the release added (Am. 4);
  - error directions (Am. 2);
  - O2;
  - grid-weighted accuracy (Am. 8);
  - Safeguard B (Am. 20);
  - O3 orderings (Am. 22).
- **[E] Exploratory:** everything defined in `DEFINITIONS.md`, namely incident profiles, SEC-involved / NON-SEC, conflict definitions, unresolved violations, feature preservation, mix sensitivity and worst-group accuracy.

**Independent check:** see §8.

---

## 1. How the sample breaks down [E]

The incident profile is taken from the violations the released state leaves when no action is taken ("none"), as the oracle measures them.

| Group | Executions | Designs | OB / SS | Registered strata S1 / S2 / S4 |
|---|---|---|---|---|
| **SEC-involved** (a security violation under "none") | 102 (69.9%) | 51 | 48 / 54 | 24 / 38 / 40 |
| **NON-SEC** (no security violation; a reliability and/or cost violation) | 38 (26.0%) | 20 | 23 / 15 | 18 / 10 / 10 |
| **P-0** (no violation under "none") | 6 | 4 | 3 / 3 | 6 / 0 / 0 |
| **CONFLICT** (no action leaves zero violations, but at least two domains are each clearable by some action) | 36 | 22 | 23 / 13 | 14 / 8 / 14 |
| **RB-SEC-CONFLICT** (rollback clears reliability but leaves a security violation) | 23 | 16 | 13 / 10 | 20 / 0 / 3 |

- **Profiles:**
  - with security: P-S 28, P-SR 40, P-SC 15, P-SRC 19;
  - without security: P-R 26, P-RC 10, P-C 2;
  - P-0: 6.
- **Conflicts are almost all SEC-involved:** 35 of the 36 conflicts.
- **The registered stratum S1 and the measured RB-SEC conflict overlap** (20 of the 23 RB-SEC conflicts are S1) but are not the same set.
- **Rollback is the only O1-correct action in 11 executions:** 8 SEC-involved and 3 NON-SEC.

## 2. O1 correctness by incident type [E]

Each cell is O1-correct / n, then the percentage.

| Decider | All 146 | SEC-involved (102) | NON-SEC (38) | CONFLICT (36) | No conflict (110) | RB-SEC conflict (23) | **Worst group** (SEC / NON-SEC) |
|---|---|---|---|---|---|---|---|
| **AAF-14** (primary) | 100 (68.5) | 75 (73.5) | 20 (52.6) | 33 (91.7) | 67 (60.9) | 20 (87.0) | 52.6 |
| **AAF-15** | 127 (87.0) | 88 (86.3) | 34 (89.5) | 35 (97.2) | 92 (83.6) | 22 (95.7) | **86.3** |
| Abl-noR1 (v1.4 minus R1) | 129 (88.4) | 89 (87.3) | 35 (92.1) | 30 (83.3) | 99 (90.0) | 17 (73.9) | **87.3** |
| Abl-base (v1.1) | 115 (78.8) | 75 (73.5) | 35 (92.1) | 29 (80.6) | 86 (78.2) | 17 (73.9) | 73.5 |
| **D-Sec-14** | 121 (82.9) | **94 (92.2)** | 21 (55.3) | 31 (86.1) | 90 (81.8) | 15 (65.2) | 55.3 |
| BlockAnyCVE | 119 (81.5) | **94 (92.2)** | 21 (55.3) | 31 (86.1) | 88 (80.0) | 15 (65.2) | 55.3 |
| SecGate | 68 (46.6) | 41 (40.2) | 21 (55.3) | 22 (61.1) | 46 (41.8) | 18 (78.3) | 40.2 |
| D-SRE-14 | 54 (37.0) | 14 (13.7) | 34 (89.5) | 13 (36.1) | 41 (37.3) | 10 (43.5) | 13.7 |
| D-DevOps-14 | 54 (37.0) | 36 (35.3) | 13 (34.2) | 21 (58.3) | 33 (30.0) | 19 (82.6) | 34.2 |
| D-FinOps-14 | 34 (23.3) | 7 (6.9) | 22 (57.9) | 6 (16.7) | 28 (25.5) | 4 (17.4) | 6.9 |
| Canary | 50 (34.2) | 29 (28.4) | 15 (39.5) | 19 (52.8) | 31 (28.2) | 19 (82.6) | 28.4 |
| PL-B | 101 (69.2) | 76 (74.5) | 20 (52.6) | 33 (91.7) | 68 (61.8) | 20 (87.0) | 52.6 |
| Dominant | 64 (43.8) | 24 (23.5) | 35 (92.1) | 18 (50.0) | 46 (41.8) | 10 (43.5) | 23.5 |
| Pipeline | 62 (42.5) | 41 (40.2) | 15 (39.5) | 23 (63.9) | 39 (35.5) | 19 (82.6) | 39.5 |
| WSM | 73 (50.0) | 33 (32.4) | 34 (89.5) | 14 (38.9) | 59 (53.6) | 14 (60.9) | 32.4 |
| WSM-bonus | 86 (58.9) | 46 (45.1) | 35 (92.1) | 24 (66.7) | 62 (56.4) | 14 (60.9) | 45.1 |
| AlwaysRollback | 55 (37.7) | 41 (40.2) | 14 (36.8) | 23 (63.9) | 32 (29.1) | 19 (82.6) | 36.8 |
| AlwaysNone | 29 (19.9) | 2 (2.0) | 21 (55.3) | 0 | 29 (26.4) | 4 (17.4) | 2.0 |
| B6-AD (LLM, v1.0 policy) | 95 (65.1) | 71 (69.6) | 19 (50.0) | 28 (77.8) | 67 (60.9) | 17 (73.9) | 50.0 |
| B6-14E-AD (LLM, v1.4 policy) | 90 (61.6) | 68 (66.7) | 18 (47.4) | 29 (80.6) | 61 (55.5) | 16 (69.6) | 47.4 |

**P-0 (6 executions, no action needed):** D-Sec-14, SecGate, D-SRE-14, Canary, Pipeline, WSM and AlwaysNone 6/6; AAF-14, AAF-15 and PL-B 5/6; BlockAnyCVE 4/6; AlwaysRollback 0/6.

**Healthy releases (6, outside the fault set):** all deciders shown here 6/6.

**Paired differences, percentage points [95% design-cluster CI]:**

| Comparison | SEC-involved | NON-SEC | CONFLICT | No conflict | RB-SEC conflict |
|---|---|---|---|---|---|
| AAF-14 − D-Sec-14 | **−18.6 [−31.4, −6.9]** | −2.6 [−36.1, +29.7] | +5.6 [−10.8, +23.3] | **−20.9 [−35.6, −6.3]** | +21.7 [0.0, +46.2] |
| AAF-15 − D-Sec-14 | −5.9 [−14.7, +2.9] | **+34.2 [+5.6, +60.5]** | +11.1 [−2.7, +26.5] | +1.8 [−11.0, +14.7] | **+30.4 [+4.5, +57.9]** |
| Abl-noR1 − D-Sec-14 | **−4.9 [−10.8, −1.0]** | **+36.8 [+16.7, +57.5]** | −2.8 [−8.8, 0.0] | +8.2 [−1.8, +18.4] | +8.7 [−8.7, +30.4] |
| AAF-15 − AAF-14 | **+12.7 [+4.9, +21.6]** | **+36.8 [+18.9, +56.4]** | +5.6 [0.0, +13.5] | **+22.7 [+13.6, +32.7]** | +8.7 [0.0, +21.7] |
| AAF-14 − D-SRE-14 | **+59.8** | **−36.8 [−62.2, −10.5]** | **+55.6** | **+23.6** | **+43.5** |
| AAF-15 − D-SRE-14 | **+72.5** | 0.0 [−17.9, +18.4] | **+61.1** | **+46.4** | **+52.2** |
| AAF-14 − Dominant | **+50.0** | **−39.5 [−63.2, −13.5]** | **+41.7** | **+19.1** | **+43.5** |
| AAF-15 − Dominant | **+62.7** | −2.6 [−18.9, +13.9] | **+47.2** | **+41.8** | **+52.2** |
| AAF-15 − WSM-bonus | **+41.2** | −2.6 [−18.9, +13.9] | **+30.6** | **+27.3** | **+34.8** |
| AAF-15 − B6-AD | **+16.7** | **+39.5** | **+19.4** | **+22.7** | +21.7 [−3.8, +47.8] |

Bold marks intervals that exclude 0. Intervals not shown are in `boundary17.json`.

## 3. Where the security-only policy succeeds and where it fails [E]

**It succeeds where security is involved and no reliability trade-off is forced.**
- In SEC-involved incidents, D-Sec-14 and BlockAnyCVE are O1-correct in **94/102 (92.2%)**. That is the highest of all deciders: above AAF-15 (86.3%), Abl-noR1 (87.3%) and AAF-14 (73.5%).
- **D-Sec-14 vs AAF-14 within SEC-involved:** D-Sec-14 right and AAF-14 wrong in 24; the reverse in 5.
- **D-Sec-14 vs AAF-15 within SEC-involved:** 11 vs 5.
- D-Sec-14 never leaves a security violation (0 of 146), always keeps the feature (146/146), and never makes an unnecessary rollback.

**It fails where the incident is not about security.**
- In NON-SEC incidents it is O1-correct in **21/38 (55.3%)**, exactly the same as AlwaysNone. Its 17 errors are all "no action" where the O1 action was mitigate (9), mitigate or rollback (4), rollback (3) or scale (1).
- **It also misses every rollback-only case:** 11 of 11 across all groups, including 8 SEC-involved where it patched while rollback was the only O1 action.
- **Within the RB-SEC conflict** it is 15/23 (65.2%), against AAF-15 22/23 and AAF-14 20/23.

**This finding depends on the application.**
- In **Online Boutique NON-SEC**, D-Sec-14 gets 9/23 vs AAF-15 23/23.
- In **Sock Shop NON-SEC**, D-Sec-14 gets 12/15 vs AAF-15 11/15, so **D-Sec-14 is at least as good as AAF-15 there**.
- The NON-SEC advantage of cross-domain rules comes mainly from Online Boutique (where cartservice CPU restriction causes availability loss), on only 15 Sock Shop executions.

## 4. Error directions, unresolved violations and feature preservation (all 146)

| Decider | Unnecessary rollbacks [R] | Missed rollbacks [R] (of 11) | Security left [E] | Reliability left [E] | Cost left [E] | Mean excess violations [E] | Feature kept [E] | O1 and feature kept, where possible [E] (of 135) | O2 [R] |
|---|---|---|---|---|---|---|---|---|---|
| AAF-14 | **42** | 3 | 63 | 62 | 40 | 0.384 | 62 | 58 | 60 |
| AAF-15 | 12 | 3 | 36 | 57 | 39 | 0.158 | 107 | 100 | 95 |
| Abl-noR1 | 0 | **11** | 5 | 78 | 45 | 0.130 | 146 | 129 | 110 |
| D-Sec-14 | 0 | **11** | **0** | **90** | 46 | 0.185 | 146 | 121 | 109 |
| BlockAnyCVE | 0 | 11 | 0 | 92 | 46 | 0.199 | 146 | 119 | 107 |
| D-SRE-14 | 0 | 11 | 102 | 66 | 54 | 0.774 | 146 | 54 | 17 |
| PL-B | 42 | 3 | 62 | 62 | 40 | 0.377 | 62 | 59 | 61 |
| Pipeline | 83 | 0 | 104 | 89 | 43 | 0.870 | 8 | 7 | 14 |
| B6-AD | 31 | 7 | 49 | 76 | 42 | 0.397 | 95 | 75 | 70 |

**What the unresolved violations show** (`residuals17.py`, [E]):
- **D-Sec-14 leaves a reliability violation in 90 decisions.** In 48 of them some action could have cleared it. O1 still counts 28 of those 48 correct, because clearing reliability would have cost a security violation.
- **AAF-15 leaves a security violation in 36 decisions,** almost all rollbacks (31). Security was clearable (patch) in every one. O1 counts 20 correct, because each was a one-for-one trade in which rollback cleared reliability.
- **AAF-14 leaves 63 security violations,** 62 of them by rollback. Only 22 of the 63 are O1-correct.

So both kinds of policy leave the other domain's problem in place. **O1 treats the two trades as equally correct.** Which is preferable is a governance choice: the registered O3 orderings (Am. 22) show exactly this. That makes these figures descriptions of the trade each policy makes, not proof that either policy is right.

**Feature preservation:**
- Security-only policies always keep the feature, and so do Abl-noR1 and Abl-base: they never roll back.
- AAF-14 keeps it in 62/146 decisions because of R1's rollbacks; AAF-15 in 107/146.
- The best rate of choosing an O1 action that keeps the feature, where one exists: Abl-noR1 129/135, then D-Sec-14 121/135, AAF-15 100/135, AAF-14 58/135.

## 5. Sensitivity to the mix of incident types [E]

The sample is 72.9% SEC-involved among SEC + NON-SEC incidents. The protocol calls it a boundary-case benchmark, not a representative sample (Am. 4 item 2). Each decider's per-group accuracy is held fixed and the mix re-weighted:

| SEC-involved share | 0% | 30% | 50% | 70% | 85% | 100% |
|---|---|---|---|---|---|---|
| AAF-14 | 52.6 | 58.9 | 63.1 | 67.3 | 70.4 | 73.5 |
| AAF-15 | 89.5 | 88.5 | 87.9 | 87.2 | 86.8 | 86.3 |
| Abl-noR1 | 92.1 | 90.7 | 89.7 | 88.7 | 88.0 | 87.3 |
| D-Sec-14 | 55.3 | 66.3 | 73.7 | 81.1 | 86.6 | 92.2 |
| Dominant | 92.1 | 71.5 | 57.8 | 44.1 | 33.8 | 23.5 |
| WSM-bonus | 92.1 | 78.0 | 68.6 | 59.2 | 52.2 | 45.1 |

- **AAF-15 vs D-Sec-14:** equal at a SEC-involved share of **85.3%**. Below that, AAF-15 has the higher re-weighted accuracy; above it, D-Sec-14 does. Abl-noR1 vs D-Sec-14 crosses at 88.3%.
- **AAF-14 vs D-Sec-14: no crossover.** AAF-14 is lower in both groups, so it is lower at every mix (NON-SEC difference −2.6, interval −36.1 to +29.7).
- **AAF-15 and Abl-noR1 are the only deciders whose accuracy stays within 86–92% across the whole range.** Each single-domain or simple compensatory policy is strong in one region and weak in the other.
- **Leave-one-profile-out:** removing any one profile does not reverse the ranking. AAF-15 and Abl-noR1 stay at 85–92%. D-Sec-14 ranges from 76.4% (without P-SR) to 90.0% (without P-R). AAF-14 ranges from 62.7% to 73.6%.
- **Grid-weighted [R]:** AAF-14 0.731, AAF-15 0.874, D-Sec-14 0.786.

These are re-weightings of the observed data. They show how the aggregate ranking depends on the mix; they cannot show which mix occurs in practice.

## 6. Registered subgroups, for reference [R]

| Subgroup | AAF-14 | AAF-15 | Abl-noR1 | D-Sec-14 |
|---|---|---|---|---|
| H17.4 S1 (48) | 31 | 36 | 41 | 38 |
| H17.4 S2 (48) | 28 | 47 | 47 | 48 |
| H17.4 S4 (50) | 41 | 44 | 41 | 35 |
| S1, crash added (26) | 17 | 17 | 20 | 23 |
| S1, perf added (38) | 27 | 33 | 36 | 29 |

The S1 rows by added fault include S1P cases, as registered.

- **Safeguard B** (Online Boutique CP cases, 21): AAF-14 10, AAF-15 18, D-Sec-14 15.
- **O3 orderings:** D-Sec-14's advantage over AAF-14 is large under security-first orderings and near zero under reliability-first ones (see `STUDY17_RESULTS.md` §6).

## 7. Findings, including those that contradict the research premise

**Against the premise, or limiting it:**
1. **AAF-14, the registered primary arm, is not better than the security-only policy in any group with a clear result.**
   - It is worse in SEC-involved (−18.6) and in no-conflict incidents (−20.9).
   - In NON-SEC it is no better than doing nothing (20/38, the same as D-Sec-14's 21/38 and below AlwaysNone's 21).
   - Its only advantage is in the RB-SEC conflict, +21.7, with an interval reaching 0.0.
   - Its cross-domain rule R1 does harm wherever rolling back the release is wrong.
2. **Security-only is the best policy for SEC-involved incidents** (92.2%), above every AAF variant. Abl-noR1 is lower by 4.9 points with an interval that excludes 0.
3. **In NON-SEC incidents, simple single-view or compensatory policies match AAF-15:**
   - D-SRE-14 89.5%, Dominant 92.1%, WSM and WSM-bonus 89.5–92.1%, against AAF-15 89.5%;
   - Abl-base (v1.1 without R1 and R2) and Abl-noR1 92.1%.

   Cross-domain rules are not needed there; reliability-aware ones are.
4. **In Sock Shop NON-SEC, D-Sec-14 (12/15) is at least as good as AAF-15 (11/15).** The NON-SEC advantage is mainly an Online Boutique result.
5. **The rule set that is most robust across incident types is Abl-noR1,** which removes AAF's release-regression rule. It ties or exceeds AAF-15 in every group except the conflict groups.
6. **AAF-15 leaves a clearable security violation in place 36 times,** by choosing rollback. O1 counts most of these as equal trades, but under a security-first preference they would be errors.

**Consistent with the premise (descriptive, not confirmatory):**
1. **A security-only policy is insufficient for incidents without a security violation:** 55.3% NON-SEC, the same as doing nothing. It also misses every case where rollback was the only O1 action (11/11).
2. **In conflict incidents, the cross-domain rule sets are the most accurate:**
   - CONFLICT: AAF-15 97.2%, AAF-14 and PL-B 91.7%, D-Sec-14 86.1%;
   - RB-SEC conflict: AAF-15 95.7%, D-Sec-14 65.2%;
   - AAF-15 − D-Sec-14 is +30.4 [4.5, 57.9] in the RB-SEC conflict (16 designs).
3. **Every policy except the AAF rule sets and their ablations has a severe weak spot:**
   - D-Sec-14 at 55% on NON-SEC;
   - D-SRE-14 at 14% on SEC-involved;
   - Dominant 24%, WSM-bonus 45% and Pipeline 40% on SEC-involved.

   The pre-frozen v1.5 rule set (AAF-15) has a worst group of 86.3%, against 55.3% for the security-only policy. Its advantage holds unless SEC-involved incidents make up more than about 85% of the mix.

**Overall (exploratory):**
- Cross-domain arbitration showed its value in this sample as **robustness across incident types and correctness in genuine cross-domain conflicts**, not as superiority in every incident.
- That value belongs to the v1.5 rule set, and to v1.4 without R1. It does **not** belong to the registered primary v1.4 rule set: in every group with a clear result, v1.4 was no better than the security-only policy.
- These are post hoc, unregistered descriptions on a boundary-case sample. They can generate hypotheses for a registered study (for example Study 19). They cannot be reported as confirmation.

## 8. Independent verification

**How it was done.** A separate agent recomputed the key numbers from the raw measurement and decision files with its own code. It had only `DEFINITIONS.md` and the oracle specification; it had no access to `boundary17.py`, its output, `analyze17.py` or any result file. Its code and output are in `independent_check/`.

**It matches exactly on:**
- every group size: executions, designs and the eight profiles;
- every O1 count in §2 for the ten deciders it checked (AAF-14, AAF-15, Abl-noR1, D-Sec-14, BlockAnyCVE, D-SRE-14, Dominant, WSM-bonus, PL-B, B6-AD), across all five groups and the total;
- every §4 figure it checked for AAF-14, AAF-15, D-Sec-14 and Abl-noR1: unnecessary and missed rollbacks, security / reliability / cost left, feature kept, and total excess violations (56 / 23 / 27 / 19, the same as the means × 146);
- the per-application SEC-involved / NON-SEC counts for AAF-15 and D-Sec-14.

**Notes from the check:**
- **Design counts:** two designs (OB-26, SS-02) have their two executions in different groups. So group design counts add to 75, not 73. The bootstrap resamples designs within each group, so this does not affect the intervals.
- **Rule slip, disclosed by the agent:** while extracting `STATE_OF`, it briefly saw the neighbouring lines of `outcome_study/analyze.py` (the Studies 9–16 oracle function). It did not use them, and its script implements the stated Study 17 oracle.
- **No anomalies otherwise.** The duplicated (decider, case, run) keys it saw are error rows next to one completed row, as documented in the completeness report.
