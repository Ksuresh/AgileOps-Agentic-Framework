# Study 17 — final completeness report (counts only, blind)

Date: 29 Dec 2026, about 05:55 IST. Repo head at report time: 5687b44 (branch text-evidence-pilot).
Revision 2 (29 Dec): Section 1 corrected for 17a's retry rounds (round 2 added no valid decision).
Status: both apps meet the 28 Dec stopping-criterion amendment. **Not unblinded.** This report has no accuracy, oracle-agreement or hypothesis data.

## 1. Stopping status

| App | Final run | How it ended | Valid decisions |
|---|---|---|---|
| 17a Online Boutique | 52407464212 (retry round 2 of 2) | Stopped under the amendment: the maximum of two retry rounds was used. Round 1 added 1 valid decision; round 2 added none | 2,951 / 2,952 |
| 17b Sock Shop | 52383025489 (retry round 2 of 2) | Complete | 2,952 / 2,952 |

Retry rounds under the amendment (identical settings, all arms):
- **17a:** round 1 (run 52398139418) went from 2,950 to 2,951; round 2 (run 52407464212) stayed at 2,951.
- **17b:** round 1 (run 52372741406) went from 2,950 to 2,951; round 2 (run 52383025489) went to 2,952.

## 2. Validity checks

| Check | 17a | 17b |
|---|---|---|
| C1 expected keys | 2,952 | 2,952 |
| C2 completed / missing / unexpected | 2,951 / 1 / 0 | 2,952 / 0 / 0 |
| C3 duplicated completed keys (D-5) | 0 | 0 |
| C4 unmapped completed rows (D-6) | 0 | 0 |
| C5 error rows preserved | 170 | 140 |
| C5 error keys never completed | 1 | 0 |
| C6 structurally invalid lines | 0 | 0 |
| C6 smoke files | 0 | 0 |
| C7 env files / inconsistent | 24 / 0 | 24 / 0 |
| C8 deterministic rows file present | yes | yes |
| Shard save failures, final round | 0 of 24 | 0 of 24 |

## 3. Completed decisions per arm (of 492 each)

| Arm | 17a | 17b |
|---|---|---|
| AAF-14 | 492 | 492 |
| AAF-15 | 492 | 492 |
| B5-AD | 492 | 492 |
| B5-ADR | 492 | 492 |
| B6-AD | **491** | 492 |
| B6-14E-AD | 492 | 492 |

## 4. Failures, operational finding (amendment items 4 and 7)

Columns per app: failed attempts (error rows), then decisions that failed at least once / recovered / still failing.

| Arm | 17a attempts | 17a failed / recovered / still failing | 17b attempts | 17b failed / recovered / still failing |
|---|---|---|---|---|
| AAF-14 | 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| AAF-15 | 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| B5-AD | 0 | 0 / 0 / 0 | 0 | 0 / 0 / 0 |
| B5-ADR | 22 | 19 / 19 / 0 | 14 | 13 / 13 / 0 |
| B6-AD | 100 | 61 / 60 / **1** | 89 | 65 / 65 / 0 |
| B6-14E-AD | 48 | 38 / 38 / 0 | 37 | 36 / 36 / 0 |
| **Total** | 170 | 118 / 117 / 1 | 140 | 114 / 114 / 0 |

- **Persistent failure (17a):** one B6-AD decision, replicate run 1, 10 failed attempts across rounds.
- **Error message:** "RuntimeError: model call failed: ['ValueError']", recorded as given. Per amendment item 8, no cause (reasoning, parsing or infrastructure) is attributed without evidence.
- **Arms affected:** every failure is in the three baseline arms (B5-ADR, B6-AD, B6-14E-AD). The AAF and B5-AD arms had none, in both apps. This is a count only; it implies nothing about decision quality.

## 5. Coverage effect for the analysis (amendment item 6)

- **S4, decider–variant pairs with no completed run:** 0 for every arm in both apps. No pair is dropped from the primary analysis.
- **The one persistent failure** leaves one 17a B6-AD decider–variant pair with 2 of its 3 replicate runs completed.
  - **Primary analysis** (frozen: majority of completed runs) uses those 2 runs.
  - **Failures-as-escalation sensitivity analysis** scores the missing run as escalation.
  - Both are to be reported side by side, stating that the coverage difference is this single run.
- Frozen scoring is unchanged.

## 6. What happens next

- **The author's authorisation to unblind** is required before any scoring, analysis or independent-scorer comparison.
- **After authorisation:**
  1. the frozen analysis (analyze17) for both apps;
  2. the independent scorer comparison;
  3. primary and sensitivity analyses side by side;
  4. all findings reported, including negative and non-significant ones.
