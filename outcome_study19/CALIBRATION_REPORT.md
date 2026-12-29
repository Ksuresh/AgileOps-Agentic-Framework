# Study 19 — calibration and validity report (OpenTelemetry Demo)

*29 Dec 2026, 14:20 IST. Calibration run 52474356250 (commit a313895), using the frozen `calibrate17.py` through `calibrate19.py`. Registration: Zenodo v1.5, DOI 10.5281/zenodo.25744560. No action outcome was measured, and no decider was run or compared.*

## 1. Summary

Calibration completed under the registered rules. Every registered quantity has a value.

**However, there is one validity concern for the ANCHOR service (frontend `/`), and it needs an author decision before outcome measurement (§6).**
- The storefront page's healthy p95 latency (≈ 0.86–2.0 s) is close to the frozen HTTP instrument's 2.0 s request timeout.
- One of the three healthy calibration measurements had 10.5% errors (timeouts).
- So the calibrated reliability threshold (1,807 ms) sits just below the instrument ceiling, and the healthy state does not reliably stay within the 1% error criterion.

The NEW service (cart, API route) calibrated cleanly.

## 2. Services (registered rule, re-applied at calibration)

| Candidate (registered order) | Path (S19-A2) | Stable error | Crash error | Qualifies |
|---|---|---|---|---|
| **cart** | `/api/cart?sessionId=…&currencyCode=USD` | 0.00% | 100% | **yes → NEW** |
| product-catalog | `/api/products/0PUK6V6EV0?currencyCode=USD` | 0.00% | 100% | yes |
| currency | `/api/currency` | 0.04% | 100% | yes |

NEW is **cart** (the first qualifying candidate), confirming the probe. ANCHOR is **frontend `/`**. All three candidates qualify on their API routes, which confirms the S19-A2 rationale.

## 3. Calibrated values

| | cart (NEW) | frontend (ANCHOR) |
|---|---|---|
| Healthy p95, three 45 s measurements | 107.9, 106.1, 41.5 ms | **2,002.1**, 903.6, 858.5 ms |
| Healthy error, same measurements | 0.00, 0.03, 0.15% | **10.50**, 0.65, 0.15% |
| Reliability threshold (2 × median p95) | **212.3 ms** | **1,807.3 ms** |
| Degradation level (first CPU limit that violates) | **50m** (p95 803 ms, error 0.05%: violates through latency) | **50m** (p95 2,003 ms, error 78.6%: violates) |
| Stable image (critical / high-medium) | 3.2.0-cart (0 / 7) | 3.2.0-frontend (0 / 18) |
| V1 (vulnerable) | **2.2.0-cart** (1 critical; rolls out and serves) | **3.1.0-frontend** (4 critical; rolls out and serves) |
| N (low-risk) | **3.1.0-cart** (0 / 39; rolls out and serves) | **none** (every older tag has more criticals than stable) → registered rule: low-risk modifier dropped, stable image used |
| Crash check | rollout fails as intended; error 100%; 6 restarts | rollout fails as intended; error 100%; 6 restarts |

V1 and N match the probe for both services. The frontend N fallback is the registered rule; it is the same situation as the probe's C5 record.

## 4. Comparison with the Study 17 calibrations (meaning only; no outcomes)

| Application | Service (path) | Healthy p95 (ms) | Threshold (ms) | Degradation level |
|---|---|---|---|---|
| Online Boutique (17a) | cartservice (`/`) | 263 / 221 / 257 | 514 | 50m |
| Online Boutique (17a) | frontend (`/`) | 231 / 239 / 221 | 463 | 50m |
| Sock Shop (17b) | catalogue (`/catalogue`, JSON) | 102 / 94 / 95 | 190 | 30m |
| Sock Shop (17b) | front-end (`/catalogue`, JSON) | 191 / 176 / 186 | 372 | 50m |
| **OTel Demo (19)** | **cart (`/api/cart`, JSON)** | 108 / 106 / 41 | **212** | 50m |
| **OTel Demo (19)** | **frontend (`/`, page)** | **2,002 / 904 / 858** | **1,807** | 50m |

- **NEW service:** cart on its API route behaves like Sock Shop's JSON endpoint: a threshold of a few hundred ms, and a clean violation at the largest CPU level. Its meaning is comparable with Study 17.
- **ANCHOR service:** the frontend page is 4–9 times slower than any Study 17 storefront (Next.js server rendering on the 4-vCPU runner at the registered load of 20 concurrent clients). In Study 17, every healthy calibration measurement had at most 0.03% errors.

## 5. Reproducibility record

- **Chart and images:** 0.43.1, demo images 3.2.0. Component profile, tools and runner as in the feasibility report. Digests are in `outcome_study19/ci_logs/image_digests_calibrate_52474356250.json` and `pod_image_ids_calibrate_52474356250.txt`.
- **Vulnerability DB (S19-A3):** verified as the probe's DB (UpdatedAt 2026-12-29T01:15:59Z). Archived as GitHub release asset `trivy-db-study19-20261229/trivy-db-study19.tar.gz` (156.7 MB).
  - `trivy.db` SHA256 `2c50f32a0ac7d444949736ee11d881ba83fa18b6b4119ff011a73ad65157e07e`
  - `metadata.json` SHA256 `6588ee7cded72936f34aee943eba8d7c73346e409009d2c75a53b8736e1bbfc7`
  - archive SHA256 `470b65e13c4ec3b1f92478e2bb05dd2a5643dddbdb5f5b6b963c865937d2cbd2`
  - The archive still needs to be deposited on Zenodo.
- **Adaptations in force:** A1, S19-A2, S19-A3.

## 6. Validity considerations before outcome measurement (author decision)

1. **ANCHOR frontend latency near the instrument ceiling.** The frozen HTTP client counts a request that takes longer than 2.0 s as an error. The frontend's healthy p95 is ≈ 0.86–0.90 s in two of three measurements and reached the 2.0 s ceiling in the first, with 10.5% errors.
   - The threshold (1,807 ms) is within 10% of that ceiling. A p95 violation and an error-rate violation are therefore nearly the same event.
   - Healthy ANCHOR releases may intermittently register a reliability violation (errors > 1%). That would add oracle noise and could threaten the registered validity rules (80% replicate agreement; at most 10% infrastructure failures).
   - It is not yet known whether the first measurement was a one-off warm-up effect or recurs.
2. **The frozen B5 rule set's absolute 500 ms canary bound.** The healthy frontend page (≈ 860–900 ms) already exceeds it. Under B5, every ANCHOR release would look like a bad canary regardless of its content. This is a property of the frozen comparator meeting this application. It is reported, not changed. For cart (threshold 212 ms) the bound behaves as it did for Sock Shop.
3. **The frontend N fallback** (low-risk modifier dropped) is the registered rule. The low-risk cases of the ANCHOR slot then use the stable image, as recorded.
4. **No issues for the NEW service:** clean thresholds, a clean degradation, V1 and N both available.

**Options:**
- **(A) Proceed as registered.** Measure, apply the validity rules as written, and report the ANCHOR limitation and the B5 interaction. Risk: replicate agreement for ANCHOR cases may fail validity rule 6a.
- **(B) First, run a short deployment-only stability check of the healthy ANCHOR state.** For example, ten 45 s healthy measurements of frontend `/` with the frozen instrument and settings, to estimate how often the healthy state exceeds 1% errors. It is outcome-blind, costs nothing and takes about 30 minutes.
  - It changes nothing registered. Any later change (load, timeout, ANCHOR path) would be a separate pre-measurement amendment needing your approval.
  - Under the registered rules, the TrainTicket fallback is application-level and is not triggered by this.
- **(C) Treat the ANCHOR page instability as a reason to amend before measurement** (for example, the ANCHOR path or load). That changes a registered element; not recommended without (B)'s evidence.

**My suggestion is (B), then decide between (A) and an amendment on its evidence.** No outcome measurement starts until you approve.
