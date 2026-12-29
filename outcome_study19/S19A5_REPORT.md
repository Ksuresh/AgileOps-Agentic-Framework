# Study 19 — Amendment S19-A5: revised ANCHOR calibration and stability report

*29 Dec 2026, 17:55 IST.*
- *Recalibration: run 52503776951.*
- *Stability check: run 52510674498.*
- *Rule fixed beforehand in `outcome_study19/PROTOCOL.md` (S19-A5, commit feb8361).*
- *Criteria fixed beforehand in `STABILITY_CHECK_CRITERIA.md`.*

*The original calibration (run 52474356250), the first stability check (run 52486342572) and their reports are retained unchanged. No action outcome was measured and no decider was run.*

**Caveat (author, 14:30 IST).** Ten measurements are a useful diagnostic, not definitive proof of long-term stability. The registered Study 19 validity criteria (Amendment 20 definition; 80% replicate agreement; at most 10% infrastructure failures) apply in full during Study 19.

## 1. Verdict

**The S19-A5 ANCHOR route meets every predefined check.**
- **Selection and verification:** `/api/currency` passed eligibility V1–V2 and verification V3–V5.
- **Stability:** 0 of 10 healthy measurements exceeded either registered threshold, both first-after-apply and sustained.
- **Pre-committed table:** "E = 0 → proceed unchanged".

## 2. Recalibration (run 52503776951)

| Item | Result |
|---|---|
| Route selected (first candidate in the fixed order) | `/api/currency` (`/api/products?currencyCode=USD` not evaluated, per the rule) |
| V1: stable rolls out, serves, error ≤ 1% | pass (error 0.02%) |
| V2: frontend crash → error > 1% (route exercises the frontend) | pass (100%) |
| V3: the registered CPU search finds a violating level | pass (50m: p95 2,003 ms, error 58.5%) |
| V4: cache headers | no `Cache-Control`, `Age` or `X-Cache`. An `ETag` is present (application-generated; a crash is not masked, per V2). Served via envoy (frontend-proxy) |
| V5: dependency `currency` healthy before and after | pass (Ready, 0 restarts, unchanged) |
| Healthy p95 (three 45 s measurements) | 509.5, 506.8, 496.2 ms; errors 0, 0, 0% |
| ANCHOR reliability threshold (2 × median p95) | **1,013.6 ms** |
| Degradation level | **50m** |
| Crash check | rollout fails as intended; error 100%; 6 restarts |
| Frontend V1 / N images (same procedure; path-independent) | V1 `3.1.0-frontend`, N none (low-risk modifier dropped, as registered): **unchanged** from run 52474356250 |

- **Cart (NEW):** unchanged from run 52474356250 (threshold 212.3 ms, degradation 50m, V1 2.2.0, N 3.1.0).
- **Effective calibration:** `outcome_study19/calibration/calibration_effective.json` combines the original cart entries with the S19-A5 ANCHOR entries. The original `calibration.json` is not modified.

## 3. Stability check (run 52510674498): `/api/currency`, threshold 1,013.6 ms

| # | Block | First after apply | p95 (ms) | Error % | Requests | Failures | Timeouts | Frontend CPU (m) | Node CPU / memory | Exceeds 1% | Exceeds 1,013.6 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 496.6 | 0.00 | 5,538 | 0 | 0 | 181 | 16% / 25% | no | no |
| 2 | 1 | | 572.7 | 0.00 | 5,496 | 0 | 0 | 199 | 16% / 25% | no | no |
| 3 | 1 | | 502.0 | 0.00 | 5,564 | 0 | 0 | 198 | 15% / 25% | no | no |
| 4 | 1 | | 520.9 | 0.02 | 5,768 | 1 | 0 | 196 | 16% / 26% | no | no |
| 5 | 1 | | 592.1 | 0.00 | 5,761 | 0 | 0 | 197 | 17% / 25% | no | no |
| 6 | 2 | yes | 594.2 | 0.00 | 4,831 | 0 | 0 | 182 | 16% / 26% | no | no |
| 7 | 2 | | 594.8 | 0.02 | 5,158 | 1 | 0 | 199 | 17% / 25% | no | no |
| 8 | 2 | | 566.0 | 0.00 | 5,404 | 0 | 0 | 198 | 16% / 26% | no | no |
| 9 | 2 | | 603.8 | 0.02 | 4,978 | 1 | 0 | 198 | 16% / 26% | no | no |
| 10 | 2 | | 600.0 | 0.00 | 5,588 | 0 | 0 | 196 | 17% / 26% | no | no |

**Counts and diagnostics:**
- Exceeding either threshold: **0 / 10**. First-after-apply **0 / 2**; sustained **0 / 8**.
- Failures 3 in total (≤ 0.02% per measurement), 0 timeouts.
- Median p95 592 ms, about 42% below the 1,013.6 ms threshold. The largest p95 (604 ms) is 40% below it.
- Both applies became ready within 0.2 s. No pod was down, and there was no OOM, eviction or warning event on the application.

**Observation, reported:** the frontend still uses about 200 m CPU, its normalised limit, during load. The API route serves within the threshold under that limit, unlike the page. The stability-check p95s (497–604 ms) are somewhat higher than the three calibration measurements (496–510 ms). They remain well within the calibrated threshold.

## 4. Interpretation (pre-committed table)

**E = 0 → "Healthy state stable"**, so the recommendation is to proceed unchanged. No warm-up effect and no sustained instability were observed, and there were no infrastructure anomalies.

## 5. Recommendation

**Proceed to Study 19 outcome measurement without further modification**, under the registered protocol with A1, S19-A2, S19-A3 and S19-A5. This is subject to your explicit approval.

**What measurement would use:**
- ANCHOR `frontend` on `/api/currency` (threshold 1,013.6 ms, degradation 50m) and NEW `cart` on `/api/cart` (threshold 212.3 ms, degradation 50m);
- the frozen grid of 42 designs and 84 executions, the registered workload and CPU normalisation;
- the archived trivy DB, restored and verified by SHA256;
- the registered validity rules applied in full.

Infrastructure-wise it would reuse the Study 17 measurement workflow pattern, as a Study 19 copy using calibration_effective.json. I'd submit that workflow for a pre-run check (mock validation, guard) before triggering. The run itself starts only after your approval.

## 6. Limitations carried into the manuscript

1. **B5 comparator.** The fixed 500 ms canary bound is unchanged. The healthy ANCHOR p95 on `/api/currency` was 496–604 ms across the 13 calibration and stability measurements, which is close to and mostly above the bound. B5's verdicts on ANCHOR releases may therefore be sensitive to small latency variation. These measurements do not establish how often healthy releases would be misclassified (author, 17:12 IST). This is reported as a limitation of the frozen comparator meeting this application, and the comparator is not modified.
2. **API-level measurement.** Both Study 19 services are measured on storefront API routes. This does not capture complete user-facing page performance (server-side rendering, page assets). Study 17's Online Boutique measured rendered pages; Sock Shop measured a JSON endpoint.
3. **Page-path finding retained.** Under the frozen 200 m CPU normalisation and the registered load, the server-rendered storefront page was unstable (run 52486342572; 6/10 healthy measurements over threshold). This is reported as an application and testbed interaction.
4. **Shared lineage** with Online Boutique (disclosed in PROTOCOL.md) and **adaptations A1, S19-A2 and S19-A5.**

## 7. Files

- `outcome_study19/calibration/calibration_s19a5.json`, `calibration_effective.json`
- `outcome_study19/stability_s19a5/stability_52510674498.json`
- `outcome_study19/a5_logs/` (logs, digests, runner, DB check)
