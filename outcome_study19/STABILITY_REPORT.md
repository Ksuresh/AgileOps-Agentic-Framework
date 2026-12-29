# Study 19 — healthy-state frontend stability check: report

*29 Dec 2026, 15:20 IST. Run 52486342572 (commit a6d7654). Criteria fixed beforehand in `outcome_study19/STABILITY_CHECK_CRITERIA.md`. This is an operational diagnostic: ten measurements are a useful indication, not definitive proof of long-term behaviour, and the registered Study 19 validity criteria still apply in full during Study 19. The original calibration (run 52474356250) is retained unchanged. No action outcome was measured and no decider was run.*

## 1. Result in one line

**6 of 10 healthy measurements exceed both registered thresholds.** That is 2 of 2 first-after-apply measurements and **4 of 8 sustained** measurements. Under the pre-committed table this is **sustained instability of the healthy ANCHOR state**, and the recommendation is a justified pre-measurement amendment for author decision (§5).

## 2. Measurements

Frontend `/`, stable release 3.2.0, frozen testbed, load 20, 45 s each, 2.0 s timeout.

| # | Block | First after apply | p95 (ms) | Error % | Requests | Failures | Timeouts | Frontend CPU (m) | Node CPU / memory | Exceeds 1% | Exceeds 1,807.3 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | yes | 2,002.3 | 16.55 | 1,740 | 288 | 288 | 199 | 15% / 25% | **yes** | **yes** |
| 2 | 1 | | 2,002.2 | 14.27 | 1,976 | 282 | 282 | 200 | 14% / 25% | **yes** | **yes** |
| 3 | 1 | | 2,002.1 | 9.04 | 1,924 | 174 | 174 | 194 | 15% / 25% | **yes** | **yes** |
| 4 | 1 | | 2,002.3 | 9.96 | 1,677 | 167 | 166 | 199 | 16% / 25% | **yes** | **yes** |
| 5 | 1 | | 2,002.0 | 7.39 | 1,800 | 133 | 132 | 199 | 15% / 25% | **yes** | **yes** |
| 6 | 2 | yes | 2,002.5 | 22.89 | 1,507 | 345 | 345 | 198 | 15% / 25% | **yes** | **yes** |
| 7 | 2 | | 1,093.4 | 0.51 | 1,945 | 10 | 9 | 200 | 14% / 25% | no | no |
| 8 | 2 | | 989.0 | 0.09 | 2,137 | 2 | 0 | 196 | 14% / 26% | no | no |
| 9 | 2 | | 904.1 | 0.04 | 2,339 | 1 | 0 | 197 | 14% / 26% | no | no |
| 10 | 2 | | 931.4 | 0.09 | 2,304 | 2 | 0 | 199 | 13% / 26% | no | no |

- **Applies:** both stable rollouts succeeded; warm-up ready in 0.6 s and 1.0 s.
- **Anomalies:** no pod not running, no OOM or eviction, and no frontend restart. One warning event: the readiness probe of `otel-collector-agent` (not on the request path) returned 503 once.

## 3. Counts and diagnostics

- **Exceed error threshold:** 6 / 10. **Exceed latency threshold:** 6 / 10. The two always co-occur (6 / 6).
- **By position:** first-after-apply 2 / 2; sustained 4 / 8. All four sustained exceedances are in block 1, and none is in block 2.
- **Median p95:** 2,002 ms, which is above the 1,807.3 ms threshold. When p95 sits at 2,002 ms it equals the instrument's 2.0 s timeout; the true tail is censored.
- **Timeouts:** 1,396 of 1,404 failures (99.4%). The errors are almost all requests that exceeded the 2.0 s client timeout, not HTTP error responses.
- **Cause, from the recorded data:**
  - Frontend CPU use is pinned at about 200 m in every measurement. That equals the frozen testbed's normalised CPU limit for the measured service (request 100 m, limit 200 m; `testbed.save_base`, the same for every Study 17 service).
  - The node is only about 15% busy, so the runner is not the constraint.
  - The Next.js storefront renders each page on the server, so at 20 concurrent clients it saturates a 200 m CPU limit. Online Boutique's Go storefront served the same load at that limit with p95 ≈ 230 ms.
  - When the page cache or JIT has warmed up (block 2 after measurement 6), p95 falls to about 0.9–1.1 s with errors below 1%. In block 1 that did not happen within about 5 minutes.
- **Calibration consistency:** the calibration's three healthy measurements (2,002 / 904 / 858 ms; 10.5 / 0.65 / 0.15%) show the same pattern: one saturated measurement followed by recovery.

## 4. Interpretation (pre-committed table)

- Sustained measurements exceeding: **4 of 8** (≥ 2). → **"Sustained instability of the healthy ANCHOR state on this runner."** → recommend a justified pre-measurement amendment, for author decision.
- First-after-apply exceeding: 2 of 2. This also meets the "warm-up effect" row's amendment condition. It is the position every outcome measurement occupies.
- No infrastructure anomaly explains it: no OOM, no eviction, and the node is under low load.

**What it means for Study 19 as registered.** Under the frozen procedure, every ANCHOR outcome measurement is a first-after-apply measurement, and both of those in this check exceeded the thresholds. A healthy ANCHOR release would therefore often be scored with a reliability violation, independent of its content. That would undermine the meaning of the O1 oracle for half of the executions (the 42 ANCHOR executions), and it is likely to fail the registered replicate-agreement criterion. Proceeding unchanged is not recommended.

## 5. Recommendation: a justified pre-measurement amendment (candidate directions; nothing executed)

The constraint is the interaction between the frozen CPU normalisation (200 m limit), the registered load (20) and a server-rendered storefront page.

| Direction | What changes | Consistency with registered design | Concerns |
|---|---|---|---|
| **A. ANCHOR path → a storefront API route served by the frontend** (for example `/api/currency` or `/api/products?currencyCode=USD`) — *recommended* | The ANCHOR measurement path only, as S19-A2 did for NEW | Same rationale as S19-A2. Sock Shop (17b) measured its storefront anchor on its JSON endpoint `/catalogue`. CPU normalisation, load, perf levels, mitigation and all registered elements are unchanged | The route also depends on one backend, which is healthy in ANCHOR cases. It needs a deployment-only recalibration and a repeat stability check before measurement |
| B. Raise the frontend's normalised CPU limit | An application-specific resource adaptation | Changes the frozen normalisation | The registered `mitigate` action sets 200 m / 500 m. A higher baseline would neutralise mitigation for ANCHOR and change the meaning of that action. Not recommended |
| C. Lower the ANCHOR load | The registered load | Changes the case grid's load semantics | Not recommended |
| D. Proceed unchanged and report | Nothing | Fully registered | High risk to oracle meaning and to the validity criteria for the ANCHOR half |
| E. TrainTicket fallback | The application | Registered fallback, but only for application-level infeasibility | Not triggered by this |

**If you approve direction A:**
1. Write a dated amendment (S19-A5) choosing the route by a written rule before any new measurement. Proposed rule: the first storefront API route in the S19-A2 list that is served by the frontend and whose healthy check passes; that is `/api/currency`, which depends only on currency.
2. Recalibrate under the frozen rules, deployment-only. The original calibration is kept.
3. Repeat this stability check with the same pre-committed criteria.
4. Report again before any outcome measurement.

The NEW (cart) calibration is unaffected.

## 6. Limitation (fixed, whatever the decision)

The frozen B5 comparator's absolute 500 ms canary bound is below the healthy frontend page latency (≈ 0.9–2.0 s). It is not changed. It is reported as a limitation of B5 when it meets this application, and it would apply less severely under direction A.

## 7. Files

- `outcome_study19/stability/stability_52486342572.json`, with every measurement and infrastructure snapshot.
- `stability_log_52486342572.txt`, digests and runner metadata.
- The restored trivy DB matched the archived SHA256 (S19-A3 restore path verified).
