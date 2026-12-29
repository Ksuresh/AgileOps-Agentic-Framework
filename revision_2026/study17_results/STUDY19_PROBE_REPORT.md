# Study 19 — deployment-only feasibility probe report (OpenTelemetry Demo)

*29 Dec 2026, 12:00 IST. Run 52451787500 (commit 9f50473, probe code db7210a). Deployment-only: no action-outcome comparison, no decider evaluation, no calibration. Earlier attempts: run 52443330874 (trivy install failure) and run 52445744612 (C3 crash on a rejected manifest); both are retained in the chronology.*

## 1. Verdict

**OVERALL: FAIL — on one criterion, C3 (NEW-service eligibility on the registered paths).** Every other criterion passed. Under the 09:11 and 09:33 IST decisions, this needs an author decision (§5) before anything else proceeds. Nothing was re-run.

| Criterion | Result | Key values |
|---|---|---|
| C1 runner capacity | **PASS** | all pods ready in 129 s; 30-min steady state; node memory peak 4,527 / 15,983 Mi (28.3%); no OOM or evictions; disk 50% |
| C2 storefront readiness (anchor `frontend`) | **PASS** | 3/3 warm-ups ready (2.1 s, 2.1 s, 0.1 s); healthy error 0.11%; p95 present |
| C3 NEW-service eligibility | **FAIL** | 0 of 3 candidates qualify on the registered paths (§3) |
| C4 release tags (frontend) | **PASS** | 12 working older tags (3.1.0 … 1.11.1) |
| C5 CVE variation (frontend; recorded) | trivy scans **OK** | V1 candidate 3.1.0 (4 critical / 81 high-medium vs stable 3.2.0: 0 / 18); no N candidate → the registered low-risk→stable fallback would apply |
| C6 measurement fields (frontend) | **PASS** | all fields present, p95 present, feature marker detected |
| C7 five actions (frontend) | **PASS** | snapshot, none, rollback, patch, mitigate and scale all rolled out and became ready (warm-ups 0.2–24.8 s), fields complete |
| C8 case time (frontend) | **PASS** | 7.5 min per case (target ≤ 25) |
| C9 telemetry (recorded only) | not available | collector not deployed in the component profile; not a criterion |

## 2. Pinned configuration (recorded)

- **Chart:** opentelemetry-demo 0.43.1; demo images 3.2.0.
- **Component profile:** load-generator, opensearch, grafana, jaeger and prometheus disabled (`values.yaml` and `helm_release.yaml` committed).
- **Tools:** trivy 0.56.2; Helm v3.22.2; kind v0.24.0.
- **Vulnerability DB:** schema v2, updated 2026-12-29 01:15:59 UTC (Study 17 DB cache).
- **Runner:** GitHub Actions image 20261214.36.1, 4 vCPU, 15,983 Mi memory.
- **Adaptation A1 (approved 10:20 IST):** on (`A1_memory_request_from_limit: true`). The C3 rejection seen in the previous run did not recur: all stable and crash applies were accepted.
- **Image digests:** `image_digests.txt` lists 55 images, but the runtime listing **truncates digests to 13 characters**. Full `sha256` digests must be recorded before final registration. This is a probe-output gap, not a feasibility result.

## 3. C3: every candidate's eligibility record

**Qualification rule (registered):** stable page error ≤ 1% and crash-variant page error > 1% on the registered path.

| Candidate | Registered path | Stable error | Crash error (registered path) | Qualifies | API route (diagnostic only) | API stable | API crash |
|---|---|---|---|---|---|---|---|
| cart | `/cart` | 0.03% | **0.01%** | **no** | `/api/cart?sessionId=…&currencyCode=USD` | 0.13% | **100%** |
| product-catalog (product `0PUK6V6EV0`, lexicographically smallest of 10) | `/product/0PUK6V6EV0` | 0.01% | **0.01%** | **no** | `/api/products?currencyCode=USD` | 0.02% | **100%** |
| currency | `/` | 0.01% | **0.03%** | **no** | `/api/currency` | 0.20% | **100%** |

For all three, the stable rollouts were accepted and served correctly. The crash variant did not become ready, as intended for a crash fault.

**Interpretation (factual).** The OpenTelemetry Demo storefront is a Next.js application. Its pages are served without calling the backend services; the browser fetches backend data afterwards through `/api/*` routes. A crashed backend therefore leaves the registered page paths fully healthy (crash error ≤ 0.03%). The same crash takes the corresponding API route to 100% errors, and in the stable state those routes are healthy (≤ 0.2%).

So the services are exercisable, but not through the registered page paths. This is the concern raised at 10:19 IST. It is a property of the application's architecture, not a probe-code defect. Online Boutique (Study 17), by contrast, renders pages on the server, so its page paths do exercise the backends.

## 4. What was not done

There was no action-outcome comparison, decider evaluation, calibration, NEW-service selection, case-grid draw or registration. The API-route numbers are diagnostic and were not used for qualification.

## 5. Decision needed (author)

**Option A — amend the eligibility paths to the API routes (keep OTel Demo as primary).**
- This would be a dated pre-calibration amendment: the NEW-service path becomes the storefront API route the browser calls for that service. The anchor `frontend` page and every other registered element stay unchanged. It is decided before any outcome data, on architectural grounds.
- It requires a short deployment-only re-probe of C3 and of C6–C8 for the NEW service on its API path (fields, p95, case time). Those were verified only for the anchor so far.
- **Caveat to disclose:** the measured HTTP path for the NEW service would be an API route rather than a page, unlike Study 17.

**Option B — switch to the TrainTicket fallback (approved mapping, 300 s warm-up, 600 s rollout timeout).**
- It needs its own deployment-only probe and a check that its approved paths exercise the backends.
- It is heavier on the runner and takes longer.

**My assessment:** A preserves the primary application, which passed every other criterion, and the reason for the change is architectural and outcome-blind. B avoids any change to the registered path definition. Either way, full image digests are recorded before registration.

Nothing will be run until you decide.
