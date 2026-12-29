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

---

## Rev 2 — final feasibility result under Amendment S19-A2 (29 Dec 2026, 12:45 IST)

*Run 52464621840 (commit 0d54a46; probe code a5992a5). This is the limited deployment-only re-probe approved at 11:56 IST. Nothing above is edited; sections 1–5 record run 52451787500.*

### R2.1 Verdict

**OVERALL: PASS.** The OpenTelemetry Demo is feasible as the primary Study 19 application under adaptation A1 and amendment S19-A2.

| Criterion | Result | Key values |
|---|---|---|
| C1 runner capacity (10-min sanity steady state) | **PASS** | all pods ready in 135 s; memory peak 4,430 / 15,983 Mi (27.7%); no OOM or evictions; disk 50% |
| C2 storefront readiness (anchor `frontend`, `/`) | **PASS** | 3/3 warm-ups ready (0.1 s, 0.1 s, 2.1 s); healthy error 0.22%; p95 present |
| C3 NEW-service eligibility (API routes) | **PASS** | **cart** qualifies; it is the first in the registered order |
| C4 release tags (cart) | **PASS** | 12 working older tags (3.1.0 … 1.11.1) |
| C5 CVE variation (cart) | **PASS**, no fallback needed | V1 = `demo:2.2.0-cart`; N = `demo:3.1.0-cart` (§R2.3) |
| C6 measurement fields (cart) | **PASS** | complete, p95 present, feature marker detected |
| C7 five actions (cart) | **PASS** | snapshot, none, rollback, patch, mitigate and scale all rolled out and became ready (warm-ups 0.2–7.8 s), fields complete |
| C8 case time (cart) | **PASS** | 7.6 min per case (target ≤ 25) |
| Anchor C4–C8 (frontend) | **PASS**, from run 52451787500 (§1) | 12 tags; V1 3.1.0, N none (low-risk→stable fallback); C6/C7 pass; 7.5 min per case |
| C9 telemetry (recorded only) | not available | collector not in the component profile |

### R2.2 C3 record (registered order cart → product-catalog → currency)

| Candidate | Amended path | Stable error | Crash error | Qualifies |
|---|---|---|---|---|
| **cart** | `/api/cart?sessionId=00000000-0000-0000-0000-000000000000&currencyCode=USD` | 0.02% | **100%** | **yes → selected** |
| product-catalog | `/api/products/<smallest id>?currencyCode=USD` | not evaluated | — | — |
| currency | `/api/currency` | not evaluated | — | — |

The registered rule selects the first qualifying candidate, so the later candidates were not evaluated in this run. Their page-path records from run 52451787500 (§3) are retained.

### R2.3 C5 for the NEW service (cart)

- **Stable image:** `demo:3.2.0-cart`, with 0 critical and 7 high/medium findings.
- **V1** (newest older tag with at least one more critical CVE than stable, rolls out and serves): **2.2.0**, with 1 critical and 39 high/medium.
- **N** (newest tag with no more criticals than stable, more high/medium findings, rolls out and serves): **3.1.0**, with 0 critical and 39 high/medium.
- No fallback is needed.

All tags scanned:

| Tag | 3.1.0 | 3.0.0 | 2.2.0 | 2.1.3 | 2.1.2 | 2.1.1 | 2.1.0 | 2.0.2 | 2.0.1 | 2.0.0 | 1.12.0 | 1.11.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| critical / high-medium | 0 / 39 | 0 / 64 | 1 / 39 | 1 / 16 | 1 / 16 | 1 / 16 | 1 / 16 | 1 / 16 | 1 / 16 | 1 / 16 | 1 / 18 | 1 / 19 |

**The final case-grid images will be fixed at registration from these probe results.** Calibration re-establishes them under the frozen calibration rules.

### R2.4 Reproducibility record

- **Chart and images:** opentelemetry-demo **0.43.1**; demo images **3.2.0**.
- **Component profile:** load-generator, opensearch, grafana, jaeger and prometheus disabled (`values.yaml`, `helm_release.yaml`).
- **Tools:** trivy 0.56.2; Helm v3.22.2; kind v0.24.0.
- **Vulnerability DB:** schema v2, updated 2026-12-29 01:15:59 UTC (cached).
- **Runner:** GitHub Actions image 20261214.36.1, 4 vCPU, 15,983 Mi memory.
- **Adaptations:** A1 on; S19-A2 path mode `api`.
- **Full image digests:** 48 of the 54 images on the node have full `sha256` repo digests. The other 6 are kind-internal images (kindnetd, local-path, pause, and similar) with no registry digest.
  - Raw files: `study19/probe/image_digests_full_52464621840.json` (container runtime) and `pod_image_ids_52464621840.txt` (running pods' imageIDs).

| Image (tag) | Digest |
|---|---|
| `docker.io/kindest/kindnetd:v20240813-c6f155d6` | `(no repo digest)` |
| `docker.io/kindest/local-path-helper:v20230510-486859a6` | `(no repo digest)` |
| `docker.io/kindest/local-path-provisioner:v20240813-c6f155d6` | `(no repo digest)` |
| `docker.io/library/busybox:latest` | `sha256:850f8d5ddea5167d5818f023fbbf809d9dcffc9d3c844e597e26b27b401ab7d5` |
| `docker.io/library/postgres:19.0` | `sha256:a3b48114862b375a73475637947e96ac529f8833eb805f85e9b3c7257e5f03e8` |
| `docker.io/otel/opentelemetry-collector-contrib:0.166.0` | `sha256:3e18fe04181de50bdd72e23ad4a4d6214b54351e63d496f1c58127cc4541ad7f` |
| `ghcr.io/open-feature/flagd:v0.19.0` | `sha256:ff8a3331927805db001af431d27580a404e3dbcdcc1b94426984c46f7564d808` |
| `ghcr.io/open-telemetry/demo:1.11.1-cartservice` | `sha256:b4ff68be3ef54dfe365cfdab71f35332933f1f27121ef3a839299ad53c92a836` |
| `ghcr.io/open-telemetry/demo:1.12.0-cartservice` | `sha256:89730afa0b5d7f48de4db32b038b5228ce77a8914fe6156f09b944efb0bacf45` |
| `ghcr.io/open-telemetry/demo:2.0.0-cart` | `sha256:23e4bcceaa9e88e02da0f626f27fdcf81649135b8aa2b96f1627bb6a7ca1d774` |
| `ghcr.io/open-telemetry/demo:2.0.1-cart` | `sha256:5351330345750d3199b745912c26fe2483abe7fd7a9d0f34c14b64987eba2915` |
| `ghcr.io/open-telemetry/demo:2.0.2-cart` | `sha256:2ec7601655cbe5d295d0e5bd85f5b8acaf3b0f2651f8ea33ba1150edbf6000bf` |
| `ghcr.io/open-telemetry/demo:2.1.0-cart` | `sha256:59ed7c0605b5de71ec4759a91cf27fb771003e7eb8ead9ca814553536a13bf81` |
| `ghcr.io/open-telemetry/demo:2.1.1-cart` | `sha256:970528cb1daf21640f1f83d2b7cabf2a6adc348d426ce79908740eb20b998411` |
| `ghcr.io/open-telemetry/demo:2.1.2-cart` | `sha256:8f30e6896d81f30dc6494f70fefa923c0e2c1a2cc8373f5a0815430312c1c239` |
| `ghcr.io/open-telemetry/demo:2.1.3-cart` | `sha256:84ce75e56697c94a8ab00258b68babc06c042ae6f1e98c061f52f0c748d0cdd5` |
| `ghcr.io/open-telemetry/demo:2.2.0-cart` | `sha256:1adaf3b33fbf4d42e5a1fa68fec1ea1b645d50471881179bd7be0a0ce2656706` |
| `ghcr.io/open-telemetry/demo:3.0.0-cart` | `sha256:3f89a444250a8a56050ba59756be3ca269af500bf44e33579e79ba9c74cab8c1` |
| `ghcr.io/open-telemetry/demo:3.1.0-cart` | `sha256:17c881cf29af5032e47d3dbd677afb132cbde66aad6355c7c2af8a6dbfc80581` |
| `ghcr.io/open-telemetry/demo:3.2.0-accounting` | `sha256:a853cfe16773ab003b2609e9bae271d8eaab7e7b6acfaf475c53d1e9638fc657` |
| `ghcr.io/open-telemetry/demo:3.2.0-ad` | `sha256:06ea9fcbcba6f680db0f962c595f75c656f31731dad3cbb6ffa3958e5ad2fbbb` |
| `ghcr.io/open-telemetry/demo:3.2.0-agent` | `sha256:fe0a8ed12a130582be4de482293f992171913eba891132056706699fcce42f23` |
| `ghcr.io/open-telemetry/demo:3.2.0-cart` | `sha256:fd0f2b03b800a60331f9295774dd0acc1117f919e6e59a815cefc328e97db427` |
| `ghcr.io/open-telemetry/demo:3.2.0-chatbot` | `sha256:8c926017206c614f9d13fd826ffee5d803ba848c6fb688bb01c1818df71b16fa` |
| `ghcr.io/open-telemetry/demo:3.2.0-checkout` | `sha256:550b198e49ed487d9442a1cf57a585ceffb76dbcffe075a6f6966e3dcaf0df76` |
| `ghcr.io/open-telemetry/demo:3.2.0-currency` | `sha256:66be56786de7c764f4665a26e3b6eea57ef749b071f552a6058e9f3091495461` |
| `ghcr.io/open-telemetry/demo:3.2.0-email` | `sha256:a596a0394a75b0cd84d9f1abe4836de5be5373be6251ce058523ddf023322ed2` |
| `ghcr.io/open-telemetry/demo:3.2.0-flagd-ui` | `sha256:d2708c4de65f03dfce09cd6473d099c3dfb4bed14f4ac2f00777f858b2272db6` |
| `ghcr.io/open-telemetry/demo:3.2.0-fraud-detection` | `sha256:a86a399df6d20210a534f5a651d8dd0170d8102d4b2d02c3722b0bd9c8ea287f` |
| `ghcr.io/open-telemetry/demo:3.2.0-frontend` | `sha256:29508011f8a62d6be328e1aa72fb70bb93a34289cdf26471544f22095a262bc7` |
| `ghcr.io/open-telemetry/demo:3.2.0-frontend-proxy` | `sha256:a150089726bfa88ff6b14566e1898ef8dda9a7736b3e9d12ebf9c2f490a2f825` |
| `ghcr.io/open-telemetry/demo:3.2.0-image-provider` | `sha256:c7233a2dac018730966d6d0f38a6b80d55584359682e91b457b41c3fc99a7cb6` |
| `ghcr.io/open-telemetry/demo:3.2.0-kafka` | `sha256:62a770e6de4d59bc89c914476b0718caa3c0f56ac97ad053c59451f06a7ad43b` |
| `ghcr.io/open-telemetry/demo:3.2.0-mcp` | `sha256:e8e7eace512254123aba6ae63e6a336897418f5f33aba27929c3f279baea26ff` |
| `ghcr.io/open-telemetry/demo:3.2.0-opamp-server` | `sha256:e0244ecd8725be56d7ff13ac4ba476f5687d337569c8ae814e4a1d9072e9fe0e` |
| `ghcr.io/open-telemetry/demo:3.2.0-payment` | `sha256:4f95db1976d48c90508fa4a71ec75bf04dfb626e85d556dc1876ed1e7e826ae1` |
| `ghcr.io/open-telemetry/demo:3.2.0-product-catalog` | `sha256:eefc00af201aa04edb195542db27f453f6ab0eba580ad61152fcba97aac2ba5f` |
| `ghcr.io/open-telemetry/demo:3.2.0-quote` | `sha256:decf6a14d4ed1599e3535b81159929a2e6db51be76be80920f234df569978013` |
| `ghcr.io/open-telemetry/demo:3.2.0-recommendation` | `sha256:16565ecb18cfcaa8a495db3686dc36ccbc3913fb982d26485e45d4db6cfed517` |
| `ghcr.io/open-telemetry/demo:3.2.0-shipping` | `sha256:e19136a4eef53187f67c1682001a102d9f48ae875abc76d9f67294ca1c644a7f` |
| `ghcr.io/open-telemetry/demo:3.2.0-telemetry-docs` | `sha256:28ec432c926f63a752fe8b76f4e0ca3cba31df3be9be215a6590a311d618c856` |
| `ghcr.io/valkey-io/valkey:9.2.1-alpine3.24` | `sha256:89a978dab433c98ba6dfcd06cb94a8adb57ccc465306d35e4e03bd3ce5083b66` |
| `registry.k8s.io/coredns/coredns:v1.11.1` | `(no repo digest)` |
| `registry.k8s.io/etcd:3.5.15-0` | `(no repo digest)` |
| `registry.k8s.io/kube-apiserver-amd64:v1.31.0` | `sha256:eb4760466bf0dea0ed0a6557780dfdfb8a26bfe22302a9c023c1a45fc315ee03` |
| `registry.k8s.io/kube-apiserver:v1.31.0` | `sha256:eb4760466bf0dea0ed0a6557780dfdfb8a26bfe22302a9c023c1a45fc315ee03` |
| `registry.k8s.io/kube-controller-manager-amd64:v1.31.0` | `sha256:881959dffed0c747196d62ab29e6d5fe1f750b709b9703db47565afa0b6acec0` |
| `registry.k8s.io/kube-controller-manager:v1.31.0` | `sha256:881959dffed0c747196d62ab29e6d5fe1f750b709b9703db47565afa0b6acec0` |
| `registry.k8s.io/kube-proxy-amd64:v1.31.0` | `sha256:fb36548b322947288048097367669a4c44acb7bcd0475659bfd788924efdc043` |
| `registry.k8s.io/kube-proxy:v1.31.0` | `sha256:fb36548b322947288048097367669a4c44acb7bcd0475659bfd788924efdc043` |
| `registry.k8s.io/kube-scheduler-amd64:v1.31.0` | `sha256:a4448b721006ab075a7142efcd329383db5b80a19c930f7fbf58cf6e2df1eb1b` |
| `registry.k8s.io/kube-scheduler:v1.31.0` | `sha256:a4448b721006ab075a7142efcd329383db5b80a19c930f7fbf58cf6e2df1eb1b` |
| `registry.k8s.io/metrics-server/metrics-server:v0.7.2` | `sha256:ffcb2bf004d6aa0a17d90e0247cf94f2865c8901dcab4427034c341951c239f9` |
| `registry.k8s.io/pause:3.10` | `(no repo digest)` |

### R2.5 Comparability with Study 17 (per S19-A2)

Measurement meaning is preserved:
- The same frozen instrument and fields measure HTTP error rate and p95 latency under the same fixed load, for requests that pass through the storefront server to the NEW service.
- Calibration thresholds are per service and path.
- Study 17's Sock Shop arm already measured on a storefront JSON API endpoint (`/catalogue`).

Disclosed differences:
- **(a) No HTML rendering:** lower absolute latency than the Online Boutique pages, so the frozen B5 rule's absolute 500 ms bound sits further above the baseline, as it did in 17b.
- **(b) Narrower dependency** of an API route than of a rendered page.
- **(c) Anchor page shielded:** the anchor `/` page of this application is not affected by backend failures.

### R2.6 Not done

There was no calibration, no outcome measurement, no decider evaluation and no case-grid draw.

**Next, for author approval:** the final registration (rev 2 + A1 + S19-A2 + this report). On approval, the steps are the case-grid draw with seeds 20261229 / 20261230 / 20261231, the Zenodo archive, and then calibration, each reported for review.
