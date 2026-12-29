# Study 19: deployment-only probe plan and pass/fail criteria (FOR APPROVAL; not run)

Prepared 29 Dec 2026 under the author's decision 4 (09:05 IST). **The criteria below are submitted for approval before the probe runs.** Nothing here measures a comparative action outcome or runs any decider, and no Study 19 case has been drawn. The probe checks feasibility only.

## 1. What the probe is

| | |
|---|---|
| Candidate | **OpenTelemetry Demo** (Astronomy Shop), installed from its official Helm chart at the latest stable release. The chart version and image digests are recorded |
| Infrastructure | One GitHub-hosted `ubuntu-latest` runner (4 vCPU, 16 GB RAM for public repositories) with a `kind` cluster: the same setup as Study 17 measurement shards |
| Instrument | The Study 17 measurement code (`outcome_study/testbed.py` and the `run_outcomes.py` primitives): rollout, warm-up (5 consecutive HTTP 200, cap 120 s), a 45 s measurement at 20 clients, restarts, footprint, trivy with the cached DB, and the secret check |
| Code | A new probe script and workflow (new files). Frozen Study 17 code is imported, not edited. Both are committed and reviewed before the run |
| Runtime | About 1–2 h, one job. Fallback probe (TrainTicket), if needed: about 2–3 h |
| Not measured or used | No release compositions from the Study 17 grid, no oracle sets, no decider, no comparison between actions or deciders. Healthy states and action application are recorded **only** as pass/fail facts (did it roll out, serve, and produce every measurement field) |
| Disclosure | The OpenTelemetry Demo was originally derived from Google's Online Boutique (Study 17a). Study 19 is a third deployment with partly shared heritage, not a fully independent ecosystem. This is stated in the registration and the paper |

**Entry point (application-specific adaptation, documented now).** In the OpenTelemetry Demo, browser traffic reaches the storefront `frontend` through an Envoy proxy (`frontend-proxy`). The load generator therefore targets `frontend-proxy`, path `/`. The ANCHOR service whose release and actions are varied is the `frontend` Deployment. The demo's own built-in Locust load generator is disabled (it would be a second load source). Other optional components (for example OpenSearch, Grafana, Jaeger UI) may be disabled to fit the runner. Each one disabled is listed with the reason, and must not be on the measured request path.

## 2. Pass/fail criteria (objective; all fixed before the run)

| # | Criterion | Pass condition | If it fails |
|---|---|---|---|
| **C1 Runner capacity** | The demo (with the documented component profile) installs on one runner | All pods Ready within 15 min of install. Node memory working set ≤ 85% of allocatable over a 30 min steady state at 20 clients. 0 OOMKilled or Evicted pods. Disk ≤ 80% | **Fail → fallback** |
| **C2 Storefront readiness (ANCHOR)** | `frontend` behind `frontend-proxy`, path `/` | In 3/3 trials: after a `frontend` rollout restart, 5 consecutive HTTP 200 within the registered 120 s cap. Healthy measurement at 20 clients: error rate < 1% and p95 recorded | **Fail → fallback** |
| **C3 NEW service** | First eligible backend in the frozen order: **`cart`** (path `/cart`), then **`product-catalog`** (path `/product/{first product id in the catalogue}`), then **`currency`** (path `/`, currency-dependent rendering) | Study 17's rule, unchanged. Its stable release rolls out, its path serves HTTP 200 with < 1% errors, and the service is on that path: with the crash modifier (non-existent entrypoint) the path's error rate is > 1%. The first candidate meeting all three is NEW | If none qualifies: **fail → fallback** (no fallback service outside the frozen order) |
| **C4 Release-tag availability** | ANCHOR and NEW images | For each: ≥ 3 older release tags are pullable, roll out and serve HTTP 200 (warm-up cap 120 s) | Fewer than 3 for either service: **fail → fallback** |
| **C5 CVE variation** | trivy (the same cached DB as Study 17, `--skip-db-update`), critical CVEs per tag | Recorded: critical-CVE count of stable and every older tag. A V1 tag (≥ 1 critical CVE above stable that rolls out and serves) and a low-risk N tag are identified by Study 17's written rule | **Not a failure.** The registered fallbacks apply (vuln → secret; no N → stable), as in Study 17, and are recorded. Fail only if trivy cannot scan the images |
| **C6 Measurement fields** | Healthy ANCHOR and NEW states | Every field Study 17's oracle and evidence use is produced: p95, error rate, requests and failures (the instrument check), restarts, rollout and warm-up records, critical CVEs above stable, secret flag, CPU footprint (replicas × request), feature-delivered marker, image digests, pod state | **Fail → fallback** if any oracle field cannot be produced |
| **C7 Five action states** | On ANCHOR and NEW, starting from a probe-only release state (a release carrying the perf modifier, not drawn from the grid) | Each of **none, rollback, patch, mitigate, scale** is applied by the Study 17 action definitions and rolls out (crash variants expected not to). Each yields a complete measurement record. No comparison between actions is computed or kept | **Fail → fallback** |
| **C8 Time budget** | One complete probe case: snapshot plus 5 action states | ≤ 25 min wall-clock, so a 28-shard replicate fits the 355-min job cap at Study 17's load of about 3 cases per shard | Over 25 min: **recorded.** Shards may be increased (NSHARDS), as Study 17 Amendment 5 item 7 allows. Fail only if one case exceeds 100 min |
| **C9 Telemetry** | OpenTelemetry collector and metrics | The OTel collector runs, and service metrics or traces are emitted for ANCHOR and NEW | **Not required by the oracle** (Study 17 measures through its own instrument). Recorded only; never a reason to fail |

**Overall:**
- **PASS** = C1, C2, C3, C4, C6, C7 pass and C8 ≤ 100 min per case.
- **FAIL** = any of these fails. The predefined fallback then follows: **TrainTicket**, probed with the same criteria, except that the warm-up cap is pre-specified as **300 s** for TrainTicket (documented application-specific adaptation, because of slow-starting JVM services).
- **If both fail,** Study 19 is reported as infeasible on this infrastructure, and rule 6b's requirement as unmet. Nothing is waived, and no further application is chosen.

## 3. What the probe records (committed after the run)

- The chart version, image tags and digests, the component profile, and any disabled components with reasons.
- Pod readiness timeline, node resource use, OOM and evictions.
- Warm-up times, the NEW-service qualification log for each candidate, the tag list with rollout results, and trivy counts per tag.
- Measurement-field completeness, action application results (rolled out yes/no; record complete yes/no) and case wall-clock.
- A pass/fail table. Measured latency and error values are logged as instrument checks only, and are not used for any study parameter. Calibration (thresholds, perf level, V1/N) is done later, by the frozen rules, after registration.

## 4. Approvals needed

1. These criteria, the frozen NEW-service order and paths, and the entry-point adaptation.
2. Writing the probe script and workflow (new files; frozen code imported unchanged), then a gated push and the run.
3. If the probe fails: running the TrainTicket probe under the same criteria with the 300 s warm-up.
