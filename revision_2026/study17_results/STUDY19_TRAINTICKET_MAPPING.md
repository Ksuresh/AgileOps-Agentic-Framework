# Study 19 fallback (TrainTicket): proposed service mapping and adaptations (FOR APPROVAL; used only if the OpenTelemetry Demo probe fails)

Prepared 29 Dec 2026 under the author's decision 5 (09:11 IST). **Not used, not probed.** It applies only if the OpenTelemetry Demo fails the deployment-only probe. It is fixed now, before any Study 19 probe result is known, and it follows the same written rules as Study 17 and the OpenTelemetry Demo plan.

## Application

**TrainTicket** (FudanSELab), a train-booking microservice benchmark, mostly Java Spring Boot.
- **Version:** the latest tagged release, from the project's official Kubernetes deployment. The deployment manifests or chart and the image tags are pinned and recorded at the fallback probe.
- **Release history:** tagged image releases on Docker Hub (`codewisdom/ts-<service>:<tag>`). The tag set is enumerated at the probe.

## Anchor service

**`ts-ui-dashboard`**, the web entry point (nginx, which serves the UI and proxies `/api/v1/<service>` requests to the backends). Path **`/`**.
- This is the analogue of the storefront `frontend`: the user-facing entry service.
- The load generator targets `ts-ui-dashboard` through a NodePort (host port 8080), as in Study 17.

## NEW service: frozen order and paths

Each request goes through `ts-ui-dashboard`'s proxy, so it exercises the entry point and the backend.

| Order | Service | Path |
|---|---|---|
| 1 | `ts-station-service` | `/api/v1/stationservice/stations` |
| 2 | `ts-train-service` | `/api/v1/trainservice/trains` |
| 3 | `ts-config-service` | `/api/v1/configservice/configs` |

- **Eligibility, Study 17's written rule unchanged:**
  - the stable release rolls out;
  - the path serves HTTP 200 with < 1% errors;
  - with the crash modifier, the path's error rate is > 1%.

  The first candidate in this order that meets all three is NEW.
- **Possible authentication on these endpoints:** in some TrainTicket versions they need a login token. A candidate whose path does not return HTTP 200 without authentication simply fails the "serves its path" condition, and the next candidate is tried. **No authentication handling is added**, because that would change the request path.
- If none qualifies, Study 19 is infeasible (no further substitution).

## Application-specific adaptations (fixed now)

| # | Adaptation | Reason |
|---|---|---|
| T1 | Warm-up cap **300 s** (instead of 120 s); rollout timeout 600 s | Slow-starting JVM services (the Sock Shop carts precedent) |
| T2 | Optional tracing and monitoring components (for example SkyWalking, Jaeger, Prometheus, Grafana, if the deployment includes them) disabled; the data stores the services need (MySQL, the service registry or config server) kept | Runner capacity; never on the measured path |
| T3 | Memory: the deployment's own memory settings kept (as `KEEP_MEMORY=1` in Study 17); CPU normalised by the frozen testbed as in Study 17 | Same as Study 17 |
| T4 | The deployment's built-in load or test generators, if any, disabled | One load source |
| T5 | Probe criteria C1–C9 unchanged; only C2's warm-up cap differs (300 s, from T1) | Comparability |

## Known risk (stated in advance)

TrainTicket has 40+ services. Fitting on one 16 GB GitHub runner (C1) is uncertain, and it is the main reason it is the fallback rather than the primary choice. If it fails C1, Study 19 is reported as infeasible on this infrastructure. **Rule 6b's requirement is then reported as unmet, not waived, and no further application is chosen** (registration rev 2, §7).

## Approval requested

1. This anchor, the NEW order and paths, and adaptations T1–T5.
2. If the OpenTelemetry Demo fails: authorise the TrainTicket probe under these mappings.
