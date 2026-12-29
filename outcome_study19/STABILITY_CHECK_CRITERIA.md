# Study 19 — healthy-state frontend stability check: design and interpretation criteria (fixed before execution)

*29 Dec 2026, 14:35 IST. Author approval: option B, 14:25 IST. These criteria are written and committed before the check is run.*

## Status

This is an **operational diagnostic**. It does not replace the registered Study 19 validity criteria (Amendment 20 definition; 80% replicate agreement; at most 10% infrastructure failures), and it changes no registered element. The original calibration result (run 52474356250) is kept unchanged. No action outcome is measured and no decider is run.

## What is measured

- **Service and path:** ANCHOR `frontend`, path `/`, at its stable release (3.2.0) with the registered deployment configuration (adaptation A1, the testbed's normalised resources).
- **Instrument:** the frozen `testbed.measure()` / `measure_http()`, with load 20 concurrent clients, 45 s duration and the 2.0 s request timeout. The environment is identical to the calibration workflow.
- **Sequence:** ten measurements in two blocks, to separate first-after-deployment effects from sustained behaviour.
  - Block 1: fresh stable apply (`testbed.apply`, including its readiness warm-up), then measurements 1–5 back to back.
  - Block 2: a second fresh stable apply, then measurements 6–10 back to back.
  - Measurements **1 and 6** are "first after apply". This is the position every outcome measurement occupies in the registered case procedure (apply, then measure). Measurements 2–5 and 7–10 are "sustained".
- **Recorded for each measurement:**
  - order, block and position;
  - p95 latency, error rate, requests and failures;
  - **timeouts**: failed requests whose exception is a timeout, counted by an observer around the HTTP call that does not alter it;
  - frontend CPU during the load (the frozen sampler) and node CPU/memory (`kubectl top node`) after each measurement;
  - restarts, pod status, OOM and evictions, warning events;
  - the warm-up result of each apply.
- **Cluster:** set up exactly as in the calibration (chart 0.43.1, component profile, tools). The vulnerability DB is restored from the release asset `trivy-db-study19-20261229` and its SHA256 verified (Amendment S19-A3).

## Thresholds (registered, unchanged)

- Error threshold: **> 1.0%**.
- Latency threshold: **p95 > 1,807.3 ms** (calibration run 52474356250).

## Interpretation criteria

Let **E** be the number of the ten measurements that exceed either threshold, reported separately for the error and latency thresholds.

| Observation | Interpretation | Recommendation |
|---|---|---|
| E = 0 | Healthy state stable; the calibration's first measurement was an isolated event | Proceed unchanged (option A); disclose the calibration observation |
| Exceedances only in first-after-apply measurements (1 and/or 6); sustained measurements all within thresholds | **First-run / warm-up effect.** It affects the position every outcome measurement occupies | If both 1 and 6 exceed: recommend a justified pre-measurement amendment addressing post-deployment warm-up, for author decision. If only one does: proceed unchanged with a disclosed limitation |
| 1 of the 8 sustained measurements exceeds | Borderline, intermittent instability | Proceed unchanged with a disclosed limitation, unless first-after-apply also exceeds |
| ≥ 2 of the 8 sustained measurements exceed (≥ 25%) | **Sustained instability** of the healthy ANCHOR state on this runner | Recommend a justified pre-measurement amendment, for author decision. Candidate directions are listed, not executed |
| Any infrastructure anomaly (OOM, eviction, node pressure, failed apply) | Infrastructure, not application | Report; the measurement is listed and kept, and the interpretation states its effect |

**Also reported:**
- the margin between the median healthy p95 and 1,807.3 ms;
- the share of failures that are timeouts;
- whether latency and errors co-occur.

**Fixed limitation, whatever the result:** the frozen B5 comparator's fixed 500 ms bound is below the healthy frontend latency. It is not changed, and it is reported as a limitation.

## Not done

There are no action-outcome measurements, deciders, case-grid changes or threshold changes. The registered hypotheses, comparators, rule sets, oracles and statistics are preserved. Study 19 outcome measurement remains subject to explicit approval after the stability report.
