# Study 19 — outcome measurement workflow: verification report, runner allocation and timeline

*29 Dec 2026, 18:10 IST. Workflow `.github/workflows/outcome-study19.yml`, prepared and committed (6b88faf), **not triggered**. Author approval for preparation and validation: 17:36 IST. Measurement starts only after the author's final approval.*

## 1. What runs, unchanged

- **Frozen runner:** `outcome_study/run_outcomes.py`. For every case it builds the previous release, takes the pre-release measurement, deploys the current release, takes the snapshot, then for each of the **five candidate action states** (none, rollback, patch, mitigate, scale) rebuilds the incident, applies the action and measures. It runs unedited through `outcome_study/run_outcomes19.py`, whose only behaviour is adaptation **A1**, re-applied each time the frozen runner reloads the testbed.
- **Inputs:** `outcome_study19/measure/` holds:
  - `cases.yaml`, **byte-identical** to the archived grid (SHA256 2b8d12f5…; 42 designs, 84 executions);
  - `calibration/calibration.json`, **byte-identical** to `calibration_effective.json` (SHA256 9bcf1ec0…).

  The plan job of every run refuses to start if either differs, or if the manifest does not verify.
- **Calibration content verified:**
  - cart (NEW) entries are identical to run 52474356250: `/api/cart`, 212.3 ms, 50m, V1 2.2.0, N 3.1.0;
  - frontend (ANCHOR) entries are identical to S19-A5 run 52503776951: `/api/currency`, 1,013.6 ms, 50m, V1 3.1.0, N none;
  - the original `calibration.json` is untouched.
- **Registered settings, as in Study 17 and the Study 19 calibration:** load 20 / 4, ROLLOUT_TIMEOUT 300, WARMUP_S 120, RESTART_FRONTEND, CRASH_MODE command, KEEP_MEMORY, MEASURE_PRE_RELEASE, MEASURE_NONCRITICAL, CPU normalisation 100m/200m, A1.
- **Not touched:** hypotheses, rule sets, comparators, oracles and statistics. Deciders run later, on the frozen snapshots.
- **Replicates:** replicate 2 starts only after replicate 1 has 84/84 cases (enforced by the plan job), with identical settings.

## 2. Pinned infrastructure (checked in every shard)

| Item | Pin | How it is checked |
|---|---|---|
| OpenTelemetry Demo chart | 0.43.1 (demo images 3.2.0) | `helm list` must show `opentelemetry-demo-0.43.1`, else the shard stops before any case |
| Image digests | as recorded at S19-A5 calibration (25 running images) | `ops19/check_digests19.py`: running pod imageIDs vs calibration; any mismatch stops the shard. Tested against both calibration records: 0 mismatches |
| Vulnerability DB | archived release asset `trivy-db-study19-20261229` | restored and SHA256-verified (`trivy.db` 2c50f32a…, `metadata.json` 6588ee7c…); missing or different stops the shard |
| Tools | kind v0.24.0, trivy 0.56.2, **Helm v3.22.2** | Helm is now pinned explicitly to the version recorded at probe and calibration. The earlier workflows installed the latest version, which was v3.22.2 at the time |
| Component profile | load-generator, opensearch, grafana, jaeger and prometheus disabled | same values file as calibration |

## 3. Safeguards against the Study 17 infrastructure problems

| Study 17 problem | Safeguard |
|---|---|
| Stalled or queued jobs, idle time | Shards ≤ available slots (39). An LPT-balanced plan (`ops19/plan19.py`) uses expected case durations from the Study 17 timing record (timing only, never outcomes): no crash ≈ 40 min, crash in current ≈ 76, in previous ≈ 64, both ≈ 100. Every case appears in exactly one shard (asserted) |
| Lost results at timeout | **Graceful stop** 338 min after job start, before the 355 min cap (the Study 18 pattern). Case files are written only when a case is complete, so an interrupted case leaves no file and is rerun on resume. Validation and saving finish by 352 min. **Every shard's files are also uploaded as an artifact** (90 days), even if the commit fails |
| Concurrent Git pushes | Shard-staggered saves (9 s apart), bounded pull/push attempts with retry, a deadline, and **remote verification** that the commit is on the branch. Any failure turns the job red (`SAVE FAILED` / `SAVE NOT VERIFIED`) and nothing is silently ignored |
| Corrupt or partial files | `ops19/validate_shard19.py` checks every new file before the commit: it parses, its case id belongs to the shard, it has all five actions and the snapshot. Malformed files are quarantined, kept and listed. A change to any committed measurement or input file blocks the save |
| Resume | Rerun with identical settings: the plan job schedules **only** this replicate's cases that have no committed file, re-balanced across the shards. Resume rounds follow the registered rules (identical settings; failures kept and listed) |

## 4. Validation done (simulated; no cluster)

- **Full mock run of all 84 cases** across the 39 planned shards with stubbed cluster calls (`S19_MOCK=1`):
  - all 84 files written, each with the snapshot and five action outcomes;
  - every case resolved by the frozen `resolve17`: 42 cart, 42 frontend;
  - **15 frontend cases** use the registered low-risk fallback (stable image), because frontend N = none.
- **Resume:** a second run of a completed shard skips its cases.
- **Validator:** a malformed file was quarantined and the valid one accepted; the save check ran correctly.
- **Plan job script** run locally: integrity checks pass; 84 missing → 39 shards, 2–3 cases each.
- **actionlint:** no errors (shellcheck style notices only).
- **Trigger guard:**
  - the workflow commit started **0 workflows**;
  - a dry run of the trigger file `outcome_study19/RUN19` shows **exactly 1 workflow** (outcome-study19.yml). It was not pushed.
- **Not testable without a real run:** cluster behaviour under real faults over a full case. This is mitigated by the probe and calibration runs on the same set-up, and by the safeguards.

## 5. Runner allocation

- **Account limit:** 40 concurrent jobs.
- **Study 19 per replicate:** **39 shards, max-parallel 39**, leaving 1 slot for the approved Study 18 GPT arm (one GPT run at a time).
- **Currently running:** Study 18 Qwen resume round 2 (7 jobs left of 25) and the Study 17 explanation check (1 job; hard stop ≈ 18:36 IST).
- **Recommendation:** trigger replicate 1 when Study 18 Qwen round 2 has finished, so all 39 shards start at once with no queueing. Otherwise up to 7 shards would wait for slots.

## 6. Estimated timeline (from Study 17 case durations; the OTel set-up is faster, crash cases dominate)

| Step | Expected | Worst case |
|---|---|---|
| Replicate 1 (84 cases, 39 shards; ≈ 5,500 runner-min) | **≈ 2.5–3 h** (largest shard ≈ 159 min) | ≈ 5.6 h at the graceful stop, plus one resume round of ≈ 2 h |
| Replicate 2 (identical) | ≈ 2.5–3 h | same |
| Infrastructure-failure checks (item-4 and Amendment 20 definitions), replicate agreement (validity rules 6a/6b), completeness report | ≈ 1 h | — |
| Deciders on Study 19 snapshots (deterministic and Qwen arms; GPT arms within approved budgets) | separate approval and estimate, after measurement | — |

**Measurement could finish within about a day** if replicate 1 starts tonight, and in about 1.5–2 days with resume rounds. That is within the 2–3 day target. A 5-replica case may take longer on this application; if so, the graceful stop and resume absorb it.

## 7. Recorded for the manuscript (unchanged)

- The original page-path instability (runs 52474356250 and 52486342572) and amendments A1, S19-A2, S19-A3, S19-A4 and S19-A5.
- The B5 limitation: the bound is close to the healthy ANCHOR latency, and no frequency is estimated.
- API-level measurement is not full page performance.
- The shared lineage with Online Boutique.
- All observations are retained: successful, failed and inconclusive.

## 8. Decision needed

Approve triggering **replicate 1** (`RUN19`: MODE=outcomes, REP=1, NSHARDS=39, MAXPAR=39, CHART_VERSION=0.43.1), preferably once Study 18 Qwen round 2 has finished. For replicate 2, choose one of two options:

- **(a)** I start it with identical settings as soon as replicate 1 reaches 84/84 and its completeness report is clean (the Study 17 practice).
- **(b)** I wait for your confirmation of replicate 1's completeness report.
