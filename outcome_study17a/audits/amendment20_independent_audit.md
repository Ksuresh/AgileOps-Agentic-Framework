# Independent audit — Amendment 20 draft (Study 17a, replicate 1)

Scripts: /tmp/audit20/audit.py, sym2.py, sym3.py (read-only on repo; run with python3 -I). Own computation completed
before the author's infra_check17.py / attribution17.py / infra_check_rep1.txt / attribution_rep1.json were opened.
No decider choices, accuracy or "best action" were computed.

## Derivation checks (pre-requisite)
- Compositions derived per testbed.action_release match the `release` field stored in every one of the 504 states
  (84 snapshots + 420 outcome states): 0 mismatches. design_* vs current differ only via the registered low-risk fallback;
  none of the cartservice perf cases is affected.
- No state has rollout_ok=True with empty warm-up or rollout_ok=False with a warm-up record (warm-up only runs after a
  successful rollout, testbed.apply).
- Shard logs: 28 shards x 3 cases, every case in exactly one shard.
- cpu_request_m / cpu_limit_m are read from the live Deployment spec (testbed.measure), not from the composition.

## 1. Original item 4 count
| Claim | Result |
|---|---|
| 22/84 cases (26.2%) | CONFIRMED (22/84 = 26.2%) |
| 73 states | CONFIRMED only if the post-release `snapshot` is counted as a state. Outcome states alone: **56** (28 rollout-failed, 28 warm-up ready=false). Snapshots add 17 (total 73 = 38 rollout-failed + 35 not ready). The snapshot has the same composition/deployment as `none`, so 17 of the 73 are a second measurement of the same release. The draft does not say snapshots are included. Case count is unaffected. |

Flagged cases: OBN-02,03,04,07,08,13,15,17,21,22,23,24,25,26,28,29,33,34,37,38,40,41 — all cartservice, all flagged states carry perf.

## 2. Criteria a–d (73 states incl. snapshots; 56 outcome-only)
- a (perf in composition + calibration perf violation): 73/73 CONFIRMED (cartservice perf_scans: 50m, violates=true).
- b (request = limit = 50m): 73/73 CONFIRMED.
- c (requests > 0, successes+failures = requests): 73/73 CONFIRMED.
- d1: 72/73 states (55/56 outcome-only); d2-only: 1 state = OBN-04 rollback (its only non-crash state; all others carry
  crash). Shard 3 passing shard-mate: OBA-18 only (OBN-32 has no passing state). Case level: 21 d1, 1 d2 (OBN-04). CONFIRMED.
- States failing any criterion: none.

## 3. Symptom numbers (cartservice, perf, non-crash; incl. snapshots, as the draft does)
| Claim | Result |
|---|---|
| 92 states | CONFIRMED (71 outcome + 21 snapshot) |
| restarts in 87/92; 73/73 flagged (4–36); 14/19 unflagged | CONFIRMED |
| 100% errors in 58 | CONFIRMED (all exactly 100.0%, all flagged; requests 10,149–17,250; p95 56–104 ms) |
| partial service, failed warm-up, 15, ~0.6–1.9% errors | CONFIRMED (15; 0.634–1.889%; all flagged; restarts 11–31) |
| "slow" | PARTLY: p95 301–800 ms; threshold 514 ms, so some are not slow by the oracle's definition |
| "about 1,000 instead of about 15,000 requests" | Numbers CONFIRMED (847–1,459) but the comparison is MISLEADING: ~15,000 is the fast-failing 100%-error group. Healthy cartservice states (non-perf, passed warm-up) send 2,143–5,727 (median ~3,150). |
| passed warm-up 19, p95 320–902, max 0.11% errors | CONFIRMED (0.111%) |
| 0 flagged in cartservice non-perf and frontend | CONFIRMED: 0/74 cart non-perf non-crash (66 outcome-only), 0/166 frontend non-crash (137 outcome-only; 0/92 frontend perf incl. snapshot, 71 outcome-only). All 146 crash outcome states fail rollout (excluded by definition). |

## 4. Calibration restart record
CONFIRMED: cartservice perf_scans entry stores only cpu, p95_ms, error_rate_pct, violates. calibrate17.py calls
T.measure (which measures restarts) but writes no restart count for perf scans (it does for crash_check: 6). calibrate.txt
has the same fields. Amendment 9's "no restarts" is not supported by the stored record. (Also not stored: rollout_ok/warm-up for the perf scan.)

## 5. Safeguard B subset CP
- Defined by assigned compositions only (crash/perf membership is derivable from case.previous/current per action), so it
  does not depend on observed outcomes. **25 cases** (of 42 cartservice cases).
- Ambiguity: "measured non-crash state" can be misread as "observed not to crash", and it is not explicit that the
  snapshot and rollback (previous-release) states count. Readings: any action state with perf & no crash = 25; perf in
  current with no crash in current = 21 (drops OBN-04, OBN-06, OBN-40, OBN-41). Suggest wording: "cases whose derived
  composition for at least one of the five action states contains perf and not crash".
- Note: CP was specified after the infra check was seen; 22 of its 25 cases are exactly the flagged cases (extra: OBN-06,
  27, 39). It is assignment-defined but chosen with knowledge of where flags fell — should be disclosed as such.

## 6. Comparison with the author's files
- infra_check_rep1.txt: 22/84, 26.2%, 73 states — matches mine (snapshots included). But it lists only the first 15
  of 73 states (`states_bad[:15]`), so the item-4 requirement that cases and states be listed is not met by that log.
  infra_check17.py hard-codes rep1.
- attribution_rep1.json: group counts (92/73/19, 38/35, 58, restarts 73, 74, 166) match mine; flagged state set matches.
  **DIFFERS in provenance:** its list `flagged_not_meeting_all_attribution_checks` contains **all 73** states, because
  attribution17.py tests the *old* Amendment-9 signature (errors ≥99.9% AND restarts = 0), not draft criteria a–d. The
  file contains no d1/d2 information at all and no explicit calibration-violation check for criterion a. The draft
  cites this file for "73/73 meet a, b and c; 21/22 d1, OBN-04 d2 (OBA-18)": a–c are derivable from its fields
  (perf, treatment_in_spec, instrument_ok all true), but d is not in it — my independent computation confirms the d
  numbers, yet the cited artefact does not support them and on its face says the opposite (73 failing). A script
  implementing a–d as written should be committed and its output cited.

## Other observations
- Criteria b and c are near-tautological: b reads the Deployment template spec (generated from the composition;
  kubectl replace uses check=True), so it does not show running pods had the limit, especially for rollout-failed
  states; c holds for all 504 states. They detect only gross failures.
- d2 shows testbed health in the same VM at a different time, not at the time of the flagged state; OBN-04 rests solely on
  OBA-18.
- Time-dependence: OBN-29 snapshot (perf release) passed warm-up with 0% errors; the later `none` state, identical
  release, failed warm-up with 100% errors. Same treatment, same case, opposite manifestation — supports the draft's
  "heterogeneous symptoms" disclosure and suggests progressive crash-looping under 50m (restarts accumulate).
- The 100%-error perf states crash-loop (restarts 4–36), i.e. they look like the crash fault; worth stating explicitly
  alongside Safeguard A.
- The draft's own claim that the amendment flips validity (26.2% → 0%) under a post hoc correction, with replicate 2
  already started, is disclosed in the draft; it remains the central concern for the reviewer.
