# DRAFT — Amendment 20 (not in force; awaiting reviewer concurrence; not yet in PROTOCOL.md)

Prepared 24 Dec 2026 after Study 17a replicate 1 completed and after inspection of rollout, warm-up and per-state
measurement-integrity fields only (revision_2026/infra_check17.py, revision_2026/attribution17.py). No decider has been
computed and no outcome has been compared between actions or deciders. Replicate 2 (run 51580528885) was running.

1. Unchanged: validity rule 6a (wording and the 10% threshold), the item 4 definition, and the original infrastructure
   check results (outcome_study17a/ci_logs/infra_check_rep1.txt: 22/84 cases, 26.2%, 73 states). These are reported.
2. Inconsistency: item 4 counts as an infrastructure failure every non-crash state that does not roll out or never serves
   5 consecutive HTTP 200 within the warm-up cap. Amendment 9 item 4a recorded, before measurement, that the perf
   modifier on cartservice (CPU request = limit = 50m) produces availability loss (calibration perf scan: 100% errors).
   Item 4 was not reconciled with that finding, so the intended fault effect is counted as testbed failure.
3. Fault-attribution criteria (all required, per state; applied identically to both replicates; applied to Sock Shop
   only on its own calibration evidence, never as a blanket perf exemption). A flagged state is attributed to the
   injected fault, not to the infrastructure, only if:
   a. its release contains the perf modifier and the service's calibration recorded a perf-induced violation;
   b. the intended treatment is in the applied deployment spec (CPU request and limit equal the calibrated perf value);
   c. the measurement instrument worked (requests sent; successes + failures = requests);
   d. the testbed was demonstrably healthy in the same job: another state of the same case, or of a case in the same
      shard, rolled out and passed warm-up.
   Any flagged state failing a criterion stays an infrastructure failure.
4. Disclosure required: Amendment 9 described the cartservice perf symptom as "100% errors, fast failures, no restarts".
   Replicate 1 shows a broader manifestation: restarts in 73/73 flagged states (4-36) and in 14/19 unflagged perf states;
   100% errors in 58/73 flagged states, about 0.6-1.9% errors with slow responses and low throughput in the other 15;
   rollout not completed in 38/73. The calibration JSON does not record restarts for the perf scan, so the "no restarts"
   wording is not supported by the stored calibration record. This is a construct-validity point for perf on cartservice
   (CPU starvation behaves partly like a crash loop) and is reported with the per-state data.
5. Reporting: validity counts under the original and the amended definition, for each replicate and both together; if
   they lead to different conclusions under rule 6a, both are stated; no decision rule, oracle threshold or measured
   outcome changes; no state is removed from the primary analysis (item 4 already keeps all measured states).

Replicate 1 under these criteria (attribution_rep1.json): 73/73 flagged states meet a, b and c; for d, 21/22 cases have
a healthy state in the same case and the remaining one (OBN-04) has a healthy state in the same shard (OBA-18).
Under the amended definition replicate 1 would have 0/84 infrastructure-failure cases; under the original, 22/84 (26.2%).
