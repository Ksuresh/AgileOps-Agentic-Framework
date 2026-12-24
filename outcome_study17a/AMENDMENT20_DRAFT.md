> SUPERSEDED: incorporated into PROTOCOL.md as Amendment 20 on 24 Dec 2026. Kept as the record of the drafts.

# DRAFT — Amendment 20 (not in force; awaiting reviewer concurrence; not yet in PROTOCOL.md)

Revision 3, 24 Dec 2026: revision 2 (author's safeguards A and B, correction of Amendment 9) plus the corrections from the
independent automated audit (outcome_study17a/audits/amendment20_independent_audit.md). There is no separate human
reviewer: the amendment rests on the author's approval and that audit, and the paper says so.

**Nature and timing.** This is a post-measurement-start correction to the experimental validity criterion (rule 6a via
the item 4 definition), not an editorial clarification. It was proposed after Study 17a replicate 1 completed and after
inspection of rollout, warm-up and per-state measurement-integrity fields only (revision_2026/infra_check17.py,
revision_2026/attribution17.py, revision_2026/attribution20.py; outputs in outcome_study17a/ci_logs/). No decider had been computed and no outcome had been
compared between actions or deciders. Replicate 2 (run 51580528885) had been started. It changes the validity assessment
materially (replicate 1: 22/84 cases flagged under the original definition, 0/84 under the amended one), and both
assessments stay visible in the paper or its supplement.

1. **Unchanged:** validity rule 6a (wording and the 10% threshold); the item 4 definition, which remains the reported
   original criterion; the original infrastructure-check results (22/84 cases, 26.2%; full state listing in
   outcome_study17a/ci_logs/infra_check_rep1_full.txt, the earlier infra_check_rep1.txt listed only the first 15 states);
   the decision rules, the oracle and its thresholds; the AAF rules. States are counted as the post-release snapshot plus
   the five action states (73 flagged states; 56 if the snapshot, a second measurement of the same release as "none",
   is excluded); the case count is the same either way, and both state counts are reported.

2. **Inconsistency corrected:** item 4 counts as an infrastructure failure every non-crash state that does not roll out
   or never serves 5 consecutive HTTP 200 within the warm-up cap. Amendment 9 item 4a recorded, before measurement, that
   the perf modifier on cartservice (CPU request = limit = 50m) produces a reliability violation through availability
   loss (calibration perf scan: 100% errors). Item 4 was not reconciled with that finding, so the injected fault's effect
   is counted as a testbed failure.

3. **Fault-attribution criteria** (all required, per state; applied identically to both replicates; applied to Sock
   Shop only on its own calibration and treatment-verification evidence; never a blanket exemption for perf states).
   A flagged state is attributed to the injected fault, not to the infrastructure, only if:
   a. its release contains the perf modifier and the service's calibration recorded a perf-induced violation;
   b. the intended treatment is in the applied deployment spec (CPU request and limit equal the calibrated perf value);
   c. the measurement instrument worked (requests sent; successes + failures = requests);
   d. the testbed was demonstrably healthy in the same job: (d1, stronger) another state of the same case rolled out and
      passed warm-up; or (d2, weaker) a state of another case in the same shard did. Each attributed state is reported
      with the level of control evidence (d1 or d2).
   Any flagged state failing a criterion remains an infrastructure failure.
   Strength of the criteria (disclosed): b reads the applied Deployment template, not the running pods, and c held for
   every measured state, so b and c only exclude gross failures; d2 shows the machine healthy at another time in the same
   job, not at the time of the flagged state. The evidence for attribution rests mainly on a and d1.

4. **Correction of Amendment 9** (Amendment 9 itself is not edited): Amendment 9 described the calibrated cartservice
   performance fault as producing fast failures and 100% application errors without restarts. The archived calibration
   record does not contain restart-count measurements sufficient to substantiate the absence of restarts. During
   replicate 1, the same CPU restriction produced heterogeneous reliability symptoms, including latency degradation,
   partial or complete unavailability, and repeated pod restarts. The original treatment assignment is retained, and
   this variation in fault manifestation is disclosed as a limitation of fault-type isolation.
   Replicate 1 data (92 cartservice perf states): restarts in 87/92 (73/73 flagged, 4–36 each; 14/19 unflagged);
   100% errors in 58 (fast failures, p95 56–104 ms, 10,149–17,250 requests, crash-looping with restarts, so they
   resemble the crash fault); partial service with failed warm-up in 15 (0.63–1.89% errors, p95 301–800 ms against the
   514 ms threshold, 847–1,459 requests; healthy cartservice states send 2,143–5,727); service that passed warm-up in 19
   (p95 320–902 ms, at most 0.11% errors). The same release can behave differently over time within a case (OBN-29: the
   snapshot passed warm-up with 0% errors; the later "none" state, the same release, failed with 100% errors), which is
   consistent with progressive crash-looping under the 50m restriction.
   Interpretation for the paper: injected treatment = CPU resource restriction; intended category = performance
   degradation; observed symptoms = latency, availability loss and restarts; experimental interpretation = CPU-induced
   reliability degradation. No claim is made that performance and crash symptoms were evaluated in isolation.

5. **Safeguard A — original classifications preserved.** No case composition changes; no perf case is relabelled as a
   crash case; no case is removed; the CPU restriction and the reliability thresholds are unchanged. The primary
   analysis uses the original assigned treatments. Observed restart behaviour is recorded per state, and the overlap of
   fault manifestations is disclosed.

6. **Safeguard B — supplementary descriptive analysis (specified before any comparative outcome inspection).**
   Subset CP = Online Boutique cases whose derived composition (from the assigned previous and current releases) for at
   least one of the five action states contains perf and not crash; all other cases form the complement. CP has 25
   cases. It is defined by assigned treatment only, but it was specified after the infrastructure check had been seen,
   and 22 of its 25 cases are exactly the flagged cases; the paper says so. For each subset and each replicate: O1 and O2 accuracy of every
   decider in the primary families, and the observed differences for the key comparisons (H17.2, H17.3, H17.1 and the
   S17-WSM pair) with design-cluster bootstrap intervals. Descriptive only: no p-values, no new hypothesis, not a basis
   for declaring the study valid or successful; the primary analysis is unchanged. Its purpose is to show whether the
   findings are disproportionately driven by CPU-induced unavailability and restarts. The same analysis is applied to
   Sock Shop if its calibration-supported attribution covers any perf states.

7. **Reporting:** validity counts under the original and the amended definition, for each replicate and both together;
   if they lead to different conclusions under rule 6a, both are stated, with this amendment's timing. Attribution level
   (d1/d2) per state. No measured outcome is removed (item 4 already keeps all measured states in the primary analysis).

**Replicate 1 under these criteria** (revision_2026/attribution20.py, which implements a-d as written; output
outcome_study17a/ci_logs/attribution20_rep1.json): 73/73 flagged states (56/56 outcome-only) meet a, b and c; 72 states
meet d1 and one (OBN-04 rollback) meets only d2 (shard-mate OBA-18), because every other state of OBN-04 carries the
crash modifier; by case, 21 d1 and 1 d2. Original definition: 22/84 cases (26.2%). Amended definition: 0/84. Replicate 1
only; final validity is pending replicate 2 and approval of this amendment. The earlier file attribution_rep1.json
tested the Amendment 9 signature (100% errors and no restarts), which all 73 states fail; it is kept, superseded for
criteria a-d. The independent audit reproduced every count above from the raw measurements and found no state failing
a criterion.
