# DRAFT — Amendment 20 (not in force; awaiting reviewer concurrence; not yet in PROTOCOL.md)

Revision 2, 24 Dec 2026, adding the author's safeguards A and B and the correction of Amendment 9.

**Nature and timing.** This is a post-measurement-start correction to the experimental validity criterion (rule 6a via
the item 4 definition), not an editorial clarification. It was proposed after Study 17a replicate 1 completed and after
inspection of rollout, warm-up and per-state measurement-integrity fields only (revision_2026/infra_check17.py,
revision_2026/attribution17.py; outputs in outcome_study17a/ci_logs/). No decider had been computed and no outcome had been
compared between actions or deciders. Replicate 2 (run 51580528885) had been started. It changes the validity assessment
materially (replicate 1: 22/84 cases flagged under the original definition, 0/84 under the amended one), and both
assessments stay visible in the paper or its supplement.

1. **Unchanged:** validity rule 6a (wording and the 10% threshold); the item 4 definition, which remains the reported
   original criterion; the original infrastructure-check results (outcome_study17a/ci_logs/infra_check_rep1.txt: 22/84
   cases, 26.2%, 73 states); the decision rules, the oracle and its thresholds; the AAF rules.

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

4. **Correction of Amendment 9** (Amendment 9 itself is not edited): Amendment 9 described the calibrated cartservice
   performance fault as producing fast failures and 100% application errors without restarts. The archived calibration
   record does not contain restart-count measurements sufficient to substantiate the absence of restarts. During
   replicate 1, the same CPU restriction produced heterogeneous reliability symptoms, including latency degradation,
   partial or complete unavailability, and repeated pod restarts. The original treatment assignment is retained, and
   this variation in fault manifestation is disclosed as a limitation of fault-type isolation.
   Replicate 1 data (92 cartservice perf states): restarts in 87/92 (73/73 flagged, 4–36 each; 14/19 unflagged);
   100% errors in 58; partial service with failed warm-up in 15 (about 0.6–1.9% errors, slow, about 1,000 instead of
   about 15,000 requests); slow service that passed warm-up in 19 (p95 320–902 ms, at most 0.11% errors).
   Interpretation for the paper: injected treatment = CPU resource restriction; intended category = performance
   degradation; observed symptoms = latency, availability loss and restarts; experimental interpretation = CPU-induced
   reliability degradation. No claim is made that performance and crash symptoms were evaluated in isolation.

5. **Safeguard A — original classifications preserved.** No case composition changes; no perf case is relabelled as a
   crash case; no case is removed; the CPU restriction and the reliability thresholds are unchanged. The primary
   analysis uses the original assigned treatments. Observed restart behaviour is recorded per state, and the overlap of
   fault manifestations is disclosed.

6. **Safeguard B — supplementary descriptive analysis (specified before any comparative outcome inspection).**
   Subset CP = Online Boutique cases on cartservice in which at least one measured non-crash state carries the perf
   modifier; all other cases form the complement. For each subset and each replicate: O1 and O2 accuracy of every
   decider in the primary families, and the observed differences for the key comparisons (H17.2, H17.3, H17.1 and the
   S17-WSM pair) with design-cluster bootstrap intervals. Descriptive only: no p-values, no new hypothesis, not a basis
   for declaring the study valid or successful; the primary analysis is unchanged. Its purpose is to show whether the
   findings are disproportionately driven by CPU-induced unavailability and restarts. The same analysis is applied to
   Sock Shop if its calibration-supported attribution covers any perf states.

7. **Reporting:** validity counts under the original and the amended definition, for each replicate and both together;
   if they lead to different conclusions under rule 6a, both are stated, with this amendment's timing. Attribution level
   (d1/d2) per state. No measured outcome is removed (item 4 already keeps all measured states in the primary analysis).

**Replicate 1 under these criteria** (outcome_study17a/ci_logs/attribution_rep1.json): 73/73 flagged states meet a, b
and c; for d, 21/22 cases meet d1 and one (OBN-04) meets only d2 (shard-mate OBA-18), because every other state of
OBN-04 carries the crash modifier. Original definition: 22/84 cases (26.2%). Amended definition: 0/84. Replicate 1
only; final validity is pending replicate 2 and approval of this amendment.
