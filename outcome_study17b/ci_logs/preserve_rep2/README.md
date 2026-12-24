# Study 17b replicate 2: shard 7 resume (log preservation)

- Run 51595611398 (REP=2, NSHARDS=28) completed 27/28. Shard 7 (job 159491218074) failed at 16:38 UTC in cluster setup ("timed out waiting for the condition on deployments/carts"); no measurement was taken. Its three cases are missing: SSN-08, SSN-36, SSA-22 (= original shard 7 assignment, cases[7::28], same order).
- Resume: identical workflow and per-case settings, RUN with REP=2, NSHARDS=1, CASES="SSN-08 SSN-36 SSA-22". One job runs the same three cases in the same order as original shard 7.
- Because the frozen workflow names logs by matrix index, the resume job (index 0) would overwrite replicate 2 shard 0's logs. Before the resume, shard 0's logs and the failed shard 7 attempt's logs were copied here unchanged (git history also holds the originals).
- After the resume, its rep2_0 logs are renamed to rep2_7 (they belong to shard 7's cases) and shard 0's original logs are restored from this folder. Measurement JSONs are never renamed or edited; run_outcomes.py skips any case that already has a file.
- Recorded 24 Dec 2026, before the resume push.
