# Study 17b replicate 2: shard 7 resume (log preservation)

- Run 51595611398 (REP=2, NSHARDS=28) completed 27/28. Shard 7 (job 159491218074) failed at 16:38 UTC in cluster setup ("timed out waiting for the condition on deployments/carts"); no measurement was taken. Its three cases are missing: SSN-08, SSN-36, SSA-22 (= original shard 7 assignment, cases[7::28], same order).
- Resume: identical workflow and per-case settings, RUN with REP=2, NSHARDS=1, CASES="SSN-08 SSN-36 SSA-22". One job runs the same three cases in the same order as original shard 7.
- Because the frozen workflow names logs by matrix index, the resume job (index 0) would overwrite replicate 2 shard 0's logs. Before the resume, shard 0's logs and the failed shard 7 attempt's logs were copied here unchanged (git history also holds the originals).
- After the resume, its rep2_0 logs are renamed to rep2_7 (they belong to shard 7's cases) and shard 0's original logs are restored from this folder. Measurement JSONs are never renamed or edited; run_outcomes.py skips any case that already has a file.
- Recorded 24 Dec 2026, before the resume push.

## Root cause of the shard 7 failure (checked 25 Dec 2026, 00:58 UTC)
- The kind cluster itself started normally (control plane Ready after 18 s; all system images from registry.k8s.io present).
- All 14 Sock Shop pods were in ImagePullBackOff after 15 min (shard7_failed_attempt_pods_outcomes_rep2_7.txt), and none of the app images appear on the node (shard7_failed_attempt_images_outcomes_rep2_7.txt). The Sock Shop images come from Docker Hub; this runner could not pull them (registry or network problem on that runner).
- The runner had normal resources (4 CPU, 15.7 GB RAM, 14 GB available).
- No other shard in 17b replicates 1 or 2 shows ImagePullBackOff in its pods or setup logs.
- No case started, so no measurement was taken or affected. Classification: transient runner/registry failure, not an app, fault-injection or study-design problem.

## Resume completed (25 Dec 2026)
- Run 51687222209 completed successfully at 03:10 UTC (commit e73bb4a): SSN-08, SSN-36 and SSA-22 measured; replicate 2 now has 84/84 cases. That commit changed only the seven index-0 logs and the three new measurement files.
- As planned above: the resume's index-0 logs were copied to the shard 7 names (images, pods, runner, setup, trivy_db, trivy_version: *_rep2_7.txt; outcomes_rep2_shard7.txt) and shard 0's original logs were restored byte-for-byte from this folder (verified with cmp). The failed first attempt's shard 7 logs remain here as shard7_failed_attempt_*. No measurement file was renamed or edited.
