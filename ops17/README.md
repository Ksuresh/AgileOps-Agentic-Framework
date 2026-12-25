# Study 17: graceful-stop workflow (option B): review and validation

- Approved in principle by the author on 26 Dec 2026 at 05:12 IST, after an independent review.
- Revised with the three requested safeguards.
- Rollout: at the next scheduled routine resume of each app; current runs are not interrupted.

## Why

At the 355-minute job cap, all 20 shards try to save their results to the same branch within the same second. Their save steps retry for longer than GitHub's grace period after a timeout (about 5 minutes), so the shards at the back of the queue are killed before they save. This lost 1, 6 and 3 of 20 shards per round, about 6 hours of work per lost shard.

## What changes

The frozen `outcome-decisions17.yml`, `DECIDE17` and `decide17.py` stay byte-identical. Two files are added:
1. `.github/workflows/outcome-decisions17g.yml`, a copy of the frozen workflow with three marked operational changes:
   1. **Trigger and config.** The new workflow starts from a push of `outcome_study/DECIDE17G` (same keys).
   2. **Graceful stop.** Each shard is sent SIGINT 338 minutes after its own job start, and SIGKILL only if it hasn't exited 120 seconds later. Exit code 124 is reported as a planned stop.
   3. **Validate, then save safely.** A validation step runs first (below). The save then follows these rules:
      - **Decision files are staged only if validation passed.** On failure, only logs are saved, with a visible `::error::` and a failed job.
      - No `|| true` and no silent "nothing" on staging or committing (`set -euo pipefail`).
      - A staged deletion or rename of a committed file aborts the save.
      - Saves are staggered 12 seconds apart by shard, shortened if the deadline is near.
      - Every git operation must finish by **352 minutes** (`SAVE_DEADLINE_MIN`). Each attempt is bounded (pull 45 s, push 45 s), and a new attempt starts only if a whole attempt still fits.
      - A save that does not complete gives `::error::SAVE FAILED` and a failed job.
      - Success is confirmed by fetching the branch and checking that the commit is on it (`SAVE VERIFIED`, with the tries, the git time and the seconds to spare).
2. `ops17/sanitize_shard.py`, the validation helper:
   - **Valid row:** `decider` (str), `case` (str), `run` (int) and `error` present. A successful decision (`error` null) must carry a non-empty string `action`. An error row (non-empty `error`) is valid and preserved as written.
   - **Previously committed part** (the file in the checked-out commit): the current file must start with exactly those bytes, and every committed line must be valid. Otherwise the helper reports **CORRUPTION**, exits 2, changes nothing, and decision files are not saved; I escalate to you.
   - **New part:** malformed new lines are moved to `ci_logs/quarantine_shardNN_<run>.jsonl`. They are never parsed as results, and they are rerun at identical settings because they are not in the resume's done set.
   - It prints counts only.

Pre-rollout check of the real committed data (read-only, counts only): 17a 779 lines and 17b 439 lines, **0 failing** the new validation and 0 files without a final newline. So the first run will not halt on existing data.

## Validation (synthetic data only)

All tests ran in throw-away clones in `/tmp`, with a local bare repository standing in for GitHub. They used the **real** `decide17.main()` with stub arm functions, on 16 synthetic variants. Steps were extracted verbatim from the YAML and run under `bash -eo pipefail`. Test-only substitutions: minutes became seconds, the kill delay 120 s became 5 s, and the stagger 12 s became 1 s.

| Test | Result |
|---|---|
| Lint | `actionlint` 1.7.12: 0 errors. `shellcheck` reports only quoting/style hints (info level), the same style as the frozen file |
| Graceful stop, interrupt in the middle of a decision, resume to completion | Exit 0 with "graceful stop at budget"; the interrupted decision wrote nothing; every line parses; resumes skip completed keys and rerun error rows; 144 of 144 distinct valid decisions; 0 duplicates; earlier rows byte-identical |
| S1: new rows: 1 valid success, 1 valid error, null `action`, blank `action`, truncated line, missing keys | Kept 2, **quarantined 4**; committed prefix byte-identical; marker written |
| S2: a previously committed line edited in place | **CORRUPTION**, exit 2, no marker, file untouched, nothing quarantined |
| S3: an invalid line inside committed data | **CORRUPTION**, exit 2, no marker |
| S4: shard with no file | No-op, marker written |
| C1: validation failed (no marker) | `::error::` "decision files are NOT committed"; exit 1; remote has the log but **not** the decision file |
| C2 and C3: validation passed; nothing new to save | `SAVE VERIFIED` on try 1, exit 0; then "nothing to save", exit 0 |
| C4: deadline too close (60 s left) | `SAVE FAILED` (0 tries), exit 1, nothing pushed |
| C5: remote unreachable, deadline about 3 min away | 12 tries, then `SAVE FAILED`, exit 1; stopped 96 s before the deadline (bounded) |
| C6: a committed decision file deleted locally | "would delete or rename committed files", exit 1, remote unchanged |
| C6b: staging failure (path missing) | Step fails (exit 128), not ignored |
| Save contention: 24 simultaneous saves, no stagger | 24 of 24 saved (maximum 4 tries) |
| End to end, 2 rounds, 6 concurrent shards (stop, validate, save, resume) | All steps exit 0; 6 of 6 `SAVE VERIFIED` each round; round-1 rows byte-identical after round 2; 0 duplicates; error rows rerun |
| Trigger guard (sandbox) | Push 1 (workflow and helper): 0 workflows. Push 2 (`DECIDE17G`): exactly 1 workflow (`outcome-decisions17g.yml`) |

## After each run

A local, read-only verifier (`verify17.py`) reports per shard:
- save status (Commit step and markers);
- committed-before rows and whether they are preserved byte-for-byte;
- new rows and quarantined rows.

Per app it reports duplicates, unmapped labels, model and env consistency, and remaining decisions. It prints counts only.

The pre-resume gate checks for open runs under both workflows.
