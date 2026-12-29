# Study 17 explanation check — Option A (sharded): operational changes, synthetic validation, cost and runtime

*29 Dec 2026, 19:40 IST. Author decision: 18:59 IST. Prepared and committed (a32b849), **not triggered; no paid call made**.*

## 1. The cancelled run (52470565473)

- **What happened:** it hit the 355-minute GitHub job limit and was cancelled.
- **What was lost:** only `records.json` (the 168 input records) was saved. The frozen `run_explanations_v2.main()` writes results only at the end, and the log was empty because output was piped through `tail`.
- **Actual expenditure:** this workspace cannot reach the OpenAI usage dashboard. **Please read it for 29 Dec 2026, model gpt-5.6-luna, about 07:11–13:06 UTC** (tokens, requests and errors). It is bounded by the trigger cap of 4.88M tokens.
- **Likely cause:**
  - The October 2026 run of the same pipeline on 78 records took **49 min**. 168 records at that speed would take about 1.7 h, not over 6 h.
  - The frozen client retries each call up to 4 times, with a 180 s request timeout and 2 SDK retries per attempt. A failing or slow API call can therefore block a worker for many minutes.
  - Slow or failed calls, combined with only 8 workers, are the most likely reason. The dashboard's error count would confirm or refute this.

## 2. Operational changes (prompts, model, reasoning effort, judge and measures unchanged)

**`ops17/expl17_sharded.py`.** The frozen computation is split into two phases.

- **Setup:** copied from `checks17.explain()`, including the client, the token cap, the records, the P3 prompt and the environment labels.
- **Phase 1, shard k of N.**
  - **Fixed partition:** record index *i* goes to shard *i mod N*, in the frozen record order. It is written to `partition.json`.
  - **Work:** the frozen per-question job (intent call, then answer and judge for arms P1 and P3) for the 8 frozen questions, plus the frozen template judge. The job function is copied verbatim.
  - **Checkpointing:** every finished job is appended to a JSONL file and flushed.
  - **Safe resume:** a rerun skips finished jobs.
  - **Token cap:** a job any of whose calls hits the cap is not written; it stays pending for a resume. Model errors are recorded exactly as in the frozen run.
- **Merge.**
  - **Refuses** unless every record's 8 jobs and its template judge are present **exactly once** and in the right shard.
  - **Rebuilds** the frozen row order.
  - **Runs the frozen cross-record steps verbatim:** the seeded shuffle and perturbation set (judge-sensitivity check), the summary measures and the output files.

**`.github/workflows/outcome-checks17x.yml`** (trigger `outcome_study17a/CHECKS_RUN_X`).
- N phase-1 jobs, then one merge job.
- Graceful stop at 330 min.
- Artifact backup of every shard's checkpoints (90 days).
- Malformed (interrupted) lines dropped before saving.
- Staggered, bounded saves, verified on the remote branch.
- **Explicit budget:** the trigger must state NSHARDS, SHARD_MAX_TOKENS, MERGE_MAX_TOKENS and WORKERS. The aggregate cap is N × SHARD_MAX_TOKENS + MERGE_MAX_TOKENS, and each process enforces its own cap.
- Before triggering, a `pregpt` gate entry would check that the aggregate does not exceed the approved budget minus recorded usage.

## 3. Synthetic validation (`ops17/expl17_validate.py`; no API calls) — PASS

A deterministic stub model, whose reply depends only on the prompt and payload, produced the outputs below. The frozen `checks17.explain()` ran on all 168 records, against the sharded pipeline with 6 shards. One shard was interrupted by a tiny token cap and then resumed, and the merge was run last.

| Output | Identical to the frozen run |
|---|---|
| records.json | yes |
| **summary.json** (all measures M1–M6, readability tests, judge sensitivity, failed calls, tokens) | **yes** |
| answers.jsonl (2,688 answers) | yes |
| template_explanations.jsonl | yes |
| judge_validation.jsonl (30 / 30 / 30 perturbations) | yes |
| metadata.json (except its timestamp) | yes |
| Every record assigned exactly once (168, shards 0–5) | yes |
| Simulated model failures recorded identically | yes (6) |

## 4. Revised cost and runtime estimate (honest uncertainty)

**Calls:** 168 records × 41 (8 intents, 16 answers, 16 judges, 1 template judge) = 6,888, plus 90 judge-sensitivity calls = **≈ 6,978 calls**.

**Tokens: uncertain, by a wide margin.**
- The earlier estimate (2.5–3.5M) was based on the October run's `tokens_total` of 1.64M for 78 records. I have now found that this field counts **answer calls only**. Judge calls (high reasoning effort) and intent calls are not included.
- **If judges average about 4–5K tokens**, 168 records could need roughly **10–18M tokens**.
- **If they are close to the answer calls**, about **4–7M**.
- Either way, the approved 5.0M aggregate budget (minus whatever the cancelled run used) is **probably not enough for a complete run**.

**Cost at GPT-5.6 Luna prices** ($0.20 / 1M input, $1.20 / 1M output):
- about **$2–9** at a plausible input/output mix;
- worst case **$12–22** if every token of 10–18M were output.

**Runtime with 6 shards × 8 workers (48 concurrent calls):**
- **About 1–2 h** if calls behave as in October.
- The graceful stop and resume cover slow periods.
- Shard count and workers change only concurrency, not results (validated). The OpenAI rate limit for 48 concurrent calls is unknown here.

**Runner slots:** 7 jobs (6 shards plus merge). Study 19 currently uses 39 slots and Study 18 GPT uses 1. I recommend running after Study 19's measurement, or accepting queueing.

## 5. Recommendation and decisions needed

1. **Read the actual usage of the cancelled run** from the dashboard: tokens, requests and errors.
2. **Approve a small paid pilot first:** phase 1 on **2 records** (82 calls), cap 400K tokens, expected well under $0.50. It would measure the real tokens per record and seconds per call. That turns §4 into a firm estimate.
   - The pilot runs shard 0 of the 6-shard partition, limited to its first 2 records (`LIMIT_RECORDS=2`, `ONLY_SHARD=0`; no merge). Its checkpoints are kept, and the full run resumes from them, so nothing is wasted. The validation includes this pilot-then-resume path, and it PASSES.
3. **Then decide the full-run budget** from the pilot (a separate approval), within or above the current 5.0M.

Nothing paid runs until you approve.
