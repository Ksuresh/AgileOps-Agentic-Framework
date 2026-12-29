# Study 18 GPT arm (AGENT-GPT): checkpoint verification

Prepared 29 Dec 2026 under the author's decision 3 (07:38 IST). **Nothing has been run and no API call has been made.** The arm needs separate approval.

## 1. Official price (verified 29 Dec 2026)

**OpenAI model page for `gpt-5.6-luna`** (developers.openai.com/api/docs/models/gpt-5.6-luna):
- **$0.20** per 1M input tokens;
- **$0.02** per 1M cached input tokens;
- **$1.20** per 1M output tokens;
- prompts over 272K input tokens are billed at 2× input and 1.5× output.

Study 18 prompts are about 1.2–4.2K tokens, so the surcharge does not apply.

This matches OpenAI's price-cut announcement of 30 July 2026 and press coverage (Axios, InfoWorld).

## 2. Cost

| | Tokens | Cost |
|---|---|---|
| Expected (≤ 2,406 calls; about 3.1M input + about 0.2M output) | ≈ 3.3M | ≈ $0.86 |
| Registered cap (Amendment 3): 3,000 calls / 2.5M tokens | 2.5M | ≤ $0.75 at the expected mix; ≤ $3.00 if every token were output |
| Proposed cap (Amendment 4 allows revision at this checkpoint): 3,000 calls / 4.0M tokens | 4.0M | ≤ $1.20 at the expected mix; **≤ $4.80** if every token were output |

The registered 2.5M cap is likely to stop the run before all 802 variants are done. The worst case is about 3.3M tokens.

## 3. Budget enforcement (verified in code)

- **The guard** is `revision_2026/run_llm_arms.Budget`, used by `study18.py` with `KIND=gpt`.
  - `check()` runs **before** each call and raises once calls ≥ MAX_CALLS or tokens ≥ MAX_TOKENS.
  - `charge()` runs **after** each reply, adding `usage.total_tokens` (input + output + reasoning) and 1 call.
- **Overshoot:** with `WORKERS=6`, at most 6 calls can pass `check()` before a cap registers. That is about 6 × 1.5K ≈ 9K tokens, under $0.02.
- **Account errors** (insufficient quota, credit balance, invalid key) stop all further calls.
- **Retries:** the client retries a failed request up to 2 times (`max_retries=2`). A failed request normally returns no usage and is not charged to the guard. A timeout after the server had already processed the request could be billed without being counted; the risk is small and bounded by 180 s timeouts.
- **⚠ Finding: the caps must be set explicitly.** If `MAX_CALLS` or `MAX_TOKENS` is missing or empty in `outcome_study18/GPT_RUN`, the code falls back to its defaults of **2,600 calls / 4,000,000 tokens**, not the registered values. `GPT_RUN` must therefore state both caps explicitly, and the pre-run check must confirm them.
- **Trigger:** `outcome-study18-gpt.yml` runs on a push of `outcome_study18/GPT_RUN`. It reads STUDY, MAX_CALLS, MAX_TOKENS, ARMS and WORKERS from that file.
- **Arm:** AGENT-GPT, one run, 802 jobs.

## 4. Proposed procedure, if approved (nothing done yet)

1. **The author chooses the cap:** registered (3,000 / 2.5M) or revised (3,000 / 4.0M).
2. **Write `outcome_study18/GPT_RUN`** with explicit `MAX_CALLS`, `MAX_TOKENS` and `WORKERS=6`, with no LIMIT/smoke.
3. **Commit, then pre-run checks:**
   - only GPT_RUN changed;
   - caps equal to the approved values;
   - no open Study 18 run touching the same output files;
   - guard: exactly 1 workflow, `outcome-study18-gpt.yml`.
4. **Push only if all pass.**
5. **After the run:**
   - compare the guard's call and token totals with the OpenAI usage dashboard;
   - report calls, tokens and cost.
6. **Timing:** run it after the Qwen run has finished. Both write into `outcome_study18/`. The Qwen shards commit with rebase, so they can coexist, but serializing them avoids save contention.

Never paste or request the API key; it is a repository secret.
