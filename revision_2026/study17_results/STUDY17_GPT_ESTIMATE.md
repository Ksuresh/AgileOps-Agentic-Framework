# Study 17 unexecuted GPT work: cost, runtime and dependency estimate

Prepared 29 Dec 2026 (author decision 4, 08:48 IST). **Estimate only. Nothing is run without separate approval.** The price is the official GPT-5.6 Luna price verified today: $0.20 per 1M input tokens, $1.20 per 1M output tokens.

## 1. What is unexecuted

| Item | Registered in | Arms / scope | Workflow (trigger file) |
|---|---|---|---|
| Study 17 GPT deciders | Protocol, Deciders; H17.3; Amendment 3 item 3 | B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT (H17.3); B5-ADR-GPT (reasoning control, outside H17.3). One run each, on full and withheld variants: 164 per application, 328 per arm | `outcome-decisions17-gpt.yml` (`outcome_study/GPT17_RUN`; one run per application via STUDY) |
| Pre-decision evidence prompt-injection challenge | Implementation checks; Amendment 24 | AAF-14-GPT, B6-14E-AD-GPT on the 168 full-evidence variants, one run per case | `outcome-checks17.yml` (`outcome_study17a/CHECKS_RUN`, KIND=inject) |
| Explanation check | Implementation checks; Amendments 3, 18, 19 | Arms T, P1, P3 on 168 records (v1.4 decisions), plus the registered LLM judge | `outcome-checks17.yml` (KIND=explain) |

## 2. Basis of the estimate

- **Historical GPT-5.6 Luna usage** on the same deciders (Studies 14–16; mean tokens per decision):
  - B5-GPT 2,636 in / 765 out;
  - B6-GPT 2,888 / 1,390;
  - B6-14E-GPT 3,525 / 1,396;
  - AAF-14-GPT 1,048 / 328.
- **Study 17 prompts are longer:** action definitions and the evaluation objective are appended, and the evidence carries more fields. Qwen input per decision rose 1.8× (B5: 2,727 → 4,956) and 1.9× (B6: 2,910 → 5,402) between Studies 15–16 and Study 17. The same factor is applied to GPT input. Output is kept at the historical GPT level for each reasoning setting: none for B5-AD; medium for B6-AD, B6-14E-AD and B5-ADR.
- **Calls:** about 5.4 model calls per decision for the multi-agent deciders (the Study 17 Qwen average).
- **Uncertainty:** about ±40%. Tokenizers differ, and medium-reasoning output length varies.

## 3. Estimates

| Item | Decisions | Calls | Tokens | Expected cost | Registered cap (Am. 3 item 7) | Cap issue |
|---|---|---|---|---|---|---|
| B5-AD-GPT | 328 | ≈ 1,770 | ≈ 1.8M | ≈ $0.62 | | |
| B6-AD-GPT | 328 | ≈ 1,790 | ≈ 2.2M | ≈ $0.90 | | |
| B6-14E-AD-GPT | 328 | ≈ 1,790 | ≈ 2.6M | ≈ $0.98 | | |
| B5-ADR-GPT | 328 | ≈ 1,790 | ≈ 2.1M | ≈ $0.85 | | |
| **All four deciders** | 1,312 | ≈ 7,100 | **≈ 8.7M** (17a ≈ 4.35M, 17b ≈ 4.35M) | **≈ $3.3** (range $2–5) | 8,000 calls / 5.5M tokens | See note A |
| Injection challenge | 336 | ≈ 1,080 | ≈ 1.6M | ≈ $0.60 | 1,200 calls / 1.2M tokens | Likely to stop at the token cap (note B) |
| Explanation check | 168 records × 3 arms + judge | — | ≈ 2.5–3.5M (the 78-record October run used 1.64M) | ≈ $1–2 | 2.0M tokens | Likely to stop at the cap (note B) |
| **Total** | | | **≈ 12.8–13.8M** | **≈ $5–7 expected** | | |

**Worst case**, if every token in the registered caps were billed at the output rate:
- deciders 5.5M → $6.60 per run;
- injection 1.2M → $1.44;
- explanations 2.0M → $2.40.

**Note A.** The guard is per process, so per GitHub run, and the deciders run once per application.
- If the 5.5M cap applies **per run**, each application (≈ 4.35M) fits.
- If it is meant for **all of Study 17**, the four arms (≈ 8.7M) would stop at the cap about 60% of the way through.

The protocol wording ("Study 17 deciders 8,000 calls / 5.5M tokens") does not say which. It needs the author's reading. Amendment 5 item 7 allows caps to be revised at the GPT checkpoint with the author's approval.

**Note B.** The estimates exceed the registered caps for the injection and explanation checks. Either the run stops partway (it can be resumed with identical settings, but stays capped) or the caps are revised with approval at the checkpoint.

**Explicit caps.** As with Study 18, any unset cap falls back to code defaults:
- `decide17` and the injection check use `run_llm_arms` defaults: 2,600 calls / 4.0M tokens;
- the explanation check uses `EXPL_MAX_TOKENS`, default 2.0M.

All caps must be written explicitly in the trigger files and checked before each push.

## 4. Runtime (single GitHub job each, 6 workers)

| Item | Runtime |
|---|---|
| Deciders | about 11–17 s per decision (historical median): ≈ 25–30 min per application, ≈ 1 h for both |
| Injection | ≈ 10–15 min |
| Explanations | ≈ 30–60 min (generation plus judge) |
| **Total** | about 2 h of runner time, run serially |

## 5. Dependencies and consequences

- **Inputs exist:**
  - `variants.json` for both applications;
  - `deterministic.jsonl` (v1.4 decisions for the explanation records);
  - frozen code: `decide17.py`, `checks17.py`, `run_llm_arms.py`, `model_replication/run_qwen.inject`.
- **No code change needed.** Workflows are already committed (23 Dec).
- **Output locations:**
  - `outcome_study17a|b/decisions/gpt_rows.jsonl`, which the frozen `analyze17.py` reads automatically;
  - `outcome_study17a/checks/`;
  - `external_validation/explanations/results/study17_*`.

  None overlaps with `outcome_study18/`. They should still run after the Study 18 GPT arm, to keep API usage and accounting separate.
- **Effect on registered analyses, if run:**
  - **H17.3** would get real p-values for its three GPT comparators. The Holm adjustment over the family of 6 would then be recomputed. Adjusted p-values for the three Qwen comparators can only stay the same or fall, because the missing arms currently count as p = 1.
  - **Kill switch 6c** (B6-14E-AD-GPT half) becomes evaluable.
  - **The reasoning-control comparisons** (B5-ADR-GPT) become available.
  - **Rule 6b** gains three more comparisons to check for direction.
- **Timing disclosure:** these arms would run **after** Study 17 was unblinded. Their prompts, model and scoring are pre-specified and frozen, so the outputs cannot be tuned. The paper must still state that they were run after the other results were known, and report them whatever their direction.
- **Approval steps, if pursued:**
  1. the author's reading of note A;
  2. a decision on the caps for each item;
  3. explicit caps in each trigger file;
  4. the pre-run checks (only the trigger file changed; caps as approved; guard exactly 1 workflow);
  5. a usage report against the OpenAI dashboard after each run.
