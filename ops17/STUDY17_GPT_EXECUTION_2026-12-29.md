# Study 17: execution of the registered GPT-5.6 Luna arms after unblinding (record, 29 Dec 2026)

**Dated operational record. It changes no registered element.** It is not an amendment to any hypothesis, decider, prompt, model, oracle, scoring rule or statistical correction.

## Author decision (29 Dec 2026, 08:59 IST)

1. Complete the four registered Study 17 GPT decider arms (B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT, B5-ADR-GPT), the pre-decision evidence prompt-injection challenge (AAF-14-GPT, B6-14E-AD-GPT) and the explanation evaluation, at their frozen settings.
2. Revised operational budget caps, approved under Amendment 3 item 7 and Amendment 5 item 7 (caps "revised at the GPT checkpoint, with the author's approval"):

   | Item | Calls | Tokens |
   |---|---|---|
   | Study 17a GPT deciders | 5,000 | 6,500,000 |
   | Study 17b GPT deciders | 5,000 | 6,500,000 |
   | Injection challenge | 1,600 | 2,500,000 |
   | Explanation check | registered call constraints (none defined) | 5,000,000 |

3. **Timing disclosure.** These runs take place **after** the Study 17 Qwen-arm results were unblinded (29 Dec 2026, 06:50 IST) and reviewed.
   - Their prompts, model (`gpt-5.6-luna`), reasoning settings, variants and scoring are those frozen before any Study 17 data existed (`outcome_study/decide17.py`, `outcome_study/checks17.py`, `revision_2026/run_llm_arms.py`; workflows committed 23 Dec 2026 in 7934a37).
   - Nothing in them can be tuned to the observed results.
   - Their results are reported whatever their direction, and all original findings are preserved.
4. The original hypotheses, the primary decider (AAF-14), the scoring and the registered statistical correction are retained.
   - When the GPT results exist, the complete registered comparisons are recomputed with the frozen `analyze17.py`, including H17.3 with Holm over 6, kill switch 6c and the B5-ADR-GPT reasoning control.
   - The earlier output, in which the GPT arms counted as p = 1, is kept in the history.

## Operational safeguards

- **Caps written explicitly.** Each run's trigger file states MAX_CALLS and MAX_TOKENS. Unset values would fall back to code defaults (2,600 calls / 4.0M tokens), so a cap is never left unset.
- **Cumulative enforcement across resumes.** Before every run or resume, a local gate sums the usage already recorded by earlier runs of the same item:
  - decider runs: their `gpt_budget_<run>.json` files;
  - injection runs: the "budget:" line in their run logs.

  The trigger file must state the approved cap minus that usage, otherwise nothing is pushed. A run that ends without a usage record is escalated before any resume.
- **Gate checks:** serialized commit; only the trigger file changed; expected STUDY/KIND; no LIMIT; no open run of the same workflow; trigger guard exactly 1 workflow. The push happens only if the gate's exit status is 0.
- **Serial execution:** 17a deciders, then 17b deciders, then injection, then explanations. They are independent of the running Study 18 Qwen run (different output folders).
- **Reported after each run:** guard totals (calls, tokens, cost at $0.20 / $1.20 per 1M input / output tokens) and any overshoot. The user checks the account usage dashboard against the guard totals.

## Explanation check: operational limitation found before execution

`outcome_study/checks17.py` reads its token cap from `EXPL_MAX_TOKENS` (default 2,000,000). The frozen workflow `outcome-checks17.yml` passes only KIND, MAX_CALLS, MAX_TOKENS, ARMS and WORKERS from `CHECKS_RUN`. So **the approved 5.0M explanation cap cannot be applied through the frozen workflow**: the run would use the 2.0M default. The explanation runner also starts a new timestamped output folder on every run, so it cannot resume. A run stopped at 2.0M would have to be redone in full.

The explanation check is therefore **not started** until the author decides between:
- (a) an operational copy of the checks workflow that also forwards `EXPL_MAX_TOKENS` (a new file; frozen code unchanged; validated before use);
- (b) running at the registered 2.0M default and reporting a possible partial result.
