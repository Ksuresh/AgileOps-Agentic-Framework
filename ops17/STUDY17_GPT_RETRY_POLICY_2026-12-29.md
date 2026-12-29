# Study 17 GPT arms: retry policy for failed decisions (dated operational record, 29 Dec 2026)

**Recorded before any Study 17 GPT decision accuracy was examined.** No GPT decision has been scored, and no oracle comparison of GPT rows has been made. This record changes no registered element.

## Author decision (29 Dec 2026, 10:02 IST)

1. **The two-round stopping criterion is extended to both GPT application evaluations** (17a and 17b). That criterion was approved on 28 Dec at 07:23 IST for repeatedly failing decisions; see `ops17/STUDY17_STOPPING_CRITERION_2026-12-28.md`.
2. **Retries use identical settings:** model `gpt-5.6-luna`, the same reasoning settings, prompts, variants and code.
3. **One policy for all GPT arms and both applications.** B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT and B5-ADR-GPT are treated the same way in 17a and 17b.
4. **Rounds:**
   - first, a normal run (missing keys);
   - then at most **two retry rounds**, covering only the previously failed decisions;
   - **stop early if a retry round recovers no additional valid decision.**
5. **Every failed attempt and the retry history are preserved.** Error rows are kept in `gpt_rows.jsonl`, and each run keeps its own `gpt_budget_<run>.json`.
6. **The cumulative caps hold:** 17a 5,000 calls / 6.5M tokens; 17b 5,000 / 6.5M. Each retry's trigger file states the approved cap minus the usage already recorded (local gate `pregpt.py`). If a round would need more than the remaining budget, separate approval is requested; caps are never raised silently.
7. **Reporting:**
   - completion rates, persistent failures and analysis coverage, per arm and application;
   - the frozen primary analysis and the failures-as-escalation sensitivity side by side.

   **Missing comparator coverage is identified explicitly.** GPT arms have **one run per case**, so a persistently failed GPT decision leaves that decider–case pair with no completed run. The frozen `analyze17.score()` then omits the pair for that decider. This differs from the three-run Qwen arms, where one failed run still leaves two.
8. **JSONDecodeError investigation:** without modifying prompts, response handling or reasoning settings. That means analysis of the recorded data and frozen code only. Any diagnostic API call would need separate approval.
9. **Comparability:** Studies 14–16 handled failed model calls differently. Before Study 17 Amendment 1 item 1, a failed call was replaced by an escalation or a placeholder claim and kept as a completed decision. Study 17 records it as an error, reruns it and never scores it. Failure rates are therefore not directly comparable between Studies 14–16 (which show 0 error rows) and Study 17.

## Execution order (serialized; one GPT workflow run at a time)

1. 17b normal run (in progress).
2. 17a retry round 1.
3. 17b retry round 1.
4. Retry round 2 for each application, if needed and allowed.
5. Injection challenge.
6. Explanation check.
