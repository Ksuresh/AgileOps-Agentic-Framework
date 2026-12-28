# Study 17: operational amendment to the stopping criterion for repeatedly failing decisions (28 Dec 2026)

**Status:** dated, **pre-unblinding operational amendment**, approved by the author on 28 Dec 2026 at 07:23 IST. It is **not part of the originally registered protocol** (`outcome_study17a|b/PROTOCOL.md` and its registered amendments are unchanged). Recorded before any Study 17 comparative result, accuracy or oracle agreement was inspected. Study 17 was still executing: 17a round 7 and 17b round 6 were in progress.

**Context:** the registered protocol (Amendment 1) makes every decision with a failed model call an error row, rerun on resume and never scored. The majority rule uses completed runs (PROTOCOL item 11), with failed runs scored as escalation as a registered sensitivity analysis. No stopping rule for repeated retries was registered. On 28 Dec at 03:57 IST:
- 17a: 106 decision keys had failed at least once; 84 later completed and 22 were pending.
- 17b: 81 had failed at least once; 67 recovered and 14 were pending.
- The pending keys are mostly in the agentic-only arms.
- 0 decider–variant pairs had no completed run.

**Criterion:**
1. Normal resumes continue until only previously failed decisions remain, in each application.
2. Then at most **two additional retry rounds**, at identical experimental settings, applying the same policy to both applications and all arms. The resume logic is already arm-independent: it skips only keys with a completed, error-free row.
3. Stop early if an additional retry round produces **no new valid decisions**.
4. Every failed attempt and its retry history are preserved. Error rows are never deleted.
5. The frozen scoring rules are applied unchanged.
6. The primary analysis and the registered failures-as-escalation sensitivity analysis are reported **side by side**, with any difference in sample coverage stated explicitly. The frozen `analyze17.score()` omits a decider–variant pair with no completed run for that decider only, and the sensitivity analysis includes it.
7. Persistent failures and retry counts are reported **by application and experimental arm**.
8. Failures are not attributed to model reasoning, output parsing or infrastructure unless the evidence supports it.

**Gate:** both applications must complete under this criterion before the final completeness report and the authorisation to unblind. No other methodological change or additional experiment is authorised.
