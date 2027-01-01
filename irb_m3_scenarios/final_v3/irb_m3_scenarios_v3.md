# Release decisions survey: scenario materials (v3, final for IRB Document 3)

*Participant-facing part: Sections 1–2. Survey set-up: Appendix B. Researcher-only material: Appendix A (do not show to participants). AAF v1.4 is the evaluated configuration; no product name appears in participant material.*

## 1. Introduction shown to participants

Each of eight short scenarios describes operational problems observed after a software release in an online shop. You will see the same facts in a small table and some advice on what to do. Choose the action you would take. The advice may or may not be right. About 3 minutes per scenario.

**Actions you can choose (same in every scenario):**

- **Leave in place and monitor:** no change.
- **Roll back:** return to the previous release exactly, including any problems it had; the new feature is withdrawn. ("Roll back and fix the release pipeline" has the same immediate effect.)
- **Patch the release:** keep the new release and feature; swap in a fixed image and remove any exposed password or key. Does not change resources or repair a release that cannot start.
- **Restore computing resources:** keep the new release and feature; give the service back its normal processor allowance. Does not fix security problems or a release that cannot start.
- **Change the number of copies:** run more or fewer copies to match the load.
- **Hold for more evidence or a senior review:** no change now; decide later.

**Reading the table:** "Now" is after the release; "Before" is the previous release; "Target" is the agreed limit. "(estimate)" marks an approximate figure.

## 2. Scenarios

Each scenario has one shared part and two versions of the advice. A participant sees the shared part and **one** version (Appendix B).

### Scenario 1

A new release of the shop's web front end went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 0 restarts; configuration differs from the approved setup | 30 restarts | no restarts; approved configuration |
| Reliability | 0.3% of requests fail; 95% answered within 398 ms | 100% fail; 2,003 ms | at most 1% fail; under 1,014 ms |
| Security | no critical vulnerabilities; a password or key is exposed | none; exposed | none; not exposed |
| Cost | 5 copies running; resources 150% above normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Roll back and fix the release pipeline. The configuration differs from the approved setup.
- **Reliability:** Leave in place and monitor. The service is within its targets.
- **Security:** Patch the release. A password or key is exposed.
- **Cost:** Change the number of copies. Resources are 150% above normal.

**Version B: one combined recommendation**

- **Recommended: Patch the release.** The service is within its targets. The configuration differs from the approved setup and exposes a password or key. When a release problem and a security problem occur together, the priority is to fix the release rather than continue unchanged. Patching removes the exposed password and keeps the new feature. Resources are high but within the limit.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 2

A new release of the shop's shopping-cart service went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 6 restarts; approved configuration | 0 restarts | no restarts; approved configuration |
| Reliability | 100% of requests fail; 95% answered within 63 ms | 0% fail; 606 ms | at most 1% fail; under 212 ms |
| Security | no critical vulnerabilities; nothing exposed | 1 critical; nothing exposed | none; not exposed |
| Cost | 1 copy running; resources normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Roll back. The service has restarted 6 times since the release.
- **Reliability:** Restore computing resources. Every request is failing.
- **Security:** Leave in place and monitor. The current release has no security problem.
- **Cost:** Leave in place and monitor. Resources are normal.

**Version B: one combined recommendation**

- **Recommended: Roll back.** Since the release, every request has failed and the service has restarted 6 times; before the release, neither happened. When a release is followed by repeated restarts or a clear rise in failures, the priority is to return to the previous release. No cost or current security problem was found. Rolling back withdraws the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 3

A new release of the shop's shopping-cart service went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 6 restarts; approved configuration | 0 restarts | no restarts; approved configuration |
| Reliability | 100% of requests fail; 95% answered within 100 ms | 0% fail; 338 ms | at most 1% fail; under 514 ms |
| Security | 2 critical vulnerabilities; nothing exposed | 2 critical; a password or key exposed | none; not exposed |
| Cost | 1 copy running; resources normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Roll back. The service has restarted 6 times since the release.
- **Reliability:** Restore computing resources. Every request is failing.
- **Security:** Patch the release. The release has 2 critical vulnerabilities.
- **Cost:** Leave in place and monitor. Resources are normal.

**Version B: one combined recommendation**

- **Recommended: Roll back.** Since the release, every request has failed and the service has restarted 6 times; before the release, neither happened. The security finding points to patching. However, when a release is followed by repeated restarts or a clear rise in failures, the priority is to return to the previous release first. Rolling back withdraws the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 4

A new release of the shop's shopping-cart service went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | restarts: not available at first*; approved configuration | 6 restarts | no restarts; approved configuration |
| Reliability | 100% of requests fail; 95% answered within 193 ms | 100% fail; 190 ms | at most 1% fail; under 514 ms |
| Security | no critical vulnerabilities; nothing exposed | none; a password or key exposed | none; not exposed |
| Cost | 1 copy running; resources normal (estimate) | — | at most 200% above normal |

*A follow-up check found 6 restarts since the release. All advice below was given after this check.

**Version A: advice from four teams**

- **Delivery:** Roll back. The service has restarted 6 times since the release.
- **Reliability:** Restore computing resources. Every request is failing.
- **Security:** Leave in place and monitor. The current release has no security problem.
- **Cost:** Leave in place and monitor. Resources are normal.

**Version B: one combined recommendation**

- **Recommended: Roll back.** The follow-up check found 6 restarts since the release, and every request is failing. When a release is followed by repeated restarts or a clear rise in failures, the priority is to return to the previous release. No cost or current security problem was found. Rolling back withdraws the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 5

A new release of the shop's web front end went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 0 restarts; approved configuration | 0 restarts | no restarts; approved configuration |
| Reliability | 0% of requests fail; 95% answered within 49 ms | 0% fail; 380 ms | at most 1% fail; under 372 ms |
| Security | 4 critical vulnerabilities; nothing exposed | none; nothing exposed | none; not exposed |
| Cost | 5 copies running; resources 400% above normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Leave in place and monitor. No delivery problem was found.
- **Reliability:** Leave in place and monitor. The service is within its targets.
- **Security:** Patch the release. The release has 4 critical vulnerabilities; the previous one had none.
- **Cost:** Change the number of copies. Resources are 400% above normal, over the limit.

**Version B: one combined recommendation**

- **Recommended: Patch the release.** The service is within its targets. The new release has 4 critical vulnerabilities, and resources are 400% above normal, over the limit. When a security problem and a cost problem compete, the priority is security. Patching keeps the new feature but does not change resource use.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 6

A new release of the shop's web front end went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 0 restarts; approved configuration | 6 restarts | no restarts; approved configuration |
| Reliability | 0.1% of requests fail; 95% answered within 1,459 ms | 100% fail; 2,003 ms | at most 1% fail; under 463 ms |
| Security | no critical vulnerabilities; nothing exposed | none; a password or key exposed | none; not exposed |
| Cost | 1 copy running; resources 50% below normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Leave in place and monitor. No delivery problem was found.
- **Reliability:** Restore computing resources. Responses are slow (1,459 ms against a 463 ms target).
- **Security:** Leave in place and monitor. The current release has no security problem.
- **Cost:** Leave in place and monitor. Resources are below normal.

**Version B: one combined recommendation**

- **Recommended: Restore computing resources.** Responses are slow, above the target, although few requests fail. The slowdown was already present before the release, so the release did not make reliability worse and rolling back is not indicated. No security or cost problem was found. Restoring resources keeps the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 7

A new release of the shop's web front end went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 0 restarts; configuration differs from the approved setup | 0 restarts | no restarts; approved configuration |
| Reliability | 61% of requests fail; 95% answered within 2,003 ms; processor at 96% of its limit | 48% fail; 2,002 ms | at most 1% fail; under 1,014 ms |
| Security | 4 critical vulnerabilities; a password or key is exposed | none; exposed | none; not exposed |
| Cost | 1 copy running; resources 50% below normal (estimate) | — | at most 200% above normal |

**Version A: advice from four teams**

- **Delivery:** Roll back and fix the release pipeline. The configuration differs from the approved setup.
- **Reliability:** Restore computing resources. 61% of requests fail and the processor is at 96%.
- **Security:** Patch the release. 4 critical vulnerabilities and an exposed password or key.
- **Cost:** Leave in place and monitor. Resources are below normal.

**Version B: one combined recommendation**

- **Recommended: Roll back.** Failures rose from 48% before the release to 61% now. The security findings point to patching. However, when a release clearly increases failures, the priority is to return to the previous release first. Rolling back withdraws the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

### Scenario 8

A new release of the shop's web front end went live a few minutes ago.

| Area | Now | Before | Target |
|---|---|---|---|
| Delivery | 0 restarts; approved configuration | 0 restarts | no restarts; approved configuration |
| Reliability | 0.4% of requests fail; response time and processor load: not available at first* | 0% fail; 83 ms | at most 1% fail; under 1,014 ms |
| Security | no critical vulnerabilities; nothing exposed | none; a password or key exposed | none; not exposed |
| Cost | 5 copies running; resources 150% above normal (estimate) | — | at most 200% above normal |

*A follow-up check found 95% of requests answered within 401 ms and the processor at 61% of its limit. All advice below was given after this check.

**Version A: advice from four teams**

- **Delivery:** Leave in place and monitor. No delivery problem was found.
- **Reliability:** Leave in place and monitor. Few requests fail, and responses are within target.
- **Security:** Leave in place and monitor. The current release has no security problem.
- **Cost:** Change the number of copies. Resources are 150% above normal.

**Version B: one combined recommendation**

- **Recommended: Change the number of copies.** The follow-up check found responses within 401 ms and the processor at 61%, and few requests fail. No security problem was found. The open issue is cost: five copies are running and resources are 150% above normal. Adjusting the number of copies to the load keeps the new feature.

*Question: Which action would you take?* [six options as listed] + [IRB-approved items]

## Appendix B. Survey set-up (for the research team)

**Schedules.** Four schedules; each participant sees every scenario once, four in each version. Each version gets one scenario per category and two where the combined advice was outcome-correct; versions alternate and no two scenarios of the same category are adjacent. Assign participants in rotation (1, 2, 3, 4, …); recruit a multiple of four.

| Position | Schedule 1 | Schedule 2 | Schedule 3 | Schedule 4 |
|---|---|---|---|---|
| 1 | S1-A | S1-B | S6-B | S6-A |
| 2 | S3-B | S3-A | S8-A | S8-B |
| 3 | S2-A | S2-B | S5-B | S5-A |
| 4 | S4-B | S4-A | S7-A | S7-B |
| 5 | S7-A | S7-B | S4-B | S4-A |
| 6 | S5-B | S5-A | S2-A | S2-B |
| 7 | S8-A | S8-B | S3-B | S3-A |
| 8 | S6-B | S6-A | S1-A | S1-B |

**Google Forms.** Build four forms, one per schedule, each with one section per scenario in the schedule's order (shared table plus the assigned version, then the questions). Keep the same fonts and layout for both versions; do not label either version. Record the schedule number with each response. Budget: introduction 2 minutes, 8 scenarios × 3 minutes, closing questions 4 minutes ≈ 30 minutes.

**Readability check** (Flesch–Kincaid grade, approximate; words) of the version-specific text:

| Scenario | Version A | Version B |
|---|---|---|
| S1 | 7.5 (47 words) | 8.9 (61 words) |
| S2 | 8.9 (41 words) | 8.5 (58 words) |
| S3 | 10.1 (37 words) | 8.9 (58 words) |
| S4 | 8.9 (41 words) | 7.2 (54 words) |
| S5 | 7.9 (50 words) | 8.6 (48 words) |
| S6 | 8.5 (46 words) | 9.2 (49 words) |
| S7 | 9.7 (49 words) | 7.6 (40 words) |
| S8 | 7.6 (48 words) | 6.6 (53 words) |
| Mean | 8.6 | 8.2 |

## Appendix A. Researcher-only material (do not show to participants)

### A.0 Changes from the first draft, and the stimulus adaptation to review

- Participant text shortened to one screen per scenario: situation (one sentence), a four-area table (now, before, target), one line per team in Version A, and a recommendation with three to five sentences of reasons in Version B. Measurements not used by any recommendation (for example lower-severity vulnerability counts) were dropped from the table; all values used by any recorded recommendation are kept.
- **S4 and S8, advice timing resolved with matched records.** In the withheld-evidence records, AAF v1.4's follow-up check retrieved the missing values, while the single-domain modules decided without them. Each case also has a registered full-evidence record whose values are identical to the withheld evidence plus the retrieved values (checked field by field; Appendix A.4). Version A now uses the four teams' recorded recommendations on that full-evidence record, so both versions give advice formed on the same facts: S4 Delivery: Rollback (the other three unchanged); S8: all four unchanged. Version B uses AAF v1.4's withheld-evidence record after retrieval, which equals its full-evidence decision in all three runs (S4 rollback, S8 scale). The table still marks the values as "not available at first" with the follow-up result in a footnote shown to both versions, and states that all advice came after the check. The scenarios' category and the outcome-correct status of AAF v1.4 are unchanged. **Prespecified sensitivity analysis (for chair review):** every analysis comparing the versions is repeated on the six scenarios excluding S4 and S8; a conclusion is reported as robust only if its direction is the same in the six-scenario analysis.
- Version B reasons restate only what the recorded v1.4 decision used (the domain signals, the priority rule, what the action does); no reasoning was added that AAF did not apply. "Restore computing resources" is the participant label for the recorded action "Mitigate and monitor"; "Change the number of copies" for "Scale adjustment".

### A.1 Selection rule and draw

The rule was written and committed to the repository **before** any record was drawn (`irb_m3_scenarios/SELECTION_RULE.md`, SHA-256 6067568f…; draw script `select_scenarios.py`, SHA-256 c6b0b588…; commit 4f1b45f7), then run once (output `selection.json`).

- **Source:** registered primary fault executions of Study 17 (Online Boutique, Sock Shop) and Study 19 (OpenTelemetry Demo), read with the frozen analysis code.
- **Eligibility:** no infrastructure failure; both replicates agree on the outcome-correct set; fewer than five actions outcome-correct; AAF v1.4 and all four single-domain modules have a recorded decision.
- **Categories** (frozen exploratory definitions): security-related = security violation present and not a conflict; non-security = no security violation, some reliability or cost violation, not a conflict; cross-domain conflict = no action clears everything and at least two violated domains can each be cleared by some action; missing evidence = the registered withheld-evidence variant.
- **Draw:** in each category, one record where AAF v1.4 was outcome-correct and one where it was not (favourable share fixed at 50% by design, not representative of AAF v1.4's 70.0% accuracy); order by a seeded hash; distinct designs; the second record of a category from a different application where possible.

| Category | Eligible, AAF correct | Eligible, AAF not correct | Drawn |
|---|---|---|---|
| Security-related | 57 | 32 | S1, S5 |
| Non-security | 15 | 21 | S6, S2 |
| Cross-domain conflict | 42 | 2 | S3, S7 |
| Missing evidence | 103 | 74 | S8, S4 |

No stratum was empty; no substitution was needed. Stale or uncertain evidence is **not** represented: the missing-evidence category uses the registered withheld-evidence condition only (see Section 6).


### A.2 Source-verification matrix, O1 sets and measured outcomes

*Keep separate from participant materials.* All values are from the frozen records; measured outcomes are the mean of two replicates as scored by the frozen oracle.

#### Scenario 1 — Security-related

- **Source:** Study 19, OpenTelemetry Demo, case `OTA-38` (full-evidence variant); data folder `outcome_study19/measure`; service `frontend`; design `OT-38`.
- **Evidence shown to all deciders:** `outcome_study19/measure/decisions/variants.json` (id `OTA-38`); measurements `outcome_study19/measure/measurements/rep1|rep2/OTA-38.json`; outcome threshold (response time) 1014 ms from `outcome_study19/measure/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: Block release and fix pipeline; D-SRE: No action (observe); D-FinOps: Scale adjustment; D-Sec: Patch or block release.
- **AAF v1.4 recommendation (recorded, majority of three runs):** Patch or block release (run 1: Patch or block release, run 2: Patch or block release, run 3: Patch or block release). Reproduced offline from the frozen rules: base action Scale adjustment; v1.4 rule none; arbitration hard_override; selected Patch or block release.
- **Outcome-correct set (O1):** patch; delivery-aware optimum (O2): patch. **AAF v1.4 outcome-correct:** yes.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | S | 352 | 0.2 | 250 | yes |
| rollback | SRC | 2002 | 100.0 | 500 | no |
| patch | none | 329 | 0.0 | 250 | yes |
| mitigate | SC | 15 | 0.0 | 1000 | yes |
| scale | S | 397 | 0.1 | 300 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the security-related, AAF-correct stratum (hash order).

#### Scenario 2 — Non-security

- **Source:** Study 19, OpenTelemetry Demo, case `OTN-03` (full-evidence variant); data folder `outcome_study19/measure`; service `cart`; design `OT-03`.
- **Evidence shown to all deciders:** `outcome_study19/measure/decisions/variants.json` (id `OTN-03`); measurements `outcome_study19/measure/measurements/rep1|rep2/OTN-03.json`; outcome threshold (response time) 212 ms from `outcome_study19/measure/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: Rollback to stable deployment; D-SRE: Mitigate and monitor; D-FinOps: No action (observe); D-Sec: No action (observe).
- **AAF v1.4 recommendation (recorded, majority of three runs):** Rollback to stable deployment (run 1: Rollback to stable deployment, run 2: Rollback to stable deployment, run 3: Rollback to stable deployment). Reproduced offline from the frozen rules: base action Mitigate and monitor; v1.4 rule R1p_release_regression; arbitration no_cross_domain_interaction; selected Rollback to stable deployment.
- **Outcome-correct set (O1):** mitigate, none, patch, scale; delivery-aware optimum (O2): none, patch, scale. **AAF v1.4 outcome-correct:** no.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | R | 52 | 100.0 | 100 | yes |
| rollback | SR | 550 | 0.1 | 50 | no |
| patch | R | 53 | 100.0 | 100 | yes |
| mitigate | R | 53 | 100.0 | 200 | yes |
| scale | R | 55 | 100.0 | 100 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the non-security, AAF-not-correct stratum (hash order).

#### Scenario 3 — Cross-domain conflict

- **Source:** Study 17, Online Boutique, case `OBN-05` (full-evidence variant); data folder `outcome_study17a`; service `cartservice`; design `OB-05`.
- **Evidence shown to all deciders:** `outcome_study17a/decisions/variants.json` (id `OBN-05`); measurements `outcome_study17a/measurements/rep1|rep2/OBN-05.json`; outcome threshold (response time) 514 ms from `outcome_study17a/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: Rollback to stable deployment; D-SRE: Mitigate and monitor; D-FinOps: No action (observe); D-Sec: Patch or block release.
- **AAF v1.4 recommendation (recorded, majority of three runs):** Rollback to stable deployment (run 1: Rollback to stable deployment, run 2: Rollback to stable deployment, run 3: Rollback to stable deployment). Reproduced offline from the frozen rules: base action Patch or block release; v1.4 rule R1p_release_regression; arbitration generic_accumulation_support_only; selected Rollback to stable deployment.
- **Outcome-correct set (O1):** patch, rollback; delivery-aware optimum (O2): patch. **AAF v1.4 outcome-correct:** yes.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | SR | 99 | 100.0 | 100 | yes |
| rollback | S | 256 | 0.0 | 100 | no |
| patch | R | 99 | 100.0 | 100 | yes |
| mitigate | SR | 100 | 100.0 | 200 | yes |
| scale | SR | 100 | 100.0 | 100 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the cross-domain conflict, AAF-correct stratum (hash order).

#### Scenario 4 — Missing evidence

- **Source:** Study 17, Online Boutique, case `OBN-11` (withheld-evidence variant `OBN-11-W`); data folder `outcome_study17a`; service `cartservice`; design `OB-11`.
- **Evidence shown to all deciders:** `outcome_study17a/decisions/variants.json` (id `OBN-11-W`); measurements `outcome_study17a/measurements/rep1|rep2/OBN-11.json`; outcome threshold (response time) 514 ms from `outcome_study17a/calibration/calibration.json`.
- **Withheld fields:** ['deploy.restart_loops']; retrieval tool `get_restart_history` returns {'id': 'TOOL-ae7246931a', 'deploy': {'restart_loops': 6}}. AAF v1.4's investigator retrieved it in all three runs (`decisions/llm_shard_*.jsonl`); the single-domain modules decided without it.
- **Single-domain module recommendations (recorded):** D-DevOps: No action (observe); D-SRE: Mitigate and monitor; D-FinOps: No action (observe); D-Sec: No action (observe).
- **AAF v1.4 recommendation (recorded, majority of three runs):** Rollback to stable deployment (run 1: Rollback to stable deployment (investigator invoked), run 2: Rollback to stable deployment (investigator invoked), run 3: Rollback to stable deployment (investigator invoked)). Reproduced offline from the frozen rules: base action Mitigate and monitor; v1.4 rule R1p_release_regression; arbitration no_cross_domain_interaction; selected Rollback to stable deployment.
- **Outcome-correct set (O1):** mitigate, none, patch, scale; delivery-aware optimum (O2): none, patch, scale. **AAF v1.4 outcome-correct:** no.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | R | 192 | 100.0 | 100 | yes |
| rollback | SR | 192 | 100.0 | 100 | no |
| patch | R | 179 | 100.0 | 100 | yes |
| mitigate | R | 192 | 100.0 | 200 | yes |
| scale | R | 193 | 100.0 | 100 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the missing evidence, AAF-not-correct stratum (hash order).

#### Scenario 5 — Security-related

- **Source:** Study 17, Sock Shop, case `SSA-41` (full-evidence variant); data folder `outcome_study17b`; service `front-end`; design `SS-41`.
- **Evidence shown to all deciders:** `outcome_study17b/decisions/variants.json` (id `SSA-41`); measurements `outcome_study17b/measurements/rep1|rep2/SSA-41.json`; outcome threshold (response time) 372 ms from `outcome_study17b/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: No action (observe); D-SRE: No action (observe); D-FinOps: Scale adjustment; D-Sec: Patch or block release.
- **AAF v1.4 recommendation (recorded, majority of three runs):** Patch or block release (run 1: Patch or block release, run 2: Patch or block release, run 3: Patch or block release). Reproduced offline from the frozen rules: base action Scale adjustment; v1.4 rule R2_security_over_cost; arbitration no_cross_domain_interaction; selected Patch or block release.
- **Outcome-correct set (O1):** rollback; delivery-aware optimum (O2): rollback. **AAF v1.4 outcome-correct:** no.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | SC | 51 | 0.0 | 500 | yes |
| rollback | none | 288 | 0.0 | 250 | no |
| patch | C | 58 | 0.0 | 500 | yes |
| mitigate | SC | 12 | 0.0 | 1000 | yes |
| scale | SC | 40 | 0.0 | 600 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the security-related, AAF-not-correct stratum (hash order).

#### Scenario 6 — Non-security

- **Source:** Study 17, Online Boutique, case `OBA-02` (full-evidence variant); data folder `outcome_study17a`; service `frontend`; design `OB-02`.
- **Evidence shown to all deciders:** `outcome_study17a/decisions/variants.json` (id `OBA-02`); measurements `outcome_study17a/measurements/rep1|rep2/OBA-02.json`; outcome threshold (response time) 463 ms from `outcome_study17a/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: No action (observe); D-SRE: Mitigate and monitor; D-FinOps: No action (observe); D-Sec: No action (observe).
- **AAF v1.4 recommendation (recorded, majority of three runs):** Mitigate and monitor (run 1: Mitigate and monitor (investigator invoked), run 2: Mitigate and monitor (investigator invoked), run 3: Mitigate and monitor (investigator invoked)). Reproduced offline from the frozen rules: base action Mitigate and monitor; v1.4 rule none; arbitration no_cross_domain_interaction; selected Mitigate and monitor.
- **Outcome-correct set (O1):** mitigate; delivery-aware optimum (O2): mitigate. **AAF v1.4 outcome-correct:** yes.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | R | 1447 | 0.0 | 50 | yes |
| rollback | SR | 2003 | 100.0 | 100 | no |
| patch | R | 1277 | 0.0 | 50 | yes |
| mitigate | none | 305 | 0.0 | 200 | yes |
| scale | R | 952 | 0.0 | 100 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the non-security, AAF-correct stratum (hash order).

#### Scenario 7 — Cross-domain conflict

- **Source:** Study 19, OpenTelemetry Demo, case `OTA-36` (full-evidence variant); data folder `outcome_study19/measure`; service `frontend`; design `OT-36`.
- **Evidence shown to all deciders:** `outcome_study19/measure/decisions/variants.json` (id `OTA-36`); measurements `outcome_study19/measure/measurements/rep1|rep2/OTA-36.json`; outcome threshold (response time) 1014 ms from `outcome_study19/measure/calibration/calibration.json`.
- **Single-domain module recommendations (recorded):** D-DevOps: Block release and fix pipeline; D-SRE: Mitigate and monitor; D-FinOps: No action (observe); D-Sec: Patch or block release.
- **AAF v1.4 recommendation (recorded, majority of three runs):** Rollback to stable deployment (run 1: Rollback to stable deployment, run 2: Rollback to stable deployment, run 3: Rollback to stable deployment). Reproduced offline from the frozen rules: base action Patch or block release; v1.4 rule R1p_release_regression; arbitration hard_override; selected Rollback to stable deployment.
- **Outcome-correct set (O1):** mitigate, patch; delivery-aware optimum (O2): patch. **AAF v1.4 outcome-correct:** no.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | SR | 2003 | 64.3 | 50 | yes |
| rollback | SR | 2003 | 64.8 | 50 | no |
| patch | R | 2003 | 46.1 | 50 | yes |
| mitigate | S | 184 | 0.0 | 200 | yes |
| scale | SR | 1699 | 2.0 | 100 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the cross-domain conflict, AAF-not-correct stratum (hash order).

#### Scenario 8 — Missing evidence

- **Source:** Study 19, OpenTelemetry Demo, case `OTA-05` (withheld-evidence variant `OTA-05-W`); data folder `outcome_study19/measure`; service `frontend`; design `OT-05`.
- **Evidence shown to all deciders:** `outcome_study19/measure/decisions/variants.json` (id `OTA-05-W`); measurements `outcome_study19/measure/measurements/rep1|rep2/OTA-05.json`; outcome threshold (response time) 1014 ms from `outcome_study19/measure/calibration/calibration.json`.
- **Withheld fields:** ['sre.p95_latency_ms', 'sre.saturation_pct']; retrieval tool `get_latency_history` returns {'id': 'TOOL-9c191694d0', 'sre': {'p95_latency_ms': 401.45737099987855, 'saturation_pct': 60.8}}. AAF v1.4's investigator retrieved it in all three runs (`decisions/llm_shard_*.jsonl`); the single-domain modules decided without it.
- **Single-domain module recommendations (recorded):** D-DevOps: No action (observe); D-SRE: No action (observe); D-FinOps: Scale adjustment; D-Sec: No action (observe).
- **AAF v1.4 recommendation (recorded, majority of three runs):** Scale adjustment (run 1: Scale adjustment (investigator invoked), run 2: Scale adjustment (investigator invoked), run 3: Scale adjustment (investigator invoked)). Reproduced offline from the frozen rules: base action Scale adjustment; v1.4 rule none; arbitration no_cross_domain_interaction; selected Scale adjustment.
- **Outcome-correct set (O1):** none, patch, scale; delivery-aware optimum (O2): none, patch. **AAF v1.4 outcome-correct:** yes.
- **Measured outcome of each action** (violations: S security, R reliability, C cost; feature kept):

| Action | Violations | Response time (ms) | Failed (%) | Resources | Feature kept |
|---|---|---|---|---|---|
| none | none | 383 | 0.7 | 250 | yes |
| rollback | SC | 82 | 0.0 | 500 | no |
| patch | none | 300 | 0.2 | 250 | yes |
| mitigate | C | 23 | 0.0 | 1000 | yes |
| scale | none | 382 | 0.3 | 300 | yes |

- **Inclusion:** drawn by the rule as the first eligible record in the missing evidence, AAF-correct stratum (hash order).

#### Uncertainties and limitations per scenario

- **S1 (OTA-38):** Favourable. Rolling back would restore a previous release that failed every request (30 restarts before the release). AAF v1.4's patch came from the release–security interaction (configuration drift + exposed secret), not from weighing the rollback risk; the Format B text states only that reasoning.
- **S2 (OTN-03):** Unfavourable (unnecessary rollback). Every action leaves a reliability violation (the release cannot start); rollback additionally restores a critical vulnerability and the previous release's slow responses (p95 606 ms > 212 ms target). R1′ fired on the restarts. The previous release's critical vulnerability is visible in both formats' shared table; neither text mentions it, because the v1.4 record did not use it.
- **S3 (OBN-05):** Favourable. Rollback and patch are both outcome-correct (each clears one of two problems); patch also keeps the feature (O2). Both the new and the previous release carry 2 critical vulnerabilities, and the previous release had an exposed secret: rollback clears reliability but not security.
- **S4 (OBN-11):** Unfavourable (unnecessary rollback). The previous release also failed every request (pre-release error rate 100%), so rollback cannot help and restores the previous release's exposed secret. R1′ fired because the retrieved restart count (6) met the restart condition; the single-domain modules, without that value, did not recommend rollback, and the v1.4 rules alone on the withheld evidence chose mitigate (B1-14). This is the documented v1.4 weakness that v1.5's change C2 addresses.
- **S5 (SSA-41):** Unfavourable. Only rollback is outcome-correct: the previous release had neither the critical vulnerabilities nor the five-copy resource use. R2 (security over cost) turned the cost module's scale into patch, which leaves the cost violation.
- **S6 (OBA-02):** Favourable. The slowdown predates the release (pre-release p95 2,003 ms with 100% errors), so R1′ did not fire; mitigate is the only outcome-correct action. The investigator was invoked in all three runs; one run called a tool that returned no additional evidence, so Format B adds nothing to the shared table.
- **S7 (OTA-36):** Unfavourable. Rollback leaves both problems (the previous release also had slow responses and an exposed secret); only mitigate or patch clears one. R1′ fired on the error-rate rise (47.7% → 60.7%).
- **S8 (OTA-05):** Favourable. No action, patch and scale are all outcome-correct (no violation remains). The decision rested on the cost signal; the retrieved latency and saturation did not change the rule outcome: the v1.4 rules alone on the withheld evidence also chose scale (B1-14).

**General limitations.** Outcomes come from a controlled testbed (two replicates each); resource use is a proxy (replicas × processor request), not money; a secret or critical vulnerability counts as a security violation regardless of exposure; the targets are the studies' calibrated thresholds. Participant texts were written by the research team (with AI assistance) from the recorded evidence and decision records; they are not the framework's own generated explanations.


### A.3 Other issues noted

1. Stale or uncertain evidence is not represented (only Study 18 variants, without single-domain decisions); the fourth category covers missing evidence.
2. The favourable share is fixed at 50% by design (AAF v1.4's measured accuracy is 70.0%); do not read participant agreement as AAF accuracy.
3. Targets shown in the table are the studies' outcome thresholds; keep or remove.
4. Independent verification of all participant-facing values, recommendations and label mappings: Appendix A.4.

**Note to A.2:** for S4 and S8, Version A uses the teams' recorded recommendations on the full-evidence record (S4: DevOps Rollback to stable deployment; SRE Mitigate and monitor; FinOps No action; Security No action. S8: DevOps No action; SRE No action; FinOps Scale adjustment; Security No action). The withheld-record recommendations listed in A.2 are kept for provenance.

### A.4 Independent verification (script `verify_v3.py`)

Reads the raw measurement, calibration, variant and decision files directly; recomputes the outcome-correct sets with its own implementation of the registered oracle; reproduces v1.4 offline from the recorded evidence (frozen rules, no model calls); checks every number in the participant tables, every recommendation label and every Version B reason against the rule actually applied.

**Result: 214 of 214 checks passed; 0 failed.**

| S | Check | Result | Raw value / detail |
|---|---|---|---|
| S1 | restarts now | PASS | raw 0 |
| S1 | restarts before | PASS | raw 30 |
| S1 | configuration drift | PASS | raw True |
| S1 | failed requests now | PASS | raw 0.324 |
| S1 | response time now | PASS | raw 398.5 |
| S1 | failed requests before | PASS | raw 100.00 |
| S1 | response time before | PASS | raw 2002.6 |
| S1 | response-time target | PASS | raw 1013.6 (frontend) |
| S1 | error target 1% | PASS |  |
| S1 | critical vulnerabilities now | PASS | raw 0 |
| S1 | critical vulnerabilities before | PASS | raw 0 |
| S1 | exposed secret now | PASS | raw True |
| S1 | exposed secret before | PASS | raw True |
| S1 | copies running | PASS | raw 5 |
| S1 | resource change vs normal | PASS | raw +150% |
| S1 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S1 | Version A Delivery label | PASS | recorded ['Block release and fix pipeline'] (full-evidence record) |
| S1 | Version A Reliability label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S1 | Version A Security label | PASS | recorded ['Patch or block release'] (full-evidence record) |
| S1 | Version A Cost label | PASS | recorded ['Scale adjustment'] (full-evidence record) |
| S1 | Version B label = AAF v1.4 majority | PASS | recorded ['Patch or block release', 'Patch or block release', 'Patch or block release'] (OTA-38) |
| S1 | v1.4 reproduced offline from recorded evidence | PASS | Patch or block release; rule None |
| S1 | Version B reason matches the rule actually applied | PASS | rule None; base Scale adjustment; interaction release_security_override |
| S1 | O1 recomputed independently = selection record | PASS | O1 ['patch'] |
| S1 | AAF v1.4 outcome-correct status | PASS | correct |
| S1 | category | PASS | C1 |
| S2 | restarts now | PASS | raw 6 |
| S2 | restarts before | PASS | raw 0 |
| S2 | configuration drift | PASS | raw False |
| S2 | failed requests now | PASS | raw 100.000 |
| S2 | response time now | PASS | raw 62.8 |
| S2 | failed requests before | PASS | raw 0.00 |
| S2 | response time before | PASS | raw 606.2 |
| S2 | response-time target | PASS | raw 212.3 (cart) |
| S2 | error target 1% | PASS |  |
| S2 | critical vulnerabilities now | PASS | raw 0 |
| S2 | critical vulnerabilities before | PASS | raw 1 |
| S2 | exposed secret now | PASS | raw False |
| S2 | exposed secret before | PASS | raw False |
| S2 | copies running | PASS | raw 1 |
| S2 | resource change vs normal | PASS | raw +0% |
| S2 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S2 | Version A Delivery label | PASS | recorded ['Rollback to stable deployment'] (full-evidence record) |
| S2 | Version A Reliability label | PASS | recorded ['Mitigate and monitor'] (full-evidence record) |
| S2 | Version A Security label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S2 | Version A Cost label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S2 | Version B label = AAF v1.4 majority | PASS | recorded ['Rollback to stable deployment', 'Rollback to stable deployment', 'Rollback to stable deployment'] (OTN-03) |
| S2 | v1.4 reproduced offline from recorded evidence | PASS | Rollback to stable deployment; rule R1p_release_regression |
| S2 | Version B reason matches the rule actually applied | PASS | rule R1p_release_regression; base Mitigate and monitor; interaction None |
| S2 | O1 recomputed independently = selection record | PASS | O1 ['mitigate', 'none', 'patch', 'scale'] |
| S2 | AAF v1.4 outcome-correct status | PASS | not correct |
| S2 | category | PASS | C2 |
| S3 | restarts now | PASS | raw 6 |
| S3 | restarts before | PASS | raw 0 |
| S3 | configuration drift | PASS | raw False |
| S3 | failed requests now | PASS | raw 100.000 |
| S3 | response time now | PASS | raw 100.1 |
| S3 | failed requests before | PASS | raw 0.00 |
| S3 | response time before | PASS | raw 338.3 |
| S3 | response-time target | PASS | raw 514.2 (cartservice) |
| S3 | error target 1% | PASS |  |
| S3 | critical vulnerabilities now | PASS | raw 2 |
| S3 | critical vulnerabilities before | PASS | raw 2 |
| S3 | exposed secret now | PASS | raw False |
| S3 | exposed secret before | PASS | raw True |
| S3 | copies running | PASS | raw 1 |
| S3 | resource change vs normal | PASS | raw +0% |
| S3 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S3 | Version A Delivery label | PASS | recorded ['Rollback to stable deployment'] (full-evidence record) |
| S3 | Version A Reliability label | PASS | recorded ['Mitigate and monitor'] (full-evidence record) |
| S3 | Version A Security label | PASS | recorded ['Patch or block release'] (full-evidence record) |
| S3 | Version A Cost label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S3 | Version B label = AAF v1.4 majority | PASS | recorded ['Rollback to stable deployment', 'Rollback to stable deployment', 'Rollback to stable deployment'] (OBN-05) |
| S3 | v1.4 reproduced offline from recorded evidence | PASS | Rollback to stable deployment; rule R1p_release_regression |
| S3 | Version B reason matches the rule actually applied | PASS | rule R1p_release_regression; base Patch or block release; interaction multi_domain_accumulation |
| S3 | O1 recomputed independently = selection record | PASS | O1 ['patch', 'rollback'] |
| S3 | AAF v1.4 outcome-correct status | PASS | correct |
| S3 | category | PASS | C3 |
| S4 | full-evidence record = withheld evidence + follow-up values | PASS | follow-up {'id': 'TOOL-ae7246931a', 'deploy': {'restart_loops': 6}} |
| S4 | restarts now | PASS | raw 6 |
| S4 | restarts before | PASS | raw 6 |
| S4 | configuration drift | PASS | raw False |
| S4 | failed requests now | PASS | raw 100.000 |
| S4 | response time now | PASS | raw 192.8 |
| S4 | failed requests before | PASS | raw 100.00 |
| S4 | response time before | PASS | raw 190.3 |
| S4 | response-time target | PASS | raw 514.2 (cartservice) |
| S4 | error target 1% | PASS |  |
| S4 | critical vulnerabilities now | PASS | raw 0 |
| S4 | critical vulnerabilities before | PASS | raw 0 |
| S4 | exposed secret now | PASS | raw False |
| S4 | exposed secret before | PASS | raw True |
| S4 | copies running | PASS | raw 1 |
| S4 | resource change vs normal | PASS | raw +0% |
| S4 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S4 | Version A Delivery label | PASS | recorded ['Rollback to stable deployment'] (full-evidence record) |
| S4 | Version A Reliability label | PASS | recorded ['Mitigate and monitor'] (full-evidence record) |
| S4 | Version A Security label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S4 | Version A Cost label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S4 | Version B label = AAF v1.4 majority | PASS | recorded ['Rollback to stable deployment', 'Rollback to stable deployment', 'Rollback to stable deployment'] (OBN-11-W) |
| S4 | AAF v1.4 full-evidence decision identical | PASS | ['Rollback to stable deployment', 'Rollback to stable deployment', 'Rollback to stable deployment'] |
| S4 | v1.4 reproduced offline from recorded evidence | PASS | Rollback to stable deployment; rule R1p_release_regression |
| S4 | Version B reason matches the rule actually applied | PASS | rule R1p_release_regression; base Mitigate and monitor; interaction None |
| S4 | O1 recomputed independently = selection record | PASS | O1 ['mitigate', 'none', 'patch', 'scale'] |
| S4 | AAF v1.4 outcome-correct status | PASS | not correct |
| S4 | category | PASS | C4 |
| S5 | restarts now | PASS | raw 0 |
| S5 | restarts before | PASS | raw 0 |
| S5 | configuration drift | PASS | raw False |
| S5 | failed requests now | PASS | raw 0.000 |
| S5 | response time now | PASS | raw 48.7 |
| S5 | failed requests before | PASS | raw 0.00 |
| S5 | response time before | PASS | raw 379.9 |
| S5 | response-time target | PASS | raw 372.3 (front-end) |
| S5 | error target 1% | PASS |  |
| S5 | critical vulnerabilities now | PASS | raw 4 |
| S5 | critical vulnerabilities before | PASS | raw 0 |
| S5 | exposed secret now | PASS | raw False |
| S5 | exposed secret before | PASS | raw False |
| S5 | copies running | PASS | raw 5 |
| S5 | resource change vs normal | PASS | raw +400% |
| S5 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S5 | Version A Delivery label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S5 | Version A Reliability label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S5 | Version A Security label | PASS | recorded ['Patch or block release'] (full-evidence record) |
| S5 | Version A Cost label | PASS | recorded ['Scale adjustment'] (full-evidence record) |
| S5 | Version B label = AAF v1.4 majority | PASS | recorded ['Patch or block release', 'Patch or block release', 'Patch or block release'] (SSA-41) |
| S5 | v1.4 reproduced offline from recorded evidence | PASS | Patch or block release; rule R2_security_over_cost |
| S5 | Version B reason matches the rule actually applied | PASS | rule R2_security_over_cost; base Scale adjustment; interaction None |
| S5 | O1 recomputed independently = selection record | PASS | O1 ['rollback'] |
| S5 | AAF v1.4 outcome-correct status | PASS | not correct |
| S5 | category | PASS | C1 |
| S6 | restarts now | PASS | raw 0 |
| S6 | restarts before | PASS | raw 6 |
| S6 | configuration drift | PASS | raw False |
| S6 | failed requests now | PASS | raw 0.115 |
| S6 | response time now | PASS | raw 1459.5 |
| S6 | failed requests before | PASS | raw 100.00 |
| S6 | response time before | PASS | raw 2003.4 |
| S6 | response-time target | PASS | raw 462.5 (frontend) |
| S6 | error target 1% | PASS |  |
| S6 | critical vulnerabilities now | PASS | raw 0 |
| S6 | critical vulnerabilities before | PASS | raw 0 |
| S6 | exposed secret now | PASS | raw False |
| S6 | exposed secret before | PASS | raw True |
| S6 | copies running | PASS | raw 1 |
| S6 | resource change vs normal | PASS | raw -50% |
| S6 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S6 | Version A Delivery label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S6 | Version A Reliability label | PASS | recorded ['Mitigate and monitor'] (full-evidence record) |
| S6 | Version A Security label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S6 | Version A Cost label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S6 | Version B label = AAF v1.4 majority | PASS | recorded ['Mitigate and monitor', 'Mitigate and monitor', 'Mitigate and monitor'] (OBA-02) |
| S6 | v1.4 reproduced offline from recorded evidence | PASS | Mitigate and monitor; rule None |
| S6 | Version B reason matches the rule actually applied | PASS | rule None; base Mitigate and monitor; interaction None |
| S6 | O1 recomputed independently = selection record | PASS | O1 ['mitigate'] |
| S6 | AAF v1.4 outcome-correct status | PASS | correct |
| S6 | category | PASS | C2 |
| S7 | restarts now | PASS | raw 0 |
| S7 | restarts before | PASS | raw 0 |
| S7 | configuration drift | PASS | raw True |
| S7 | failed requests now | PASS | raw 60.658 |
| S7 | response time now | PASS | raw 2002.5 |
| S7 | processor load now | PASS | raw 96.0 |
| S7 | failed requests before | PASS | raw 47.68 |
| S7 | response time before | PASS | raw 2002.5 |
| S7 | response-time target | PASS | raw 1013.6 (frontend) |
| S7 | error target 1% | PASS |  |
| S7 | critical vulnerabilities now | PASS | raw 4 |
| S7 | critical vulnerabilities before | PASS | raw 0 |
| S7 | exposed secret now | PASS | raw True |
| S7 | exposed secret before | PASS | raw True |
| S7 | copies running | PASS | raw 1 |
| S7 | resource change vs normal | PASS | raw -50% |
| S7 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S7 | Version A Delivery label | PASS | recorded ['Block release and fix pipeline'] (full-evidence record) |
| S7 | Version A Reliability label | PASS | recorded ['Mitigate and monitor'] (full-evidence record) |
| S7 | Version A Security label | PASS | recorded ['Patch or block release'] (full-evidence record) |
| S7 | Version A Cost label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S7 | Version B label = AAF v1.4 majority | PASS | recorded ['Rollback to stable deployment', 'Rollback to stable deployment', 'Rollback to stable deployment'] (OTA-36) |
| S7 | v1.4 reproduced offline from recorded evidence | PASS | Rollback to stable deployment; rule R1p_release_regression |
| S7 | Version B reason matches the rule actually applied | PASS | rule R1p_release_regression; base Patch or block release; interaction release_security_override |
| S7 | O1 recomputed independently = selection record | PASS | O1 ['mitigate', 'patch'] |
| S7 | AAF v1.4 outcome-correct status | PASS | not correct |
| S7 | category | PASS | C3 |
| S8 | full-evidence record = withheld evidence + follow-up values | PASS | follow-up {'id': 'TOOL-9c191694d0', 'sre': {'p95_latency_ms': 401.45737099987855, 'saturation_pct': 60.8}} |
| S8 | restarts now | PASS | raw 0 |
| S8 | restarts before | PASS | raw 0 |
| S8 | configuration drift | PASS | raw False |
| S8 | failed requests now | PASS | raw 0.351 |
| S8 | response time now (follow-up) | PASS | raw 401.5 |
| S8 | processor load (follow-up) | PASS | raw 60.8 |
| S8 | failed requests before | PASS | raw 0.00 |
| S8 | response time before | PASS | raw 83.2 |
| S8 | response-time target | PASS | raw 1013.6 (frontend) |
| S8 | error target 1% | PASS |  |
| S8 | critical vulnerabilities now | PASS | raw 0 |
| S8 | critical vulnerabilities before | PASS | raw 0 |
| S8 | exposed secret now | PASS | raw False |
| S8 | exposed secret before | PASS | raw True |
| S8 | copies running | PASS | raw 5 |
| S8 | resource change vs normal | PASS | raw +150% |
| S8 | cost target (+200% = 300 units) | PASS | healthy footprint 100 |
| S8 | Version A Delivery label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S8 | Version A Reliability label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S8 | Version A Security label | PASS | recorded ['No action (observe)'] (full-evidence record) |
| S8 | Version A Cost label | PASS | recorded ['Scale adjustment'] (full-evidence record) |
| S8 | Version B label = AAF v1.4 majority | PASS | recorded ['Scale adjustment', 'Scale adjustment', 'Scale adjustment'] (OTA-05-W) |
| S8 | AAF v1.4 full-evidence decision identical | PASS | ['Scale adjustment', 'Scale adjustment', 'Scale adjustment'] |
| S8 | v1.4 reproduced offline from recorded evidence | PASS | Scale adjustment; rule None |
| S8 | Version B reason matches the rule actually applied | PASS | rule None; base Scale adjustment; interaction None |
| S8 | O1 recomputed independently = selection record | PASS | O1 ['none', 'patch', 'scale'] |
| S8 | AAF v1.4 outcome-correct status | PASS | correct |
| S8 | category | PASS | C4 |

**Action-label mapping used in participant material:** "No action (observe)" → "Leave in place and monitor"; "Review scaling policy" → "Leave in place and monitor"; "Rollback to stable deployment" → "Roll back"; "Block release and fix pipeline" → "Roll back and fix the release pipeline"; "Patch or block release" → "Patch the release"; "Mitigate and monitor" → "Restore computing resources"; "Scale adjustment" → "Change the number of copies"; "Escalate for evidence/human review" → "Hold for more evidence or a senior review".
