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
