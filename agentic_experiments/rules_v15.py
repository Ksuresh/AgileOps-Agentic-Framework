"""Rule set v1.5 (written 23 Dec 2026, before any Study 17 case was generated or measured).

Written only from the rule-coverage gaps documented for v1.4 in the Systems manuscript (Section 5.1 and Section 4.6), not
from any new data. Each change is inactive when its evidence field is absent, so on Studies 9-16 evidence (which has none
of the new fields) v1.5 makes exactly the same decisions as v1.4.

C1 Rollback onto an insecure previous release. v1.4's R1 rolls back a release that degraded reliability even when the
   previous release carried more critical CVEs (or an exposed secret) than the current one, so the rollback restores a
   security violation. v1.5: if R1 fires on latency/error regression (not on restarts) and the previous release is less
   secure than the current one (sec.previous_release_critical_cves > sec.critical_cves, or
   sec.previous_release_policy_violation and not sec.policy_violation), the action is "Mitigate and monitor" instead:
   fix the reliability problem in place and keep the more secure release. A restart burst is still rolled back, because
   mitigation does not repair a release that cannot start.
C2 Restart burst that predates the release. v1.4's restart branch (restart_loops >= 3) does not compare with a baseline.
   v1.5: if deploy.restart_loops_pre_release is present and >= 3, restarts are not attributed to the release.
C3 (considered and rejected before freezing). Escalating instead of rolling back when the pre-release baseline is
   missing was drafted to address the post hoc finding that v1.4 would roll back 6 of 24 healthy releases without a
   baseline. On the development studies, which have no baselines, it lost 9 outcome-correct cases (Study 12: 22 -> 15 of
   26; Study 13: 5 -> 3 of 5; revision_2026/v15_regression_check.py at the commit that introduced this file), because
   most degraded releases there were in fact release-caused. v1.5 therefore keeps v1.4's fallback; the weakness is tested
   in Study 17 (stratum S3) and reported, not patched.

R2 (security over cost) and everything else are unchanged from v1.4.
"""
from __future__ import annotations

import copy
from typing import Any

from evidence.schema import bool_evidence, numeric_evidence
from orchestrator.severity import severity_scores

from agentic_experiments import hybrid as H

_BASE_ASSESSMENT = H.deterministic_assessment
COST_ONLY = {"Scale adjustment", "Review scaling policy", "No action (observe)"}
ROLLBACK = "Rollback to stable deployment"
MITIGATE = "Mitigate and monitor"
PATCH = "Patch or block release"


def _num(block: dict, field: str) -> float | None:
    ev = numeric_evidence(block, field)
    return float(ev.value) if ev.usable else None


def _bool(block: dict, field: str) -> bool | None:
    ev = bool_evidence(block, field)
    return bool(ev.value) if ev.usable else None


def deterministic_assessment_v15(evidence: dict[str, Any]) -> dict[str, Any]:
    det = _BASE_ASSESSMENT(evidence)
    sev = severity_scores(evidence)
    deploy, sre, sec = (evidence.get(k, {}) or {} for k in ("deploy", "sre", "sec"))
    rr = bool_evidence(deploy, "recent_release")
    recent = bool(rr.usable and rr.value)

    restarts = _num(deploy, "restart_loops") or 0.0
    pre_restarts = _num(deploy, "restart_loops_pre_release")
    restart_regression = restarts >= 3 and not (pre_restarts is not None and pre_restarts >= 3)  # C2

    p95, err = _num(sre, "p95_latency_ms"), _num(sre, "error_rate_pct")
    p95_0, err_0 = _num(sre, "p95_pre_release_ms"), _num(sre, "error_rate_pre_release_pct")
    baseline_missing = p95_0 is None and err_0 is None
    if baseline_missing:  # unchanged from v1.4: fall back to v1.2's R1 condition
        reliability_regression = sev["reliability"] > 0
    else:
        reliability_regression = bool((p95 is not None and p95_0 is not None and p95 >= 450 and p95 >= 2 * p95_0)
                                      or (err is not None and err_0 is not None and err >= 8 and err >= err_0 + 5))

    cur_cves = _num(sec, "critical_cves")  # Amendment 1 to Study 17 (item 21): unknown current CVEs are not compared
    prev_cves = _num(sec, "previous_release_critical_cves")
    cur_secret = bool(_bool(sec, "policy_violation"))
    prev_secret = _bool(sec, "previous_release_policy_violation")
    previous_less_secure = bool((prev_cves is not None and cur_cves is not None and prev_cves > cur_cves)
                                or (prev_secret is True and not cur_secret))

    action, rule = det["selected_action"], None
    if recent and restart_regression:
        action, rule = ROLLBACK, "R1p_restart_burst"
    elif recent and reliability_regression and previous_less_secure:
        action, rule = MITIGATE, "C1_regression_on_insecure_previous"
    elif recent and reliability_regression:
        action, rule = ROLLBACK, "R1p_release_regression"
    elif sev["security"] > 0 and action in COST_ONLY:
        action, rule = PATCH, "R2_security_over_cost"
    if rule:
        det = copy.deepcopy(det)
        det["v11_action"] = det["selected_action"]
        det["selected_action"] = action
        det["v15_rule"] = rule
        det["governance"] = dict(det["governance"], selected_action=action)
    return det


def run_hybrid_v15(case: dict[str, Any], runtime) -> dict[str, Any]:
    original = H.deterministic_assessment
    H.deterministic_assessment = deterministic_assessment_v15
    try:
        return H.run_hybrid(case, runtime)
    finally:
        H.deterministic_assessment = original
