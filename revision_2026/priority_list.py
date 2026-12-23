"""Frozen four-step priority lists (Study 17 deciders PL-B and PL). The functions below are copied verbatim from
revision_2026/round3_analyses.py (commit 2c88b4a), where they were specified post hoc on Studies 14-16;
revision_2026/test_priority_list.py checks that both give identical actions on every Studies 9-16 variant.
PL-B (with baseline): recent release and (restarts >= 3 or regression against the pre-release baseline) -> rollback;
else material security -> patch; else material reliability -> mitigate; else material cost -> scale; else observe.
Without a pre-release baseline PL-B finds no regression. PL (without baseline) rolls back after any recent release with
material reliability."""
from __future__ import annotations

LABEL = {"rollback": "Rollback to stable deployment", "patch": "Patch or block release", "mitigate": "Mitigate and monitor",
         "scale": "Scale adjustment", "none": "No action (observe)"}


def _n(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def features(ev: dict) -> dict:
    d, s, f, c = ev.get("deploy") or {}, ev.get("sre") or {}, ev.get("finops") or {}, ev.get("sec") or {}
    p95, p0 = _n(s.get("p95_latency_ms")), _n(s.get("p95_pre_release_ms"))
    err, e0 = _n(s.get("error_rate_pct")), _n(s.get("error_rate_pre_release_pct"))
    sat, av = _n(s.get("saturation_pct")), _n(s.get("availability_pct"))
    restarts = _n(d.get("restart_loops")) or 0.0
    rel = bool((p95 is not None and p95 >= 450) or (err is not None and err >= 8) or (sat is not None and sat >= 85)
               or (av is not None and av < 99.0))
    regress = bool((p95 is not None and p0 is not None and p95 >= 450 and p95 >= 2 * p0)
                   or (err is not None and e0 is not None and err >= 8 and err >= e0 + 5))
    cost = bool((_n(f.get("cost_spike_pct")) or 0) >= 8 or (_n(f.get("cpu_request_increase_pct")) or 0) >= 11)
    sec = bool((_n(c.get("critical_cves")) or 0) > 0 or c.get("policy_violation"))
    return {"recent_release": bool(d.get("recent_release")), "restarts3": restarts >= 3, "rel": rel, "regress": regress,
            "sec": sec, "cost": cost, "noncrit": (_n(c.get("noncritical_cves")) or 0) > 0}


def pl(fx: dict, baseline: bool) -> str:
    if fx["recent_release"] and (fx["restarts3"] or (fx["regress"] if baseline else fx["rel"])):
        return "rollback"
    if fx["sec"]:
        return "patch"
    if fx["rel"]:
        return "mitigate"
    if fx["cost"]:
        return "scale"
    return "none"


def decide(evidence: dict, baseline: bool = True) -> str:
    """Action label (AAF vocabulary) chosen by the priority list from decider-visible evidence only."""
    return LABEL[pl(features(evidence), baseline)]
