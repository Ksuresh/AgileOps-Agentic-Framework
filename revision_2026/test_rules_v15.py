"""Unit checks for rule set v1.5 on synthetic evidence (no study data)."""
import copy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14
from agentic_experiments.rules_v15 import deterministic_assessment_v15 as V15

def ev(p95=900, p95_0=300, restarts=0, pre_restarts=None, cves=0, prev_cves=None, secret=False, prev_secret=None):
    e = {"deploy": {"recent_release": True, "restart_loops": restarts, "config_drift": False},
         "sre": {"p95_latency_ms": p95, "error_rate_pct": 0.0, "availability_pct": 100.0, "saturation_pct": 40.0},
         "finops": {"cost_spike_pct": 0.0, "cpu_request_increase_pct": 0.0},
         "sec": {"critical_cves": cves, "policy_violation": secret, "noncritical_cves": 0}}
    if p95_0 is not None: e["sre"].update(p95_pre_release_ms=p95_0, error_rate_pre_release_pct=0.0)
    if pre_restarts is not None: e["deploy"]["restart_loops_pre_release"] = pre_restarts
    if prev_cves is not None: e["sec"]["previous_release_critical_cves"] = prev_cves
    if prev_secret is not None: e["sec"]["previous_release_policy_violation"] = prev_secret
    return e

def act(f, e): return f(copy.deepcopy(e))["selected_action"]
cases = {
 "regression, previous clean (both roll back)": ev(prev_cves=0),
 "C1 regression onto vulnerable previous": ev(prev_cves=3),
 "C1 regression onto previous with secret": ev(prev_secret=True),
 "C1 not when current equally vulnerable": ev(cves=3, prev_cves=3),
 "restart burst, previous vulnerable (both roll back)": ev(p95=300, restarts=5, prev_cves=3),
 "C2 restarts predate release": ev(p95=300, restarts=5, pre_restarts=5),
 "restarts new (pre 0)": ev(p95=300, restarts=5, pre_restarts=0),
 "no new fields = v1.4": ev(),
 "baseline missing = v1.4 fallback": ev(p95_0=None),
}
for name, e in cases.items():
    print(f"{name:52s} v1.4={act(V14,e):32s} v1.5={act(V15,e)}")
