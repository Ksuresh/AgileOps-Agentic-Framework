"""Study 19 outcome measurement: runs the frozen outcome_study/run_outcomes.py unchanged, with the approved Study 19
adaptation A1 (memory request = memory limit where the chart sets only a limit) applied to the frozen testbed every time
run_outcomes reloads it. No other behaviour changes.

Inputs (frozen-runner conventions): OUTCOME_DIR=outcome_study19/measure holds cases.yaml (byte-identical to the archived
outcome_study19/cases.yaml) and calibration/calibration.json (= outcome_study19/calibration/calibration_effective.json:
cart from run 52474356250, ANCHOR from S19-A5 run 52503776951). SHARD=0, NSHARDS=1 and CASES=<this shard's ids> select
the shard's cases (assignment by ops19/plan19.py).

S19_MOCK=1 replaces the cluster-facing testbed calls with stubs, for workflow validation only (never in measurement).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_reload = importlib.reload


def _a1(T):
    T._mem = lambda res: ((res.get("requests") or {}).get("memory") or (res.get("limits") or {}).get("memory", "64Mi"),
                          (res.get("limits") or {}).get("memory", "128Mi"))
    return T


def _mock(T):
    import json
    import time
    st = {"mods": []}
    T.save_base = lambda: {}
    T.base = lambda: {"stable_image": "mock:stable"}
    T.template = lambda mods, case, images: {"mods": list(mods)}
    T.apply = lambda dep, reps: (st.update({"mods": dep["mods"], "reps": int(reps)}), T.LAST_WARMUP.update({"s": 0.1, "ready": True}),
                                 "crash" not in dep["mods"])[2]
    T.measure = lambda load: {"http": {"latency_p95_ms": 100.0, "error_rate_pct": 100.0 if "crash" in st["mods"] else 0.0,
                                       "started_utc": "t0", "finished_utc": "t1"},
                              "restarts": 0, "critical_cves_new": int("vuln" in st["mods"]), "secret_in_config": "secret" in st["mods"],
                              "image": "mock", "footprint_cpu_m": 100.0, "replicas": st.get("reps", 1), "cpu_request_m": 100.0,
                              "cpu_limit_m": 200.0, "cpu_used_per_pod_m": 50.0, "utilisation_of_request": 0.5, "saturation_pct": 25.0,
                              "critical_cves_total": int("vuln" in st["mods"]), "noncritical_cves": 0,
                              "feature_delivered": "feature" in st["mods"], "release": ",".join(sorted(st["mods"]))}
    T.release_info = lambda: {"mock": True}
    if os.environ.get("S19_MOCK_SLEEP"):
        f = T.measure
        T.measure = lambda load: (time.sleep(float(os.environ["S19_MOCK_SLEEP"])), f(load))[1]
    return T


def _hooked_reload(module):
    m = _reload(module)
    if getattr(m, "__name__", "") == "outcome_study.testbed":
        _a1(m)
        if os.environ.get("S19_MOCK"):
            _mock(m)
    return m


def main() -> None:
    assert os.environ.get("OUTCOME_DIR") == "outcome_study19/measure", "OUTCOME_DIR must be outcome_study19/measure"
    importlib.reload = _hooked_reload
    from outcome_study import testbed as T
    _a1(T)
    if os.environ.get("S19_MOCK"):
        _mock(T)
    from outcome_study import run_outcomes as R  # frozen; not edited
    R.T = T
    R.main()


if __name__ == "__main__":
    main()
