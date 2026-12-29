"""Study 19 healthy-state frontend stability check (operational diagnostic; author-approved option B, 29 Dec 2026 14:25 IST).
Criteria fixed beforehand in outcome_study19/STABILITY_CHECK_CRITERIA.md. Uses the frozen testbed (apply, measure) unchanged;
a passive observer counts timeouts among failed requests without changing the request. No action outcomes, no deciders.
"""
from __future__ import annotations

import importlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE, LOAD = "http://127.0.0.1:8080", 20
ERR_THR, P95_THR = 1.0, 1807.2854620004364  # registered threshold; calibration run 52474356250
RUN = os.environ.get("GITHUB_RUN_ID", "local")
OUT = ROOT / "outcome_study19" / "stability"

TIMEOUTS = {"n": 0}
_orig_urlopen = urllib.request.urlopen


def _observed_urlopen(*a, **k):  # passive: same call, same exception; only counts timeouts
    try:
        return _orig_urlopen(*a, **k)
    except (socket.timeout, TimeoutError):
        TIMEOUTS["n"] += 1
        raise
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), (socket.timeout, TimeoutError)):
            TIMEOUTS["n"] += 1
        raise


def sh(cmd: list[str]) -> str:
    cp = subprocess.run(cmd, capture_output=True, text=True)
    return (cp.stdout or "") + (cp.stderr or "")


def tb():
    os.environ.update({"TARGET_SERVICE": "frontend", "SERVICE_URLS": json.dumps({"frontend": BASE + "/"}),
                       "FRONT_DEPLOY": "frontend", "LABEL_KEY": "opentelemetry.io/name"})
    from outcome_study import testbed as T
    importlib.reload(T)
    T._mem = lambda res: ((res.get("requests") or {}).get("memory") or (res.get("limits") or {}).get("memory", "64Mi"),
                          (res.get("limits") or {}).get("memory", "128Mi"))  # adaptation A1
    return T


def infra() -> dict:
    pods = sh(["kubectl", "get", "pods", "--no-headers"])
    bad = [l for l in pods.splitlines() if l.split() and l.split()[2] not in ("Running", "Completed")]
    ev = sh(["kubectl", "get", "events", "--field-selector", "type=Warning", "--no-headers"])
    return {"node_top": sh(["kubectl", "top", "node", "--no-headers"]).strip(),
            "frontend_top": sh(["kubectl", "top", "pod", "-l", "opentelemetry.io/name=frontend", "--no-headers"]).strip(),
            "pods_not_running": bad, "warning_events_tail": ev.strip().splitlines()[-10:],
            "oom_or_evicted": [l for l in pods.splitlines() if "OOMKilled" in l or "Evicted" in l]}


def main() -> None:
    import runtime_validation.run_online_boutique_case as H
    H.urllib.request.urlopen = _observed_urlopen
    T = tb()
    T.save_base()
    rows, applies = [], []
    for block in (1, 2):
        ok = T.apply(T.template([], {}, {}), 1)
        applies.append({"block": block, "rollout_ok": ok, "warmup": dict(T.LAST_WARMUP), "infra": infra()})
        print("apply", applies[-1], flush=True)
        for pos in range(1, 6):
            TIMEOUTS["n"] = 0
            t0 = time.time()
            m = T.measure(LOAD)
            h = m["http"]
            r = {"order": (block - 1) * 5 + pos, "block": block, "position": pos, "first_after_apply": pos == 1,
                 "started_unix": round(t0, 1), "p95_ms": h.get("latency_p95_ms"), "error_pct": h.get("error_rate_pct"),
                 "requests": h.get("requests"), "failures": h.get("failures"), "timeouts": TIMEOUTS["n"],
                 "frontend_cpu_used_per_pod_m": m.get("cpu_used_per_pod_m"), "cpu_request_m": m.get("cpu_request_m"),
                 "restarts": m.get("restarts"), "http": h, "infra": infra()}
            r["exceeds_error"] = r["error_pct"] is not None and r["error_pct"] > ERR_THR
            r["exceeds_p95"] = r["p95_ms"] is None or r["p95_ms"] > P95_THR
            rows.append(r)
            print("measure", json.dumps({k: r[k] for k in ("order", "p95_ms", "error_pct", "requests", "failures", "timeouts",
                                                          "frontend_cpu_used_per_pod_m", "restarts", "exceeds_error", "exceeds_p95")}), flush=True)
    sustained = [r for r in rows if not r["first_after_apply"]]
    first = [r for r in rows if r["first_after_apply"]]
    p95s = sorted(r["p95_ms"] for r in rows if r["p95_ms"] is not None)
    summary = {
        "n": len(rows), "exceed_error": sum(r["exceeds_error"] for r in rows), "exceed_p95": sum(r["exceeds_p95"] for r in rows),
        "exceed_any": sum(r["exceeds_error"] or r["exceeds_p95"] for r in rows),
        "first_after_apply_exceed_any": sum(r["exceeds_error"] or r["exceeds_p95"] for r in first),
        "sustained_exceed_any": sum(r["exceeds_error"] or r["exceeds_p95"] for r in sustained),
        "median_p95_ms": p95s[len(p95s) // 2] if p95s else None, "p95_threshold_ms": P95_THR,
        "timeouts_total": sum(r["timeouts"] for r in rows), "failures_total": sum((r["failures"] or 0) for r in rows),
        "co_occurrence": sum(r["exceeds_error"] and r["exceeds_p95"] for r in rows),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"stability_{RUN}.json").write_text(json.dumps({"run": RUN, "applies": applies, "measurements": rows,
                                                            "summary": summary}, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
