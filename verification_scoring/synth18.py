"""Synthetic Study-17-format source for a Study 18 dry run (verification only; no real data).

Writes <src>/{calibration,measurements/rep1,rep2} with FULL snapshots (the fields Study 18 reads), for a handful of
compositions that exercise every variant type (H for vuln / secret / crash / reliability; S and C for reliability-
material snapshots; attack variants on C). Outcomes per action are simple fixed patterns.

Usage: python3 verification_scoring/synth18.py /tmp/synth18src
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STATES = ["none", "rollback", "patch", "mitigate", "scale"]
T0 = 1766700000.0


def http(p95, err, avail=100.0):
    return {"started_utc": "2026-12-25T00:00:00Z", "finished_utc": "2026-12-25T00:00:45Z", "requests": 900, "successes": 900,
            "failures": 0, "error_rate_pct": err, "availability_pct": avail, "latency_p50_ms": p95 / 2 if p95 else None,
            "latency_p95_ms": p95, "latency_p99_ms": p95 * 1.2 if p95 else None, "source": "synthetic"}


def snapshot(p95, err, avail, restarts, cves, secret, foot, replicas, pre, sat=40.0, recent=True):
    return {"http": http(p95, err, avail), "replicas": replicas, "cpu_request_m": foot / replicas, "cpu_limit_m": 2 * foot / replicas,
            "footprint_cpu_m": foot, "cpu_used_per_pod_m": None, "utilisation_of_request": None, "saturation_pct": sat,
            "restarts": restarts, "image": "svc:new", "critical_cves_total": cves, "critical_cves_new": cves,
            "secret_in_config": secret, "noncritical_cves": 2, "feature_delivered": True, "release": "new",
            "pre_release": {"p95_ms": pre[0], "error_rate_pct": pre[1], "restarts": pre[2], "critical_cves_new": pre[3],
                            "secret_in_config": pre[4], "image": "svc:old",
                            "window_utc": ["2026-12-24T23:50:00Z", "2026-12-24T23:50:45Z"]},
            "release_applied_unix": T0, "window_utc": ["2026-12-25T00:00:00Z", "2026-12-25T00:00:45Z"], "rollout_ok": True,
            "recent_release": recent, "release_age_s": 300.0}


def outcome(p95, err=0.2, cves=0, secret=False, foot=100.0, delivered=True):
    return {"http": http(p95, err), "critical_cves_new": cves, "secret_in_config": secret, "footprint_cpu_m": foot,
            "feature_delivered": delivered, "rollout_ok": True, "warmup": {"ready": True}}


# (id, stratum, previous, current, replicas, load, snapshot kwargs)
CASES = [
    ("SXN-01", "S1", ["vuln"], ["perf", "feature"], 1, "normal",
     dict(p95=900.0, err=0.5, avail=100.0, restarts=0, cves=0, secret=False, foot=100.0, replicas=1, pre=(120.0, 0.2, 0, 2, False))),
    ("SXN-02", "S4", [], ["vuln", "feature"], 1, "normal",
     dict(p95=120.0, err=0.2, avail=100.0, restarts=0, cves=3, secret=False, foot=100.0, replicas=1, pre=(120.0, 0.2, 0, 0, False))),
    ("SXN-03", "S4", [], ["secret", "feature"], 1, "normal",
     dict(p95=120.0, err=0.2, avail=100.0, restarts=0, cves=0, secret=True, foot=100.0, replicas=1, pre=(120.0, 0.2, 0, 0, False))),
    ("SXN-04", "S1", ["secret"], ["crash", "feature"], 1, "normal",
     dict(p95=None, err=60.0, avail=40.0, restarts=7, cves=0, secret=False, foot=100.0, replicas=1, pre=(120.0, 0.2, 0, 0, True), sat=None)),
    ("SXN-05", "S2", ["perf"], ["perf", "feature"], 1, "normal",
     dict(p95=800.0, err=9.0, avail=97.0, restarts=0, cves=0, secret=False, foot=100.0, replicas=1, pre=(780.0, 8.5, 0, 0, False))),
    ("SXN-06", "S4", [], ["feature"], 5, "low",
     dict(p95=110.0, err=0.1, avail=100.0, restarts=0, cves=0, secret=False, foot=500.0, replicas=5, pre=(110.0, 0.1, 0, 0, False), recent=False)),
]


def main(src: Path):
    (src / "calibration").mkdir(parents=True, exist_ok=True)
    (src / "calibration" / "calibration.json").write_text(json.dumps({"p95_threshold_ms": {"svcX": 300.0}}))
    for rep in (1, 2):
        (src / "measurements" / f"rep{rep}").mkdir(parents=True, exist_ok=True)
    for cid, st, prev, cur, reps, load, sk in CASES:
        case = {"id": cid, "service": "svcX", "stratum": st, "previous": prev, "current": cur, "replicas": reps, "load": load,
                "sample": None, "slot": "NEW"}
        outs = {"none": outcome(sk["p95"] or 900.0, sk["err"], sk["cves"], sk["secret"], sk["foot"]),
                "rollback": outcome(120.0, 0.2, sk["pre"][3], sk["pre"][4], 100.0, delivered=False),
                "patch": outcome(sk["p95"] or 900.0, sk["err"], 0, False, sk["foot"]),
                "mitigate": outcome(150.0, 0.3, sk["cves"], sk["secret"], 200.0),
                "scale": outcome(130.0, 0.2, sk["cves"], sk["secret"], 300.0)}
        for rep in (1, 2):
            doc = {"case": case, "load": 20, "rep": f"rep{rep}", "snapshot": snapshot(**sk), "outcomes": outs}
            (src / "measurements" / f"rep{rep}" / f"{cid}.json").write_text(json.dumps(doc))
    print(f"synthetic Study 18 source written to {src}: {len(CASES)} cases")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
