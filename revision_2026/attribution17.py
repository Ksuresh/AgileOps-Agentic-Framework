"""Study 17 infrastructure-failure attribution check (requested before Amendment 20). For every non-crash state flagged
by the protocol item 4 definition, and for comparison every other state of the same service and modifier group, reports:
rollout result, warm-up result, whether the intended treatment is in the applied deployment spec (CPU request/limit,
image), whether the measurement instrument worked (requests sent and recorded), error rate, restarts. Reads only
rollout, warm-up and per-state measurement-integrity fields; no decider is computed and no outcome is compared.
Usage: python3 revision_2026/attribution17.py outcome_study17a [rep1]"""
import glob, json, sys
from collections import Counter, defaultdict

study = sys.argv[1]; rep = sys.argv[2] if len(sys.argv) > 2 else "rep1"
cal = json.load(open(f"{study}/calibration/calibration.json"))
perf_cpu = cal["perf_cpu"]


def mods(a, c):
    cur, prev = list(c["current"]), list(c["previous"])
    return {"none": cur, "rollback": prev, "patch": [m for m in cur if m not in {"vuln", "secret", "lowrisk"}],
            "mitigate": [m for m in cur if m != "perf"] + ["mitigated"], "scale": cur}[a]


def cpu_m(v):
    v = str(v)
    return float(v[:-1]) if v.endswith("m") else float(v) * 1000


rows = []
for p in sorted(glob.glob(f"{study}/measurements/{rep}/*.json")):
    d = json.load(open(p)); c = d["case"]; svc = c["service"]
    for name, md, m in [("snapshot", c["current"], d["snapshot"])] + [(a, mods(a, c), m) for a, m in d["outcomes"].items()]:
        if "crash" in md:
            continue
        w = m.get("warmup") or {}
        h = m["http"]
        flagged = m.get("rollout_ok") is False or w.get("ready") is False
        perf = "perf" in md
        exp_cpu = cpu_m(perf_cpu[svc]) if perf else None
        rows.append({"case": c["id"], "state": name, "service": svc, "perf": perf, "flagged": flagged,
                     "rollout_ok": m.get("rollout_ok"), "warmup_ready": w.get("ready"), "warmup_s": w.get("s"),
                     "treatment_in_spec": (m.get("cpu_request_m") == exp_cpu and m.get("cpu_limit_m") == exp_cpu) if perf else None,
                     "requests": h.get("requests"), "instrument_ok": bool(h.get("requests")) and h.get("successes", 0) + h.get("failures", 0) == h.get("requests"),
                     "error_rate_pct": h.get("error_rate_pct"), "p95_ms": h.get("latency_p95_ms"), "restarts": m.get("restarts")})

out = {"study": study, "replicate": rep, "calibration_perf_cpu": perf_cpu,
       "calibration_perf_scans": {s: cal["study17_calibration"][s].get("perf_scans") for s in cal["study17_calibration"]}}
groups = defaultdict(list)
for r in rows:
    groups[(r["service"], r["perf"])].append(r)
summ = {}
for (svc, perf), rs in sorted(groups.items()):
    f = [r for r in rs if r["flagged"]]
    summ[f"{svc}|perf={perf}"] = {
        "states": len(rs), "flagged": len(f),
        "flagged_rollout_failed": sum(r["rollout_ok"] is False for r in f),
        "flagged_rollout_ok_warmup_not_ready": sum(r["rollout_ok"] is True and r["warmup_ready"] is False for r in f),
        "flagged_treatment_in_spec": sum(bool(r["treatment_in_spec"]) for r in f) if perf else None,
        "flagged_instrument_ok": sum(r["instrument_ok"] for r in f),
        "flagged_error_rate_100": sum((r["error_rate_pct"] or 0) >= 99.9 for r in f),
        "flagged_restarts_gt0": sum((r["restarts"] or 0) > 0 for r in f),
        "unflagged": len(rs) - len(f),
        "unflagged_error_rate_100": sum((r["error_rate_pct"] or 0) >= 99.9 for r in rs if not r["flagged"]),
        "unflagged_treatment_in_spec": sum(bool(r["treatment_in_spec"]) for r in rs if not r["flagged"]) if perf else None,
    }
out["by_group"] = summ
out["flagged_not_meeting_all_attribution_checks"] = [r for r in rows if r["flagged"] and not (
    r["perf"] and r["treatment_in_spec"] and r["instrument_ok"] and (r["error_rate_pct"] or 0) >= 99.9 and (r["restarts"] or 0) == 0)]
out["flagged_states"] = [r for r in rows if r["flagged"]]
json.dump(out, open(f"{study}/ci_logs/attribution_{rep}.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("calibration_perf_cpu", "by_group")}, indent=1))
print("flagged states failing any attribution check:", len(out["flagged_not_meeting_all_attribution_checks"]))
for r in out["flagged_not_meeting_all_attribution_checks"][:10]:
    print("  ", r)
