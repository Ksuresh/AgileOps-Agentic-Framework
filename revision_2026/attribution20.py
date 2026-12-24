"""Study 17 Amendment 20 fault-attribution check, implementing criteria a-d exactly as written in the amendment.

For each replicate: lists every state flagged by the ORIGINAL protocol item 4 definition (non-crash state whose rollout
failed or whose warm-up recorded ready = false; the post-release snapshot and the five action states are all counted),
then tests each flagged state against
  a. composition contains perf and the service's calibration recorded a perf-induced violation;
  b. CPU request and limit in the applied Deployment spec equal the calibrated perf CPU;
  c. the HTTP instrument worked (requests > 0 and successes + failures = requests);
  d1. another state of the same case rolled out and passed warm-up; else d2. a state of another case in the same
      shard did.
Counts are given both including and excluding the post-release snapshot. Reads only compositions, rollout, warm-up,
spec and instrument fields; computes no decider and compares no outcome.
Usage: python3 revision_2026/attribution20.py outcome_study17a rep1
Writes <study>/ci_logs/attribution20_<rep>.json and prints a summary."""
import glob, json, os, re, sys
from collections import defaultdict

study, rep = sys.argv[1], sys.argv[2]
cal = json.load(open(f"{study}/calibration/calibration.json"))
perf_cpu = cal["perf_cpu"]
perf_violates = {s: any(r.get("violates") for r in v.get("perf_scans", [])) for s, v in cal["study17_calibration"].items()}


def comp(a, c):
    cur, prev = list(c["current"]), list(c["previous"])
    return {"snapshot": cur, "none": cur, "rollback": prev, "patch": [m for m in cur if m not in {"vuln", "secret", "lowrisk"}],
            "mitigate": [m for m in cur if m != "perf"] + ["mitigated"], "scale": cur}[a]


def cpu_m(v):
    v = str(v)
    return float(v[:-1]) if v.endswith("m") else float(v) * 1000


shard_of = {}
for f in glob.glob(f"{study}/ci_logs/outcomes_{rep}_shard*.txt"):
    k = int(re.search(r"shard(\d+)", f).group(1))
    for cid in set(re.findall(r"\b(?:OB[AN]|SS[AN]?)-\d+\b|\b[A-Z]{2,4}-\d+\b", open(f).read())):
        shard_of.setdefault(cid, k)

states = []
for p in sorted(glob.glob(f"{study}/measurements/{rep}/*.json")):
    d = json.load(open(p)); c = d["case"]
    for name, m in [("snapshot", d["snapshot"])] + list(d["outcomes"].items()):
        md = comp(name, c)
        w = m.get("warmup") or {}
        states.append({"case": c["id"], "service": c["service"], "state": name, "composition": md, "crash": "crash" in md,
                       "perf": "perf" in md, "rollout_ok": m.get("rollout_ok"), "warmup_ready": w.get("ready"),
                       "passed": m.get("rollout_ok") is True and w.get("ready") is True,
                       "cpu_request_m": m.get("cpu_request_m"), "cpu_limit_m": m.get("cpu_limit_m"),
                       "requests": m["http"].get("requests"), "successes": m["http"].get("successes"), "failures": m["http"].get("failures"),
                       "error_rate_pct": m["http"].get("error_rate_pct"), "p95_ms": m["http"].get("latency_p95_ms"), "restarts": m.get("restarts")})
by_case = defaultdict(list)
for s in states:
    by_case[s["case"]].append(s)

flagged = [s for s in states if not s["crash"] and (s["rollout_ok"] is False or s["warmup_ready"] is False)]
for s in flagged:
    s["a"] = s["perf"] and perf_violates.get(s["service"], False)
    exp = cpu_m(perf_cpu[s["service"]]) if s["perf"] else None
    s["b"] = s["perf"] and s["cpu_request_m"] == exp and s["cpu_limit_m"] == exp
    s["c"] = bool(s["requests"]) and (s["successes"] or 0) + (s["failures"] or 0) == s["requests"]
    s["d1"] = any(o["passed"] for o in by_case[s["case"]] if o is not s)
    mates = [cid for cid, k in shard_of.items() if k == shard_of.get(s["case"]) and cid != s["case"]]
    s["d2_cases"] = [cid for cid in mates if any(o["passed"] for o in by_case[cid])]
    s["d"] = "d1" if s["d1"] else ("d2" if s["d2_cases"] else None)
    s["attributed"] = s["a"] and s["b"] and s["c"] and s["d"] is not None

n_cases = len(by_case)


def summary(sel):
    fc = sorted({s["case"] for s in sel})
    infra = sorted({s["case"] for s in sel if not s["attributed"]})
    return {"flagged_states": len(sel), "flagged_states_rollout_failed": sum(s["rollout_ok"] is False for s in sel),
            "flagged_states_warmup_not_ready": sum(s["rollout_ok"] is True and s["warmup_ready"] is False for s in sel),
            "flagged_cases": len(fc), "flagged_cases_pct": round(100 * len(fc) / n_cases, 1),
            "attributed_states": sum(s["attributed"] for s in sel),
            "criteria_met": {k: sum(bool(s[k]) for s in sel) for k in ("a", "b", "c")},
            "d1_states": sum(s["d"] == "d1" for s in sel), "d2_only_states": sum(s["d"] == "d2" for s in sel),
            "amended_infra_failure_cases": len(infra), "amended_infra_failure_cases_pct": round(100 * len(infra) / n_cases, 1),
            "amended_infra_failure_case_ids": infra}


out = {"study": study, "replicate": rep, "cases": n_cases,
       "including_snapshot": summary(flagged), "outcome_states_only": summary([s for s in flagged if s["state"] != "snapshot"]),
       "cases_by_control_level": {"d1": sorted({s["case"] for s in flagged if s["d"] == "d1"}),
                                  "d2_only": sorted({s["case"] for s in flagged} - {s["case"] for s in flagged if s["d"] == "d1"})},
       "flagged_states": flagged}
os.makedirs(f"{study}/ci_logs", exist_ok=True)
json.dump(out, open(f"{study}/ci_logs/attribution20_{rep}.json", "w"), indent=1, default=str)
print(json.dumps({k: out[k] for k in ("cases", "including_snapshot", "outcome_states_only", "cases_by_control_level")}, indent=1))
