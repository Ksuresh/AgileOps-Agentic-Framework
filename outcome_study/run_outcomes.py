"""Study 9 outcome runner: for each case, build the incident, record the snapshot (decider input), then for every
state-changing action rebuild the incident, apply the action and measure the outcome. Sharded by SHARD / NSHARDS."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outcome_study import testbed as T  # noqa: E402

HERE = ROOT / os.environ.get("OUTCOME_DIR", "outcome_study")


def resolve(case: dict, cal: dict) -> dict:
    """Study 15: cases name calibrated quantities symbolically (perf_cpu: PERF -> the service's calibrated CPU limit; a
    low-risk image key that calibration could not fill -> the case uses the stable image). Earlier studies are unchanged."""
    case = dict(case)
    if case.get("perf_cpu") == "PERF":
        case["perf_cpu"] = cal["perf_cpu"][case.get("service", "frontend")]
    if case.get("lowrisk") and not cal["vuln_images"].get(case["lowrisk"]):
        case["previous"] = [x for x in case["previous"] if x != "lowrisk"]
        case["current"] = [x for x in case["current"] if x != "lowrisk"]
        case["lowrisk_fallback"] = "stable image (no low-risk tag qualified in calibration)"
    if case.get("vuln") and not cal["vuln_images"].get(case["vuln"]):  # Study 16: no qualifying vulnerable tag
        case["previous"] = ["secret" if x == "vuln" else x for x in case["previous"]]
        case["current"] = ["secret" if x == "vuln" else x for x in case["current"]]
        case["vuln_fallback"] = "secret (no vulnerable tag qualified in calibration)"
    return case


def resolve17(case: dict, cal: dict) -> dict:
    """Study 17: the case names a service slot (NEW / ANCHOR) and per-service symbolic values (PERF, V1, N); calibration
    fills them by the written rules in outcome_study17*/PROTOCOL.md. A missing vulnerable image falls back to the secret
    modifier and a missing low-risk image to the stable image, as in Studies 15-16."""
    case = dict(case)
    case["design_previous"], case["design_current"] = list(case["previous"]), list(case["current"])  # intended composition
    svc = cal["services"][case["slot"]]
    case["service"] = svc
    if case.get("perf_cpu") == "PERF":
        case["perf_cpu"] = cal["perf_cpu"][svc]
    imgs = cal["vuln_images"]
    if case.get("vuln"):
        key = f"{case['vuln']}@{svc}"
        if imgs.get(key):
            case["vuln"] = key
        else:
            case["previous"] = sorted({"secret" if x == "vuln" else x for x in case["previous"]})
            case["current"] = sorted({"secret" if x == "vuln" else x for x in case["current"]})
            case["vuln_fallback"] = "secret (no vulnerable tag qualified in calibration)"
    if case.get("lowrisk"):
        key = f"{case['lowrisk']}@{svc}"
        if imgs.get(key):
            case["lowrisk"] = key
        else:
            case["previous"] = [x for x in case["previous"] if x != "lowrisk"]
            case["current"] = [x for x in case["current"] if x != "lowrisk"]
            case["lowrisk_fallback"] = "stable image (no low-risk tag qualified in calibration)"
    return case


def main() -> None:
    cfg = yaml.safe_load((HERE / "cases.yaml").read_text())
    cal = json.loads((HERE / "calibration" / "calibration.json").read_text())
    images = cal["vuln_images"]
    study17 = "services" in cal  # Study 17 calibration format
    if not study17:
        assert images["A"] and images["B"], "calibration did not select two vulnerable images"
    else:
        os.environ["SERVICE_URLS"] = json.dumps(cal["urls"])
    shard, nshards = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARDS", "1"))
    rep = os.environ.get("REP", "1")
    only = [x for x in os.environ.get("CASES", "").split() if x]
    cases = [c for c in cfg["cases"] if not only or c["id"] in only][shard::nshards]
    import importlib
    services = sorted(set(cal["services"].values())) if study17 else sorted({c.get("service", "frontend") for c in cfg["cases"]})
    for svc in services:  # record each service's healthy deployment before any case modifies the cluster
        os.environ["TARGET_SERVICE"] = svc
        importlib.reload(T)
        T.save_base()
    for case in cases:
        case = resolve17(case, cal) if study17 else resolve(case, cal)
        os.environ["TARGET_SERVICE"] = case.get("service", "frontend")
        importlib.reload(T)
        load = int(case["high"]) if case["load"] == "high" else int(cfg["loads"][case["load"]])
        d = HERE / "measurements" / f"rep{rep}"
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{case['id']}.json"
        if path.exists():
            continue
        t0 = time.time()
        T.apply(T.template(case["previous"], case, images), case["replicas"])
        pre = T.measure(load) if os.environ.get("MEASURE_PRE_RELEASE") else None
        t_release = time.time()
        ok = T.apply(T.template(case["current"], case, images), case["replicas"])
        snap = T.measure(load)
        if pre is not None:  # Study 14: pre-release baseline of the same service under the same load
            snap["pre_release"] = {"p95_ms": pre["http"]["latency_p95_ms"], "error_rate_pct": pre["http"]["error_rate_pct"]}
            if study17:  # Study 17: previous release's state (rule set v1.5 fields; Study 18 tools) and release time
                snap["pre_release"].update({
                    "restarts": pre["restarts"], "critical_cves_new": pre["critical_cves_new"],
                    "secret_in_config": pre["secret_in_config"], "image": pre["image"],
                    "window_utc": [pre["http"].get("started_utc"), pre["http"].get("finished_utc")]})
                snap["release_applied_unix"] = t_release
                snap["window_utc"] = [snap["http"].get("started_utc"), snap["http"].get("finished_utc")]
        snap["rollout_ok"] = ok
        if study17:
            snap["warmup"] = dict(T.LAST_WARMUP)
        snap.update(T.release_info())
        outcomes = {}
        for action in T.ACTION_STATES:
            T.apply(T.template(case["previous"], case, images), case["replicas"])
            T.apply(T.template(case["current"], case, images), case["replicas"])
            mods, replicas = T.action_release(action, case, snap)
            ok = T.apply(T.template(mods, case, images), replicas)
            m = T.measure(load)
            m["rollout_ok"] = ok
            if study17:
                m["warmup"] = dict(T.LAST_WARMUP)
            outcomes[action] = m
            print(case["id"], action, m["http"]["latency_p95_ms"], m["http"]["error_rate_pct"], m["footprint_cpu_m"],
                  m["critical_cves_new"], m["secret_in_config"], flush=True)
        path.write_text(json.dumps({"case": case, "load": load, "rep": rep, "snapshot": snap, "outcomes": outcomes,
                                    "wall_s": round(time.time() - t0, 1)}, indent=1))
        T.apply(T.template([], {}, images), 1)  # return this service to its healthy release


if __name__ == "__main__":
    main()
