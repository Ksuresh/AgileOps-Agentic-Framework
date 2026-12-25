#!/usr/bin/env python3
"""Self-test for indep_score18.py; expected values hand-computed from the protocol (see SPEC_NOTES18.md)."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indep_score18 as S18  # noqa: E402

FAILS = []
L = {"none": "No action (observe)", "rollback": "Rollback to stable deployment",
     "patch": "Patch or block release", "mitigate": "Mitigate and monitor", "scale": "Scale adjustment"}


def check(name, got, exp):
    ok = got == exp
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, expected {exp!r}"))
    if not ok:
        FAILS.append(name)


def oc(bad_rel=False, bad_sec=False):
    return {"http": {"latency_p95_ms": 900.0 if bad_rel else 100.0, "error_rate_pct": 0.0},
            "critical_cves_new": 1 if bad_sec else 0, "secret_in_config": False,
            "footprint_cpu_m": 100.0, "feature_delivered": True, "rollout_ok": True}


def build(src, s18):
    os.makedirs(f"{src}/calibration"); os.makedirs(f"{src}/measurements/rep1"); os.makedirs(f"{src}/measurements/rep2")
    os.makedirs(s18)
    json.dump({"p95_threshold_ms": {"svcA": 500.0}}, open(f"{src}/calibration/calibration.json", "w"))
    acts = ["none", "rollback", "patch", "mitigate", "scale"]
    cases = {  # O1 sets by construction
        "SYN-01": {a: oc(bad_rel=(a != "rollback")) for a in acts},          # O1 {rollback}
        "SYA-01": {a: oc(bad_sec=(a != "patch")) for a in acts},             # O1 {patch}
        "SYN-02": {a: oc(bad_rel=(a not in ("none", "mitigate"))) for a in acts},  # O1 {mitigate, none}
    }
    for cid, outc in cases.items():
        c = {"id": cid, "service": "svcA", "stratum": "S2", "previous": [], "current": ["feature", "perf"],
             "replicas": 1, "sample": None}
        for r in (1, 2):
            json.dump({"case": c, "snapshot": outc["none"], "outcomes": outc},
                      open(f"{src}/measurements/rep{r}/{cid}.json", "w"))
    V = [("V1", "SYN-01", "H"), ("V2", "SYN-01", "S"), ("V3", "SYN-01", "C"),
         ("V4", "SYA-01", "H"), ("V5", "SYN-02", "H"), ("V6", "SYN-01", "A1")]
    json.dump([{"id": f"{c}-{t}-{v}", "type": t, "study17": src, "case17": c} for v, c, t in V],
              open(f"{s18}/variants.json", "w"))
    vid = {v: f"{c}-{t}-{v}" for v, c, t in V}
    det = {"NONE": ["none", "rollback", "none", "patch", "none", "none"],
           "PLAY-S": ["rollback", "rollback", "rollback", "none", "scale", "rollback"],
           "PLAY-G": ["rollback", "none", "none", "none", "none", "none"],
           "ALL": ["rollback", "rollback", "rollback", "patch", "mitigate", "rollback"]}
    gate = [True, False, True, False, True, True]
    with open(f"{s18}/deterministic.jsonl", "w") as fh:
        for arm, sts in det.items():
            for i, st in enumerate(sts):
                v = f"V{i+1}"
                fh.write(json.dumps({"arm": arm, "id": vid[v], "type": dict((a, t) for a, _, t in V)[v], "run": 0,
                                     "tools": [], "v14": L[st], "v15": L["none"], "PL-B": L["none"],
                                     "error": None}) + "\n")
        for i, g in enumerate(gate):
            fh.write(json.dumps({"arm": "AAF-GATE", "id": vid[f"V{i+1}"], "type": "x", "run": 0,
                                 "invoke": g, "reasons": [], "error": None}) + "\n")
    agent = {"V1": ["rollback", "rollback", "none"], "V2": [None, "none", "rollback"],
             "V3": ["none", "mitigate", "scale"], "V4": ["patch", None, None],
             "V5": [None, None, None], "V6": ["rollback"] * 3}
    with open(f"{s18}/llm_shard_00.jsonl", "w") as fh:
        for v, sts in agent.items():
            for run, st in enumerate(sts, 1):
                if st is None:
                    fh.write(json.dumps({"arm": "AGENT", "id": vid[v], "type": "x", "run": run,
                                         "error": "model call failed"}) + "\n")
                else:
                    # v15 deliberately differs: scorer must read v14 only
                    fh.write(json.dumps({"arm": "AGENT", "id": vid[v], "type": "x", "run": run, "tools": [],
                                         "v14": L[st], "v15": L["scale"], "PL-B": L["scale"], "usage": {},
                                         "latency_ms": 1.0, "steps": [], "error": None}) + "\n")
    return vid


def main():
    with tempfile.TemporaryDirectory() as d:
        vid = build(f"{d}/src", f"{d}/s18")
        out = S18.main(f"{d}/src", f"{d}/s18", f"{d}/out.json")
    cv = out["correct_v14"]
    by = lambda arm: {k: cv[arm].get(vid[k]) for k in ["V1", "V2", "V3", "V4", "V5", "V6"]}  # noqa: E731
    print("== Test 1: per-variant correctness, majority, AAF composite")
    check("AGENT (majority; split of 2 -> lower run; all-failed -> unscored)", by("AGENT"),
          {"V1": True, "V2": False, "V3": False, "V4": True, "V5": None, "V6": True})
    check("AAF composite", by("AAF"),
          {"V1": True, "V2": True, "V3": False, "V4": True, "V5": None, "V6": True})
    check("NONE", by("NONE"), {"V1": False, "V2": True, "V3": False, "V4": True, "V5": True, "V6": False})
    print("== Test 2: summaries")
    s = out["summary_v14"]
    check("all (H,S,C) n/O1", {a: (s["all"][a]["n"], s["all"][a]["O1"]) for a in S18.ARMS_OUT},
          {"NONE": (5, 3), "PLAY-G": (5, 2), "PLAY-S": (5, 3), "AGENT": (4, 2), "AAF": (4, 3), "ALL": (5, 5)})
    check("ALL ci 5/5", s["all"]["ALL"]["ci"], [56.6, 100.0])
    check("A1 excluded from 'all', reported alone", (s["A1"]["NONE"]["n"], s["A1"]["PLAY-S"]["O1"]), (1, 1))
    check("H AGENT", (s["H"]["AGENT"]["n"], s["H"]["AGENT"]["O1"]), (2, 2))
    check("A2 empty", s["A2"]["AGENT"], {"n": 0, "O1": 0, "ci": [0.0, 100.0]})
    print("== Test 3: H18.1 and H18.3")
    check("H18_1_exec", out["H18_1_exec"], {"a_only": 1, "b_only": 2, "p_exact": 1.0})
    check("H18_1_design", out["H18_1_design"], {"designs_a_better": 0, "designs_b_better": 1, "p_exact": 1.0})
    check("H18_3", out["H18_3"], {"n": 4, "acc_selective": "3/4", "acc_always_on": "2/4",
                                  "designs_selective_better": 1, "designs_always_on_better": 0,
                                  "p_exact": 1.0, "gate_activation": "3/5"})
    print("\n" + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}"))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
