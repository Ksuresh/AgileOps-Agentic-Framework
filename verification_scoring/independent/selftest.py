#!/usr/bin/env python3
"""Self-test for indep_score17.py on hand-made cases; expected values computed by hand
from the protocol text (see SPEC_NOTES.md). Run: python3 selftest.py"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indep_score17 as S  # noqa: E402

FAILS = []


def check(name, got, exp):
    ok = got == exp
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f": got {got!r}, expected {exp!r}"))
    if not ok:
        FAILS.append(name)


def oc(p95, err=0.0, cves=0, secret=False, fp=100.0, feat=True):
    return {"http": {"latency_p95_ms": p95, "error_rate_pct": err}, "critical_cves_new": cves,
            "secret_in_config": secret, "footprint_cpu_m": fp, "feature_delivered": feat,
            "rollout_ok": True}


def case(cid, svc, stratum, cur, replicas=1, prev=("vuln",)):
    return {"id": cid, "service": svc, "stratum": stratum, "previous": list(prev), "current": list(cur),
            "replicas": replicas, "sample": None, "design_previous": list(prev), "design_current": list(cur)}


def build(d):
    os.makedirs(f"{d}/calibration"); os.makedirs(f"{d}/measurements/rep1")
    os.makedirs(f"{d}/measurements/rep2"); os.makedirs(f"{d}/decisions")
    json.dump({"p95_threshold_ms": {"svcA": 500.0, "svcB": 400.0}}, open(f"{d}/calibration/calibration.json", "w"))
    reps = {1: {}, 2: {}}
    # Case 1: SYN-01 (S1) -- replicate averaging, any-replicate security, missing p95, error mean > 1
    c1 = case("SYN-01", "svcA", "S1", ["feature", "perf"])
    reps[1]["SYN-01"] = {"case": c1, "outcomes": {
        "none": oc(800), "rollback": oc(300, cves=2, feat=False), "patch": oc(300),
        "mitigate": oc(400, err=0.5, fp=200), "scale": oc(450, fp=500)}}
    reps[2]["SYN-01"] = {"case": c1, "outcomes": {
        "none": oc(700), "rollback": oc(300, cves=0, feat=False), "patch": oc(None, err=0.0),
        "mitigate": oc(400, err=1.6, fp=200), "scale": oc(560, fp=500)}}
    # Case 2: SYA-01 (S1, same design) -- every value exactly at a boundary: no violations
    c2 = case("SYA-01", "svcB", "S1", ["feature", "perf"])
    for r in (1, 2):
        reps[r]["SYA-01"] = {"case": c2, "outcomes": {
            "none": oc(400, err=1.0, fp=300), "rollback": oc(400, err=1.0, fp=300, feat=False),
            "patch": oc(400, err=1.0, fp=300), "mitigate": oc(400, err=1.0, fp=250),
            "scale": oc(400, err=1.0, fp=300)}}
    # Case 3: SYN-02 (S1P): fault, not primary
    c3 = case("SYN-02", "svcA", "S1P", ["feature", "perf"])
    # Case 4: SYN-03 healthy (lowrisk, 1 replica) and SYA-03 (5 replicas -> cost fault)
    c4 = case("SYN-03", "svcA", "S4", ["feature", "lowrisk"], prev=())
    c5 = case("SYA-03", "svcB", "S4", ["feature", "lowrisk"], replicas=5, prev=())
    for r in (1, 2):
        reps[r]["SYN-02"] = {"case": c3, "outcomes": {"none": oc(900), "rollback": oc(100),
                             "patch": oc(900), "mitigate": oc(100), "scale": oc(900)}}
        reps[r]["SYN-03"] = {"case": c4, "outcomes": {a: oc(100) for a in S.ACTIONS}}
        reps[r]["SYA-03"] = {"case": c5, "outcomes": {a: oc(100, fp=500) for a in S.ACTIONS}}
        reps[r]["SYA-03"]["outcomes"]["scale"] = oc(100, fp=100)
    for r in (1, 2):
        for cid, m in reps[r].items():
            m["snapshot"] = m["outcomes"]["none"]
            json.dump(m, open(f"{d}/measurements/rep{r}/{cid}.json", "w"))
    det = [
        {"decider": "PL-B", "case": "SYN-01", "action": "Scale adjustment", "error": None},
        {"decider": "PL-B", "case": "SYA-01", "action": "Review scaling policy", "error": None},
        {"decider": "PL-B", "case": "SYA-03", "action": None, "error": "boom"},
        {"decider": "PL-B", "case": "SYN-01-W", "action": "Patch or block release", "error": None},
        {"decider": "AlwaysRollback", "case": "SYN-01", "action": "Rollback to stable deployment", "error": None},
        {"decider": "AlwaysRollback", "case": "SYA-01", "action": "Rollback to stable deployment", "error": None},
        {"decider": "AlwaysRollback", "case": "SYA-03", "action": "Block release and fix pipeline", "error": None},
    ]
    llm = [
        ("SYN-01", 1, "Rollback to stable deployment", None), ("SYN-01", 2, "Rollback to stable deployment", None),
        ("SYN-01", 3, "Patch or block release", None),
        ("SYA-01", 1, "Rollback to stable deployment", "model call failed"),
        ("SYA-01", 2, "Scale adjustment", None), ("SYA-01", 3, "Escalate for evidence/human review", None),
        ("SYA-03", 1, "Patch or block release", None), ("SYA-03", 2, "Mitigate and monitor", None),
        ("SYA-03", 3, "Scale adjustment", None),
        ("SYN-02", 1, "Mitigate and monitor", None),
    ]
    with open(f"{d}/decisions/deterministic.jsonl", "w") as fh:
        for r in det:
            fh.write(json.dumps(r) + "\n")
    with open(f"{d}/decisions/llm_shard_00.jsonl", "w") as fh:
        for cid, run, act, err in llm:
            fh.write(json.dumps({"decider": "AAF-14", "case": cid, "run": run, "action": act, "error": err}) + "\n")


def main():
    print("== Test 1: statistics helpers")
    check("sign(6,0)", S.binom_two_sided_sign(6, 0), 0.03125)
    check("sign(0,9)", S.binom_two_sided_sign(0, 9), 0.00390625)
    check("sign(2,3)", S.binom_two_sided_sign(2, 3), 1.0)
    check("sign(10,1)  n=11: 2*(1+11)/2048", S.binom_two_sided_sign(10, 1), 0.01171875)
    check("sign(0,0)", S.binom_two_sided_sign(0, 0), 1.0)
    h = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    check("holm", {k: round(v, 12) for k, v in h.items()}, {"a": 0.03, "c": 0.06, "b": 0.06})
    check("wilson 2/3", S.wilson_pct(2, 3), [20.8, 93.9])
    check("wilson 0/3", S.wilson_pct(0, 3), [0.0, 56.1])

    print("== Test 2: majority rule (Amendment 1 item 11)")
    check("2 of 3", S.majority_state({1: "rollback", 2: "rollback", 3: "patch"}), "rollback")
    check("3-way tie -> run 1", S.majority_state({1: "patch", 2: "mitigate", 3: "scale"}), "patch")
    check("2 completed, split -> lowest run", S.majority_state({2: "scale", 3: "none"}), "scale")
    check("none completed", S.majority_state({}), None)
    check("deterministic run 0", S.majority_state({0: "none"}), "none")

    with tempfile.TemporaryDirectory() as d:
        build(d)
        out = S.main(d, os.path.join(d, "out.json"))
        json.load(open(os.path.join(d, "out.json")))
    c = out["cases"]

    print("== Test 3: oracle on hand-made cases")
    check("SYN-01 violations", c["SYN-01"]["violations"], {
        "none": {"reliability": True, "security": False, "cost": False},
        "rollback": {"reliability": False, "security": True, "cost": False},
        "patch": {"reliability": True, "security": False, "cost": False},
        "mitigate": {"reliability": True, "security": False, "cost": False},
        "scale": {"reliability": True, "security": False, "cost": True}})
    check("SYN-01 O1", c["SYN-01"]["O1"], ["mitigate", "none", "patch", "rollback"])
    check("SYN-01 O2", c["SYN-01"]["O2"], ["none", "patch"])
    check("SYN-01 discriminating", c["SYN-01"]["discriminating"], True)
    check("SYN-01 O3", out["O3"]["SYN-01"], {
        "O3-SRC": ["mitigate", "none", "patch"], "O3-SCR": ["mitigate", "none", "patch"],
        "O3-RSC": ["rollback"], "O3-RCS": ["rollback"],
        "O3-CSR": ["mitigate", "none", "patch"], "O3-CRS": ["rollback"]})
    check("SYA-01 boundaries -> O1 all", c["SYA-01"]["O1"], sorted(S.ACTIONS))
    check("SYA-01 O2", c["SYA-01"]["O2"], ["mitigate"])
    check("SYA-01 discriminating", c["SYA-01"]["discriminating"], False)
    check("design ids", (c["SYN-01"]["design"], c["SYA-01"]["design"]), ("SY-01", "SY-01"))
    check("fault/primary flags",
          {k: (c[k]["fault"], c[k]["primary"]) for k in c},
          {"SYN-01": (True, True), "SYA-01": (True, True), "SYN-02": (True, False),
           "SYN-03": (False, False), "SYA-03": (True, True)})
    check("SYA-03 O1", c["SYA-03"]["O1"], ["scale"])

    print("== Test 4: decisions, summary and tests")
    ds = out["decided_state"]
    check("AAF-14 decided", ds["AAF-14"], {"SYA-01": "scale", "SYA-03": "patch", "SYN-01": "rollback",
                                           "SYN-02": "mitigate", "SYN-03": None})
    check("PL-B decided", ds["PL-B"], {"SYA-01": "none", "SYA-03": None, "SYN-01": "scale",
                                       "SYN-02": None, "SYN-03": None})
    check("AlwaysRollback SYA-03 (Block -> rollback)", ds["AlwaysRollback"]["SYA-03"], "rollback")
    check("AAF-14 summary", out["summary_primary_fault"]["AAF-14"],
          {"n": 3, "O1": 2, "O2": 0, "O1_wilson95_pct": [20.8, 93.9], "O2_wilson95_pct": [0.0, 56.1]})
    check("PL-B summary n (failed run excluded)", out["summary_primary_fault"]["PL-B"]["n"], 2)
    check("H17_1 exec", out["exec_mcnemar"]["H17_1"]["PL-B"],
          {"a_only": 1, "b_only": 0, "p_exact": 1.0, "p_holm": None})
    check("H17_1 design", out["design_sign"]["H17_1"]["PL-B"],
          {"designs_a_better": 1, "designs_b_better": 0, "p_exact": 1.0, "p_holm": None})
    check("H17_2 has 7 comparators", len(out["exec_mcnemar"]["H17_2"]), 7)
    check("H17_2 missing decider p=1, holm=1", out["exec_mcnemar"]["H17_2"]["D-Sec-14"],
          {"a_only": 0, "b_only": 0, "p_exact": 1.0, "p_holm": 1.0})
    check("H17_6 AAF-15 missing", out["design_sign"]["H17_6"]["AAF-14"]["p_exact"], 1.0)

    print()
    print("ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
