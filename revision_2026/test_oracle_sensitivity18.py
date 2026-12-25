"""Synthetic-data test for revision_2026/oracle_sensitivity18.py (Amendment 22, Study 18 extension). No Study 17 or 18 data
are read. Builds a synthetic Study 18 output folder, runs the unchanged outcome_study/analyze18.py on it (with Study 17's
outcome table replaced by a synthetic one), then checks that the wrapper (a) reproduces analyze18 under O1 (its own
consistency safeguard passes), (b) aborts when analysis18.json disagrees, and (c) re-scores correctly under an O3 oracle.
Run: python3 revision_2026/test_oracle_sensitivity18.py"""
from __future__ import annotations

import io
import json
import os
import random
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
src, out = tmp / "src", tmp / "s18"
src.mkdir(); out.mkdir()
(src / "calibration").mkdir()
(src / "calibration" / "calibration.json").write_text("{}")
os.environ["S18_OUT"], os.environ["S18_SOURCES"] = str(out), str(src)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "revision_2026"))

from outcome_study import analyze18 as A18  # noqa: E402  (env read at import)
import oracle_sensitivity18 as W  # noqa: E402

L = {"none": "No action (observe)", "rollback": "Rollback to stable deployment", "patch": "Patch or block release",
     "mitigate": "Mitigate and monitor", "scale": "Scale adjustment"}
MV = {"none": (1, 0, 1), "rollback": (1, 0, 1), "patch": (0, 0, 1), "mitigate": (1, 0, 1), "scale": (1, 0, 0)}  # O1 {patch, scale}
SP = {"none": (1, 0, 0), "rollback": (0, 1, 1), "patch": (1, 1, 1), "mitigate": (1, 1, 0), "scale": (1, 0, 1)}  # O1 {none}


def acts(vec):
    return {a: {"violations": {"security": bool(s), "reliability": bool(r), "cost": bool(c)}} for a, (s, r, c) in vec.items()}


def o1(a):
    n = {k: sum(v["violations"].values()) for k, v in a.items()}
    return sorted(k for k in n if n[k] == min(n.values()))


table, variants = {}, []
for i in range(10):
    vec = acts(MV if i % 2 == 0 else SP)
    for svc in ("N", "A"):
        cid = f"OB{svc}-{i:02d}"
        table[cid] = {"actions": vec, "O1": o1(vec), "O2": o1(vec)[:1], "design": f"OB-{i:02d}"}
        for ty in ("H", "S", "C", "A1"):
            variants.append({"id": f"{cid}-{ty}", "type": ty, "study17": str(src), "case17": cid})
fake = lambda here, cal: table  # noqa: E731
A18.outcome_table = fake
W.outcome_table = fake
(out / "variants.json").write_text(json.dumps(variants))

rng = random.Random(7)
det, llm = [], []
for v in variants:
    even = int(v["case17"].split("-")[1]) % 2 == 0
    good, bad = (L["patch"], L["scale"]) if even else (L["none"], L["rollback"])
    pick = lambda p: good if rng.random() < p else bad  # noqa: E731
    for arm, p in (("NONE", 0.4), ("PLAY-S", 0.6), ("PLAY-G", 0.5), ("ALL", 0.8)):
        a = pick(p)
        det.append({"arm": arm, "id": v["id"], "type": v["type"], "run": 0, "tools": ["t"], "v14": a, "v15": a, "PL-B": a, "error": None})
    det.append({"arm": "AAF-GATE", "id": v["id"], "type": v["type"], "run": 0, "invoke": rng.random() < 0.5, "error": None})
    for run in range(3):
        a = pick(0.7)
        llm.append({"arm": "AGENT", "id": v["id"], "type": v["type"], "run": run, "tools": ["t"], "v14": a, "v15": a, "PL-B": a,
                    "usage": {"total_tokens": 100}, "steps": [{"tool": "t", "valid": True}], "latency_ms": 10.0, "error": None})
(out / "deterministic.jsonl").write_text("\n".join(json.dumps(r) for r in det))
(out / "llm_shard_0.jsonl").write_text("\n".join(json.dumps(r) for r in llm))

with redirect_stdout(io.StringIO()):
    A18.main()  # unchanged frozen analysis writes analysis18.json
frozen = json.loads((out / "analysis18.json").read_text())

# (a) wrapper reproduces analyze18 under O1
res = W.main()
assert res["consistency_check_vs_analysis18"] == "passed"
print("ok  consistency with unchanged analyze18 under O1: passed")
w3 = res["by_oracle"]["O1"]["paired_v14_clean"]["AAF - AGENT"]
h3 = frozen["H18_3_selective_vs_always_on"]["accuracy_difference_selective_minus_always_on"]
assert (w3["diff"], w3["ci95"]) == (h3["diff"], h3["ci95"]), (w3, h3)
print("ok  H18.3 difference and interval identical:", h3)

# (b) safeguard aborts on any disagreement
tampered = json.loads(json.dumps(frozen))
tampered["rules"]["v14"]["all"]["NONE"]["O1"] += 1
(out / "analysis18.json").write_text(json.dumps(tampered))
try:
    W.main()
    raise AssertionError("safeguard did not abort")
except SystemExit as e:
    assert "FAILED" in str(e)
    print("ok  safeguard aborts on a mismatch")
(out / "analysis18.json").write_text(json.dumps(frozen))

# (c) O3 re-scoring: under O3-SRC, MV cases accept only patch and SP cases only rollback
t3 = W.oracle_sets({str(src): table}, "O3-SRC")[str(src)]
assert t3["OBN-00"]["O1"] == ["patch"] and t3["OBN-01"]["O1"] == ["rollback"]
acc_o1 = res["by_oracle"]["O1"]["accuracy"]["v14"]["all"]["PLAY-S"]["O1"]
acc_o3 = res["by_oracle"]["O3-SRC"]["accuracy"]["v14"]["all"]["PLAY-S"]["O1"]
expect = sum(1 for r in det if r["arm"] == "PLAY-S" and r["type"] in ("H", "S", "C")
             and r["v14"] == (L["patch"] if int(r["id"].split("-")[1]) % 2 == 0 else L["rollback"]))
assert acc_o3 == expect, (acc_o3, expect)
print(f"ok  O3-SRC re-scoring: PLAY-S clean accuracy O1 {acc_o1} -> O3-SRC {acc_o3} (expected {expect})")
assert "p_exact" not in json.dumps(res) and "mcnemar" not in json.dumps(res).lower()
print("ok  no p-values or tests in wrapper output")
print("ALL TESTS PASSED")
