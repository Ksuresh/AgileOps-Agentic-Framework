"""Draws the eight Milestone 3 scenarios under SELECTION_RULE.md. Reads frozen records only; imports analyze17 unchanged.
No model calls, no measurements. Writes selection.json next to this file."""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outcome_study"))
sys.argv = sys.argv[:1] + ["--"]
import analyze17 as A  # noqa: E402
from analyze import STATE_OF  # noqa: E402

DIRS = {"outcome_study17a": ("Study 17", "Online Boutique"), "outcome_study17b": ("Study 17", "Sock Shop"),
        "outcome_study19/measure": ("Study 19", "OpenTelemetry Demo")}
SEED = "IRB-M3-SCENARIOS-2027-01-01|"
DOM = ("security", "reliability", "cost")
EXPERTS = ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14"]


def conflict(t):
    acts = t["actions"]
    if min(a["n_violations"] for a in acts.values()) < 1:
        return False
    vn = acts["none"]["violations"]
    return len([d for d in DOM if vn[d] and any(not acts[a]["violations"][d] for a in acts)]) >= 2


recs = []
for d, (study, app) in DIRS.items():
    here = ROOT / d
    table = A.outcome_table(here, json.loads((here / "calibration/calibration.json").read_text()))
    dec = A.load_decisions(here)
    for cid, t in table.items():
        if not (t["fault"] and t["design_stratum"] != "S1P" and not t["infra_failures"] and t["reps_agree_O1"] and len(t["O1"]) < 5):
            continue
        vn = t["actions"]["none"]["violations"]
        cats = []
        if conflict(t):
            cats.append("C3")
        elif vn["security"]:
            cats.append("C1")
        elif vn["reliability"] or vn["cost"]:
            cats.append("C2")
        for cat, key in [(c, cid) for c in cats] + [("C4", cid + "-W")]:
            a = dec.get("AAF-14", {}).get(key)
            doms = {e: dec.get(e, {}).get(key) for e in EXPERTS}
            if not a or not all(doms.values()):
                continue
            recs.append({"category": cat, "folder": d, "study": study, "application": app, "case": cid, "decision_key": key,
                         "design": f"{d}:{t['design']}", "O1": t["O1"], "AAF14_action": a, "AAF14_state": STATE_OF.get(a),
                         "AAF14_correct": STATE_OF.get(a) in t["O1"], "domain_actions": doms,
                         "order": hashlib.sha256((SEED + d + ":" + cid).encode()).hexdigest()})

pool = {c: {"correct": sum(1 for r in recs if r["category"] == c and r["AAF14_correct"]),
            "incorrect": sum(1 for r in recs if r["category"] == c and not r["AAF14_correct"])} for c in ["C1", "C2", "C3", "C4"]}
used, chosen, notes = set(), [], []
for cat in ["C3", "C1", "C2", "C4"]:
    first_app = None
    for want in (True, False):
        cand = sorted((r for r in recs if r["category"] == cat and r["AAF14_correct"] == want and r["design"] not in used),
                      key=lambda r: r["order"])
        if not cand:
            notes.append(f"{cat}: stratum correct={want} empty; drawn from the other stratum")
            cand = sorted((r for r in recs if r["category"] == cat and r["design"] not in used), key=lambda r: r["order"])
        if first_app:
            other = [r for r in cand if r["application"] != first_app]
            cand = other or cand
        pick = cand[0]
        used.add(pick["design"]); chosen.append(pick); first_app = first_app or pick["application"]
out = {"rule": "SELECTION_RULE.md", "eligible_pool": pool, "substitutions": notes, "scenarios": chosen}
(Path(__file__).resolve().parent / "selection.json").write_text(json.dumps(out, indent=1))
print(json.dumps(pool), notes)
for r in chosen:
    print(r["category"], r["folder"], r["case"], r["AAF14_state"], r["O1"], r["AAF14_correct"])
