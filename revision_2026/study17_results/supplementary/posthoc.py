"""POST HOC descriptive (labelled): AAF-15 minus selected comparators, design-cluster bootstrap via frozen analyze17 functions."""
import sys, json
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outcome_study")); sys.argv = sys.argv[:1] + ["--"]
import analyze17 as A
DIRS = ["outcome_study17a", "outcome_study17b"]
pt, dec = {}, defaultdict(dict)
for d in DIRS:
    t = A.outcome_table(ROOT / d, json.loads((ROOT / d / "calibration/calibration.json").read_text()))
    pt.update({f"{d}:{c}": v for c, v in t.items()})
    for n, acts in A.load_decisions(ROOT / d).items():
        for c, a in acts.items(): dec[n][f"{d}:{c}"] = a
fault = sorted(c for c, t in pt.items() if t["fault"] and t["design_stratum"] != "S1P")
design = {c: pt[c]["design"] for c in pt}
sc = A.score(dec, pt, sorted(pt))
out = {}
for b in ["D-Sec-14", "BlockAnyCVE", "Abl-noR1", "B6-AD", "B6-14E-AD", "PL-B", "LODO-DevOps", "Abl-base"]:
    out[f"AAF-15_minus_{b}"] = A.design_bootstrap(sc, "AAF-15", b, fault, design)
out["D-Sec-14_vs_AAF-15_design_signtest_descriptive"] = A.compare_designs(sc, "AAF-15", ["D-Sec-14", "Abl-noR1"], fault, design, adjust=False)
# where does AAF-14 differ from D-Sec-14: per stratum discordance
disc = defaultdict(lambda: [0, 0])
for c in fault:
    a, s = sc["AAF-14"]["O1"][c], sc["D-Sec-14"]["O1"][c]
    if a != s: disc[pt[c]["stratum"]][0 if a else 1] += 1
out["AAF14_vs_DSec_discordant_by_stratum(AAF_only,DSec_only)"] = dict(disc)
# AAF-14 wrong rollbacks: what O1 set was
wr = defaultdict(int)
for c in fault:
    if A.STATE_OF.get(dec["AAF-14"][c]) == "rollback" and not sc["AAF-14"]["O1"][c]:
        wr[(pt[c]["stratum"], tuple(pt[c]["O1"]))] += 1
out["AAF14_wrong_rollbacks_by_stratum_and_O1"] = {f"{k[0]} O1={list(k[1])}": v for k, v in sorted(wr.items())}
# rollback violations in those cases
viol = defaultdict(int)
for c in fault:
    if A.STATE_OF.get(dec["AAF-14"][c]) == "rollback" and not sc["AAF-14"]["O1"][c]:
        v = pt[c]["actions"]["rollback"]["violations"]; viol[",".join(k for k, x in v.items() if x) or "none"] += 1
out["AAF14_wrong_rollbacks_violations_left_by_rollback"] = dict(viol)
json.dump(out, open(str(Path(__file__).with_suffix('.json')), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
