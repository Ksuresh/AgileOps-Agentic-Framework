"""Supplementary convenience wrapper (not a registered script): primary vs the two registered majority-rule
sensitivities, side by side, using frozen analyze17 functions unchanged (imported). Pooled fault set."""
import sys, json
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outcome_study"))
sys.argv = sys.argv[:1] + ["--"]
import analyze17 as A
DIRS = ["outcome_study17a", "outcome_study17b"]
tables = {d: A.outcome_table(ROOT / d, json.loads((ROOT / d / "calibration/calibration.json").read_text())) for d in DIRS}
pt = {f"{d}:{c}": t for d in DIRS for c, t in tables[d].items()}
out = {}
for rule in ("primary", "errors_as_escalation", "studies_9_16"):
    dec = defaultdict(dict)
    for d in DIRS:
        for n, acts in A.load_decisions(ROOT / d, rule).items():
            for c, a in acts.items():
                dec[n][f"{d}:{c}"] = a
    r = A.analyse(pt, dec)
    out[rule] = {"fault_cases": r["fault_cases"], "primary_design_level": r["primary_design_level"],
                 "boot": r["design_bootstrap_AAF14_minus"], "escalations": r["escalations_fault_full"]}
json.dump(out, open(str(Path(__file__).with_suffix('.json')), "w"), indent=1, default=str)
for rule, r in out.items():
    print("==", rule)
    for d in ["AAF-14","AAF-15","B5-AD","B5-ADR","B6-AD","B6-14E-AD"]:
        v = r["fault_cases"][d]; print(f"  {d:10s} {v['O1']}/{v['n']} esc {r['escalations'][d]}")
    for fam in ("H17_3",):
        for b, x in r["primary_design_level"][fam].items():
            if not x.get("missing"): print(f"  {fam} {b}: +{x['designs_a_better']} -{x['designs_b_better']} p={x['p_exact']:.4g} holm={x['p_holm']:.4g} boot={r['boot'].get(b)}")
    print("  H17_6", r["primary_design_level"]["H17_6"])
