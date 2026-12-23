"""Check that revision_2026/priority_list.py (frozen Study 17 decider) equals the post hoc version in round3_analyses.py
on every Studies 9-16 variant (full, withheld)."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import importlib.util
spec = importlib.util.spec_from_file_location("r3", ROOT / "revision_2026" / "round3_analyses.py")
src = (ROOT / "revision_2026" / "round3_analyses.py").read_text()
ns = {}
exec(src[src.index("def _n(x):"):src.index("FEATS = [")], ns)
from revision_2026 import priority_list as P
n = diff = 0
for st in ("outcome_study", "outcome_study12", "outcome_study13", "outcome_study14", "outcome_study15", "outcome_study16"):
    for v in json.loads((ROOT / st / "decisions" / "variants.json").read_text()):
        for b in (True, False):
            n += 1
            diff += ns["pl"](ns["features"](v["evidence"]), b) != P.pl(P.features(v["evidence"]), b)
print(f"variants x lists checked: {n}; differences: {diff}")
assert diff == 0
