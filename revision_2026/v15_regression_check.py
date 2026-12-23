"""Development check of rule set v1.5 against v1.4 on all existing outcome-study evidence (Studies 9, 12-16), full
evidence and withheld variants. Not confirmatory: v1.5 is tested confirmatorily only in Study 17. Writes
revision_2026/v15_regression_check.json.
Uses the evidence exactly as the deciders saw it (variants.json). Studies 9, 12 and 13 have no pre-release baseline in that
evidence, so their counts differ from the Study 14 protocol's development check, which used each case's measured
previous-release state as the baseline."""
from __future__ import annotations
import copy, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outcome_study.analyze import STATE_OF  # noqa: E402
from outcome_study.analyze_gpt import load  # noqa: E402
from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14  # noqa: E402
from agentic_experiments.rules_v15 import deterministic_assessment_v15 as V15  # noqa: E402

out = {}
for st in ("outcome_study", "outcome_study12", "outcome_study13", "outcome_study14", "outcome_study15", "outcome_study16"):
    vp = ROOT / st / "decisions" / "variants.json"
    if not vp.exists():
        continue
    variants = {v["id"]: v for v in json.loads(vp.read_text())}
    table = load(st)[1]
    res = {"full": {"n": 0, "v14_O1": 0, "v15_O1": 0, "v14_O2": 0, "v15_O2": 0}, "withheld": {"n": 0, "v14_O1": 0, "v15_O1": 0}, "differ": []}
    for vid, v in variants.items():
        base = vid[:-2] if vid.endswith("-W") else vid
        t = table.get(base)
        if t is None:
            continue
        a14 = STATE_OF.get(V14(copy.deepcopy(v["evidence"]))["selected_action"])
        a15r = V15(copy.deepcopy(v["evidence"]))
        a15 = STATE_OF.get(a15r["selected_action"])
        k = "withheld" if vid.endswith("-W") else "full"
        r = res[k]; r["n"] += 1
        r["v14_O1"] += a14 in t["O1"]; r["v15_O1"] += a15 in t["O1"]
        if k == "full":
            r["v14_O2"] += a14 in t["O2"]; r["v15_O2"] += a15 in t["O2"]
        if a14 != a15:
            res["differ"].append({"case": vid, "v14": a14, "v15": a15, "v15_label": a15r["selected_action"],
                                  "rule": a15r.get("v15_rule"), "O1": t["O1"]})
    out[st] = res
(ROOT / "revision_2026" / "v15_regression_check.json").write_text(json.dumps(out, indent=1))
for st, r in out.items():
    print(st, "full", r["full"], "withheld", r["withheld"], "differ", len(r["differ"]))
    for d in r["differ"][:40]:
        print("   ", d)
