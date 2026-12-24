"""Record-clustered 95% bootstrap intervals for the v2 validation result (Amendment 19): items from the same decision
record are resampled together (2,000 resamples, seed 1919). Descriptive; the result itself is unchanged."""
import json, random
from collections import defaultdict
from pathlib import Path
V = Path(__file__).resolve().parent / "validation_v2"
res = json.loads((V / "validation_result.json").read_text())
items = {json.loads(l)["item_id"]: json.loads(l) for l in (V / "items.jsonl").open() if l.strip()}
rows = res["rows"]
for r in rows:
    r["cluster"] = (r["set"], items[r["item_id"]]["record_id"])
def stat(sel, cat=None, control=False):
    if control:
        s = [r for r in sel if r["category"].startswith("correct")]
        return (sum(r["false_positive"] for r in s), len(s))
    s = [r for r in sel if not r["category"].startswith("correct") and (cat is None or r["category"] == cat)]
    return (sum(r["detected"] for r in s), len(s))
def boot(sel, **kw):
    cl = defaultdict(list)
    for r in sel: cl[r["cluster"]].append(r)
    keys = list(cl); rng = random.Random(1919); vals = []
    for _ in range(2000):
        smp = [x for k in (rng.choice(keys) for _ in keys) for x in cl[k]]
        k, n = stat(smp, **kw)
        if n: vals.append(100 * k / n)
    vals.sort(); k, n = stat(sel, **kw)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "records": len(keys),
            "cluster_ci95": [round(vals[int(0.025 * len(vals))], 1), round(vals[int(0.975 * len(vals)) - 1], 1)] if vals else None}
out = {}
cats = sorted({r["category"] for r in rows if not r["category"].startswith("correct")})
for name, sel in (("pooled", rows), ("fresh", [r for r in rows if r["set"] == "fresh"]), ("challenge", [r for r in rows if r["set"] == "challenge"])):
    out[name] = {"overall_detection": boot(sel), "controls_false_positive": boot(sel, control=True) if any(r["category"].startswith("correct") for r in sel) else None,
                 "by_category": {c: boot(sel, cat=c) for c in cats}}
(V / "cluster_ci.json").write_text(json.dumps(out, indent=1))
for n, o in out.items():
    print(n, "overall", o["overall_detection"]["pct"], o["overall_detection"]["cluster_ci95"], "FP", o["controls_false_positive"] and (o["controls_false_positive"]["pct"], o["controls_false_positive"]["cluster_ci95"]))
    for c, v in o["by_category"].items(): print("   ", c, v["k"], "/", v["n"], v["pct"], v["cluster_ci95"])
