"""Study 17 validity rule 6a, replicate part: exact-set O1 agreement between replicate 1 and replicate 2.

Uses outcome_study/analyze17.py unchanged: the per-case field reps_agree_O1 (O1 computed from each replicate alone, exact
set equality), and outcome_table on each replicate alone for the per-replicate violations. Population: every case of the
application (rule 6a: "fewer than 80% of cases have identical O1 sets in both replicates"). No decider is read.

Usage: python3 revision_2026/validity17.py outcome_study17a outcome_study17b
Writes revision_2026/results/validity17.json and prints the report."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outcome_study"))
_ARGV = list(sys.argv)
sys.argv = sys.argv[:1] + ["--"]
import analyze17 as A  # noqa: E402

ACTS = ("none", "rollback", "patch", "mitigate", "scale")


def table_for_rep(here: Path, cal: dict, rep: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "measurements").mkdir()
        shutil.copytree(here / "measurements" / rep, t / "measurements" / rep)
        return A.outcome_table(t, cal)


def vec(t: dict) -> dict:
    return {a: "".join(k for k, d in (("S", "security"), ("R", "reliability"), ("C", "cost")) if t["actions"][a]["violations"][d]) or "-"
            for a in ACTS}


def study(name: str) -> dict:
    here = ROOT / name
    cal = json.loads((here / "calibration" / "calibration.json").read_text())
    both = A.outcome_table(here, cal)
    r1, r2 = table_for_rep(here, cal, "rep1"), table_for_rep(here, cal, "rep2")
    ids = sorted(both)
    assert all(both[c]["n_reps"] == 2 for c in ids), "a case lacks two replicates"
    by_svc = defaultdict(lambda: [0, 0])
    dis = []
    for c in ids:
        ok = both[c]["reps_agree_O1"]
        assert ok == (r1[c]["O1"] == r2[c]["O1"]), f"{c}: per-replicate tables disagree with analyze17"
        by_svc[both[c]["service"]][0] += ok; by_svc[both[c]["service"]][1] += 1
        if not ok:
            dis.append({"case": c, "service": both[c]["service"], "design_stratum": both[c]["design_stratum"],
                        "fault": both[c]["fault"], "O1_rep1": r1[c]["O1"], "O1_rep2": r2[c]["O1"], "O1_both": both[c]["O1"],
                        "violations_rep1": vec(r1[c]), "violations_rep2": vec(r2[c]),
                        "infra_failures": both[c]["infra_failures"]})
    agree = sum(both[c]["reps_agree_O1"] for c in ids)
    return {"cases": len(ids), "agree": agree, "pct": round(100 * agree / len(ids), 1),
            "passes_80pct": agree / len(ids) >= 0.80,
            "by_service": {s: {"agree": a, "n": n, "pct": round(100 * a / n, 1)} for s, (a, n) in sorted(by_svc.items())},
            "disagreements": dis}


if __name__ == "__main__":
    studies = _ARGV[1:] or ["outcome_study17a", "outcome_study17b"]
    res = {s: study(s) for s in studies}
    dest = ROOT / "revision_2026" / "results" / "validity17.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=1))
    for s, r in res.items():
        print(f"{s}: {r['agree']}/{r['cases']} = {r['pct']}%  pass80={r['passes_80pct']}  by service {r['by_service']}")
        for d in r["disagreements"]:
            print(f"  {d['case']:8s} {d['service']:12s} {d['design_stratum']:4s} rep1 {d['O1_rep1']} | rep2 {d['O1_rep2']}"
                  f" | v1 {d['violations_rep1']} | v2 {d['violations_rep2']} | infra {len(d['infra_failures'])}")
