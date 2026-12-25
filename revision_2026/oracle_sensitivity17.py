"""Study 17 Amendment 22: oracle sensitivity to governance preferences (supplementary, descriptive).

Specified and frozen after measurement began and before any Study 17 decision was scored or inspected.

Six strict lexicographic oracles O3-<order>, one per permutation of the three binary violation domains
S (security), R (reliability), C (cost; the resource-footprint proxy). For a case with measured actions A and binary
violation vector v(a) = (v_S(a), v_R(a), v_C(a)), taken unchanged from outcome_study/analyze17.outcome_table
(same replicate aggregation, same thresholds):
    O3_pi = { a in A : (v_pi1(a), v_pi2(a), v_pi3(a)) is lexicographically minimal over A }
All tied actions are kept; no feature or footprint tie-break inside O3. O1 (primary) and O2 (secondary) are unchanged.
A decider is credited when its mapped action (outcome_study/analyze.STATE_OF, unchanged) is in the set.

Reported per application and pooled, for the primary analysis set (fault cases, design strata other than S1P) and for
all cases:
  - accuracy of every decider under O1, O2 and each O3 (analyze17.summary: counts, Wilson intervals);
  - paired differences AAF-14 minus each comparator of the registered families, with design-cluster bootstrap 95%
    intervals (analyze17.design_bootstrap, seed 1717);
  - oracle diagnostics: share of cases with a single accepted action, mean accepted-set size, share of cases whose set
    differs from O1, and replicate agreement (identical sets from replicate 1 alone and replicate 2 alone).
Descriptive only: no p-values, no hypothesis tests, no acceptance criteria; nothing here changes the primary analysis or
validity rule 6a.

Usage (only after decisions exist): python3 revision_2026/oracle_sensitivity17.py outcome_study17a outcome_study17b
Writes revision_2026/results/oracle_sensitivity17.json. Imports analyze17 unchanged."""
from __future__ import annotations

import itertools
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outcome_study"))
_ARGV = list(sys.argv)
sys.argv = sys.argv[:1] + ["--"]  # analyze17 reads sys.argv at import; keep its DIRS default harmless
import analyze17 as A  # noqa: E402

DOMAIN = {"S": "security", "R": "reliability", "C": "cost"}
ORDERS = {"O3-" + "".join(p): tuple(DOMAIN[x] for x in p) for p in itertools.permutations("SRC")}
# O3-SRC, O3-SCR, O3-RSC, O3-RCS, O3-CSR, O3-CRS
FAMILIES = {"H17_1": ["PL-B"], "H17_2": A.EXPERTS + A.FIXED, "H17_3": A.LLM, "H17_6": ["AAF-15"], "H17_7": A.INDUSTRY,
            "H17_8": A.LODO, "S17_WSM": A.SUPP_WSM}


def o3_set(actions: dict, order: tuple) -> list[str]:
    """Lexicographically minimal violation vectors under `order`; all ties kept."""
    key = {a: tuple(int(bool(x["violations"][d])) for d in order) for a, x in actions.items()}
    best = min(key.values())
    return sorted(a for a in key if key[a] == best)


def with_oracle(table: dict, name: str) -> dict:
    """Copy of the outcome table whose "O1" field holds the named oracle's set, so analyze17's unchanged scoring,
    summary and bootstrap functions score against it. O2 is left as is and not reported from these copies."""
    out = {}
    for c, t in table.items():
        t2 = dict(t)
        t2["O1"] = t["O1"] if name == "O1" else t["O2"] if name == "O2" else o3_set(t["actions"], ORDERS[name])
        out[c] = t2
    return out


def table_for_rep(here: Path, cal: dict, rep: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "measurements").mkdir()
        shutil.copytree(here / "measurements" / rep, t / "measurements" / rep)
        return A.outcome_table(t, cal)


def diagnostics(table: dict, ids: list[str], rep_tables: list[dict]) -> dict:
    out = {}
    for name in ["O1", "O2", *ORDERS]:
        sets = {c: with_oracle({c: table[c]}, name)[c]["O1"] for c in ids}
        o1 = {c: table[c]["O1"] for c in ids}
        agree = None
        if len(rep_tables) == 2:
            r = [with_oracle(rt, name) for rt in rep_tables]
            common = [c for c in ids if c in r[0] and c in r[1]]
            agree = f"{sum(r[0][c]['O1'] == r[1][c]['O1'] for c in common)}/{len(common)}"
        n = len(ids)
        out[name] = {"n": n,
                     "unique_pct": round(100 * sum(len(s) == 1 for s in sets.values()) / n, 1) if n else None,
                     "mean_set_size": round(sum(len(s) for s in sets.values()) / n, 2) if n else None,
                     "differs_from_O1_pct": round(100 * sum(sets[c] != o1[c] for c in ids) / n, 1) if n else None,
                     "replicate_agreement": agree}
    return out


def evaluate(table: dict, dec: dict, rep_tables: list[dict]) -> dict:
    design = {c: table[c]["design"] for c in table}
    pops = {"primary_fault": sorted(c for c in table if table[c]["fault"] and table[c]["design_stratum"] != "S1P"),
            "all_cases": sorted(table)}
    res = {}
    for pop, ids in pops.items():
        block = {"n_cases": len(ids), "n_designs": len({design[c] for c in ids}),
                 "diagnostics": diagnostics(table, ids, rep_tables), "by_oracle": {}}
        for name in ["O1", *ORDERS]:
            sc = A.score(dec, with_oracle(table, name), sorted(table))
            block["by_oracle"][name] = {
                "accuracy": {d: {k: v[k] for k in ("n", "O1", "O1_ci")} for d, v in A.summary(sc, ids).items()},
                "AAF14_minus": {f: {b: A.design_bootstrap(sc, "AAF-14", b, ids, design) for b in comps if b in sc}
                                for f, comps in FAMILIES.items()} if "AAF-14" in sc else {}}
        res[pop] = block
    return res


def load(study: str) -> tuple[dict, dict, list[dict]]:
    here = ROOT / study
    cal = json.loads((here / "calibration" / "calibration.json").read_text())
    reps = sorted(p.name for p in (here / "measurements").glob("rep*"))
    return A.outcome_table(here, cal), A.load_decisions(here), [table_for_rep(here, cal, r) for r in reps]


def main(studies: list[str]) -> dict:
    out = {"note": "Amendment 22: supplementary descriptive oracle sensitivity; no tests; O1 primary, O2 secondary, "
                   "rule 6a unchanged.", "orders": {k: list(v) for k, v in ORDERS.items()}, "by_application": {}}
    pooled_t, pooled_d, pooled_r = {}, {}, [{}, {}]
    for s in studies:
        t, d, r = load(s)
        out["by_application"][s] = evaluate(t, d, r)
        pooled_t.update(t)
        for k, v in d.items():
            pooled_d.setdefault(k, {}).update(v)
        if len(r) == 2:
            pooled_r[0].update(r[0]); pooled_r[1].update(r[1])
    out["pooled"] = evaluate(pooled_t, pooled_d, pooled_r if pooled_r[0] and pooled_r[1] else [])
    return out


if __name__ == "__main__":
    studies = _ARGV[1:] or ["outcome_study17a", "outcome_study17b"]
    r = main(studies)
    dest = ROOT / "revision_2026" / "results" / "oracle_sensitivity17.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(r, indent=1, default=str))
    print(f"wrote {dest.relative_to(ROOT)}")
