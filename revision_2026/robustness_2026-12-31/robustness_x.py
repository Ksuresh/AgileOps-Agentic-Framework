"""Post hoc robustness exercise (Addendum X item 2). Specification: SPEC.md in this folder (hashed before execution).
Read-only on frozen measurements and decisions; imports the frozen analyze17 functions unchanged; writes only
results.json in this folder. Explicitly post hoc; does not replace any registered result."""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.argv = sys.argv[:1]  # analyze17 reads sys.argv at import; keep its defaults inert
from outcome_study import analyze17 as A  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402

APPS = {"OB": "outcome_study17a", "SS": "outcome_study17b", "OTel": "outcome_study19/measure"}
STATES = ("none", "rollback", "patch", "mitigate", "scale")
FAMILIES = {"H17_2": A.EXPERTS + A.FIXED, "H17_3": A.LLM, "H17_7": A.INDUSTRY, "H17_8": A.LODO, "SUPP_WSM": A.SUPP_WSM}
BOOT = [("AAF-14", "D-Sec-14"), ("AAF-14", "BlockAnyCVE"), ("AAF-14", "D-SRE-14"), ("AAF-15", "D-Sec-14"), ("Abl-noR1", "D-Sec-14")]
HEAD = ["AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE", "PL-B", "D-SRE-14", "D-DevOps-14", "D-FinOps-14",
        "AlwaysRollback", "Dominant", "Canary", "SecGate", "Pipeline", "WSM", "WSM-bonus", "B5-AD", "B6-AD", "B6-14E-AD",
        "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD-GPT", "AlwaysNone"]


def load():
    tables, decs, raw, cals = {}, {}, {}, {}
    for app, d in APPS.items():
        here = ROOT / d
        cal = json.loads((here / "calibration" / "calibration.json").read_text())
        t = A.outcome_table(here, cal)
        dec = A.load_decisions(here)
        reps = defaultdict(list)
        for p in sorted((here / "measurements").glob("rep*/*.json")):
            m = json.loads(p.read_text())
            reps[m["case"]["id"]].append(m)
        for c, v in t.items():
            tables[f"{app}:{c}"] = v
            raw[f"{app}:{c}"] = reps[c]
            cals[f"{app}:{c}"] = cal["p95_threshold_ms"][v["service"]]
        for name, acts in dec.items():
            decs.setdefault(name, {})
            for c, a in acts.items():
                decs[name][f"{app}:{c}"] = a
    return tables, decs, raw, cals


def vectors(ms: list, thr: float, f: float = 2.0, e: float = 1.0, cost: float = 300.0) -> dict:
    """Registered averaging; thresholds scalable. thr = registered p95 threshold (2 x healthy median)."""
    p95_max = thr / 2.0 * f
    out = {}
    for a in STATES:
        xs = [m["outcomes"][a] for m in ms]
        p95 = A.mean([x["http"]["latency_p95_ms"] for x in xs])
        err = A.mean([x["http"]["error_rate_pct"] for x in xs])
        foot = A.mean([x["footprint_cpu_m"] for x in xs])
        sec = any(x["critical_cves_new"] > 0 or x["secret_in_config"] for x in xs)
        out[a] = {"v": (int(p95 is None or p95 > p95_max or err > e), int(sec), int(foot > cost)),
                  "delivered": all(x["feature_delivered"] for x in xs), "foot": foot}
    return out


def o1_of(vec: dict) -> set:
    n = {a: sum(x["v"]) for a, x in vec.items()}
    b = min(n.values())
    return {a for a in n if n[a] == b}


def pareto_of(vec: dict, with_feature: bool = False) -> set:
    def key(a):
        return vec[a]["v"] + ((0 if vec[a]["delivered"] else 1,) if with_feature else ())
    ks = {a: key(a) for a in vec}
    return {a for a in vec if not any(all(x <= y for x, y in zip(ks[b], ks[a])) and ks[b] != ks[a] for b in vec if b != a)}


def sc_from_sets(decs: dict, sets: dict, ids: list) -> dict:
    sc = {}
    for d, acts in decs.items():
        o1 = {}
        for c in ids:
            a = acts.get(c)
            if a is not None:
                o1[c] = STATE_OF.get(a) in sets[c]
        sc[d] = {"O1": o1, "O2": o1}
    return sc


def tests(sc: dict, ids: list, design: dict) -> dict:
    res = {f: A.compare_designs(sc, "AAF-14", m, ids, design) for f, m in FAMILIES.items()}
    res["H17_1"] = A.compare_designs(sc, "AAF-14", ["PL-B"], ids, design, adjust=False)
    res["H17_6"] = A.compare_designs(sc, "AAF-15", ["AAF-14"], ids, design, adjust=False)
    res["bootstrap"] = {f"{a}_minus_{b}": A.design_bootstrap(sc, a, b, ids, design) for a, b in BOOT}
    return res


def counts(sc: dict, ids: list) -> dict:
    out = {}
    for d in HEAD:
        if d in sc:
            got = [i for i in ids if i in sc[d]["O1"]]
            out[d] = {"n": len(got), "correct": sum(sc[d]["O1"][i] for i in got)}
    return out


def main() -> None:
    tables, decs, raw, cals = load()
    prim = sorted(c for c, t in tables.items() if t["fault"] and t["design_stratum"] != "S1P")
    design = {c: f"{c.split(':')[0]}:{tables[c]['design']}" for c in tables}
    res = {"note": "POST HOC robustness exercise (Addendum X); SPEC.md; not confirmatory", "n_primary": len(prim),
           "n_primary_designs": len({design[c] for c in prim})}
    frozen_sets = {c: set(tables[c]["O1"]) for c in tables}
    frozen_o2 = {c: set(tables[c]["O2"]) for c in tables}
    sc0 = A.score(decs, tables, sorted(tables))
    res["frozen_check"] = {d: {"n": len([i for i in prim if i in sc0[d]["O1"]]), "O1": sum(sc0[d]["O1"][i] for i in prim if i in sc0[d]["O1"])}
                           for d in HEAD if d in sc0}

    # R-a: excluding OB
    ids_a = [c for c in prim if not c.startswith("OB:")]
    res["R_a_exclude_OB"] = {"n": len(ids_a), "n_designs": len({design[c] for c in ids_a}),
                             "summary": A.summary(sc0, ids_a), "tests": tests(sc0, ids_a, design)}

    # R-b: 27-setting threshold sweep
    grid = list(itertools.product((1.5, 2.0, 3.0), (0.5, 1.0, 2.0), (200.0, 300.0, 400.0)))
    rows = []
    for f, e, cst in grid:
        sets = {c: o1_of(vectors(raw[c], cals[c], f, e, cst)) for c in prim}
        sc = sc_from_sets(decs, sets, prim)
        rows.append({"rel_factor": f, "err_pct": e, "cost_m": cst, "counts": counts(sc, prim),
                     "mean_o1_set_size": round(sum(len(s) for s in sets.values()) / len(sets), 3)})
    def acc(r, d):
        x = r["counts"].get(d)
        return x["correct"] / x["n"] if x and x["n"] else None
    comps = [d for d in HEAD if d != "AAF-14"]
    res["R_b_threshold_sweep"] = {
        "settings": len(rows), "rows": rows,
        "range": {d: [min(r["counts"][d]["correct"] for r in rows), max(r["counts"][d]["correct"] for r in rows)] for d in HEAD if d in rows[0]["counts"]},
        "AAF14_ge": {d: sum(acc(r, "AAF-14") >= acc(r, d) for r in rows) for d in comps if d in rows[0]["counts"]},
        "AAF14_gt": {d: sum(acc(r, "AAF-14") > acc(r, d) for r in rows) for d in comps if d in rows[0]["counts"]},
        "AAF15_vs_DSec": {"ge": sum(acc(r, "AAF-15") >= acc(r, "D-Sec-14") for r in rows), "gt": sum(acc(r, "AAF-15") > acc(r, "D-Sec-14") for r in rows)},
        "AblnoR1_vs_DSec": {"ge": sum(acc(r, "Abl-noR1") >= acc(r, "D-Sec-14") for r in rows), "gt": sum(acc(r, "Abl-noR1") > acc(r, "D-Sec-14") for r in rows)},
        "default_reproduces_frozen": all(next(r for r in rows if (r["rel_factor"], r["err_pct"], r["cost_m"]) == (2.0, 1.0, 300.0))["counts"][d]["correct"]
                                         == res["frozen_check"][d]["O1"] for d in HEAD if d in res["frozen_check"])}

    # R-c: replicate-agreeing cases
    ids_c = [c for c in prim if tables[c]["reps_agree_O1"]]
    res["R_c_replicate_agreeing"] = {"n": len(ids_c), "n_designs": len({design[c] for c in ids_c}),
                                     "per_app": {app: f"{sum(1 for c in ids_c if c.startswith(app + ':'))}/{sum(1 for c in prim if c.startswith(app + ':'))}" for app in APPS},
                                     "summary": A.summary(sc0, ids_c), "tests": tests(sc0, ids_c, design)}

    # R-d: random-chance baseline
    dists = {"d1_uniform_5_states": {s: 0.2 for s in STATES},
             "d2_uniform_8_labels": {"none": 3 / 8, "rollback": 2 / 8, "patch": 1 / 8, "mitigate": 1 / 8, "scale": 1 / 8}}
    rd = {}
    for name, p in dists.items():
        out = {}
        for oracle, sets in (("O1", frozen_sets), ("O2", frozen_o2)):
            for scope, ids in (("pooled", prim), *[(app, [c for c in prim if c.startswith(app + ":")]) for app in APPS]):
                ps = [sum(p[s] for s in sets[c]) for c in ids]
                mu, var = sum(ps), sum(x * (1 - x) for x in ps)
                out[f"{oracle}_{scope}"] = {"n": len(ids), "expected": round(mu, 2), "ci95": [round(mu - 1.96 * math.sqrt(var), 2), round(mu + 1.96 * math.sqrt(var), 2)],
                                            "expected_pct": round(100 * mu / len(ids), 1)}
        rd[name] = out
    res["R_d_chance_baseline"] = rd

    # R-e: Pareto non-dominance
    re_ = {}
    for name, wf in (("e1_three_violation_types", False), ("e2_plus_feature_loss", True)):
        sets = {c: pareto_of(vectors(raw[c], cals[c]), wf) for c in prim}
        sc = sc_from_sets(decs, sets, prim)
        re_[name] = {"mean_set_size": round(sum(len(s) for s in sets.values()) / len(sets), 3),
                     "mean_o1_set_size": round(sum(len(frozen_sets[c]) for c in prim) / len(prim), 3),
                     "counts": counts(sc, prim), "tests": tests(sc, prim, design)}
    res["R_e_pareto"] = re_

    # R-f: imperfect patch / mitigation
    rf = {}
    base_vec = {c: vectors(raw[c], cals[c]) for c in prim}
    for variant, acts in (("both", ("patch", "mitigate")), ("patch_only", ("patch",)), ("mitigate_only", ("mitigate",))):
        rf[variant] = {}
        for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            exp = defaultdict(float); n = defaultdict(int)
            for c in prim:
                realisations = []
                for fails in itertools.product((False, True), repeat=len(acts)):
                    w = 1.0
                    vec = {a: dict(base_vec[c][a]) for a in STATES}
                    for a, fl in zip(acts, fails):
                        w *= q if fl else (1 - q)
                        if fl:
                            vec[a] = dict(base_vec[c]["none"])
                    if w > 0:
                        realisations.append((w, o1_of(vec)))
                for d in HEAD:
                    lab = decs.get(d, {}).get(c)
                    if lab is None:
                        continue
                    st = STATE_OF.get(lab)
                    exp[d] += sum(w for w, s in realisations if st in s); n[d] += 1
            row = {d: {"n": n[d], "expected_correct": round(exp[d], 2), "pct": round(100 * exp[d] / n[d], 1)} for d in HEAD if n[d]}
            row["diffs_pts"] = {f"{a}_minus_{b}": round(row[a]["pct"] - row[b]["pct"], 1) for a in ("AAF-14", "AAF-15", "Abl-noR1") for b in ("D-Sec-14", "BlockAnyCVE")}
            rf[variant][str(q)] = row
    res["R_f_imperfect_actions"] = rf
    res["R_f_q0_reproduces_frozen"] = all(abs(rf["both"]["0.0"][d]["expected_correct"] - res["frozen_check"][d]["O1"]) < 1e-9 for d in HEAD if d in res["frozen_check"])
    (HERE / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    print("ok", res["R_b_threshold_sweep"]["default_reproduces_frozen"], res["R_f_q0_reproduces_frozen"])


if __name__ == "__main__":
    main()
