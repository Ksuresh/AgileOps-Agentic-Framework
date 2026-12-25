"""Three-way comparison on SYNTHETIC data only: predetermined EXPECTED.json vs the frozen analysis (analyze17.py output +
oracle_sensitivity17.o3_set) vs the independent implementation (indep_score17.py output).

Usage: python3 verification_scoring/compare17.py <synthetic_dir> [<indep_out.json>]
Refuses to run on any directory that does not contain EXPECTED.json (guard against real study directories).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATE_OF = {"Rollback to stable deployment": "rollback", "Block release and fix pipeline": "rollback", "Patch or block release": "patch",
            "Mitigate and monitor": "mitigate", "Scale adjustment": "scale", "No action (observe)": "none",
            "Review scaling policy": "none", "Escalate for evidence/human review": "none"}


def frozen_view(sd: Path) -> dict:
    """Map the frozen implementation's outputs onto the comparison schema."""
    r = json.loads((sd / "analysis17.json").read_text())
    sys.argv = sys.argv[:1] + ["--"]
    sys.path.insert(0, str(ROOT / "outcome_study"))
    sys.path.insert(0, str(ROOT / "revision_2026"))
    import analyze17 as A  # noqa: E402
    import oracle_sensitivity17 as O  # noqa: E402  (functions only; its __main__ is NOT run)
    cal = json.loads((sd / "calibration" / "calibration.json").read_text())
    table = A.outcome_table(sd, cal)
    dec = A.load_decisions(sd)
    v = {"cases": {}, "decided_state": {}, "summary_primary_fault": {}, "exec_mcnemar": {}, "design_sign": {}, "O3": {}}
    for c, t in table.items():
        v["cases"][c] = {"O1": t["O1"], "O2": t["O2"], "fault": t["fault"], "primary": t["fault"] and t["design_stratum"] != "S1P",
                         "design": t["design"], "discriminating": t["discriminating"],
                         "violations": {a: t["actions"][a]["violations"] for a in t["actions"]}}
        v["O3"][c] = {name: O.o3_set(t["actions"], order) for name, order in O.ORDERS.items()}
    for d, cs in dec.items():
        v["decided_state"][d] = {c: STATE_OF.get(a) for c, a in cs.items() if not c.endswith(("-W", "-NB"))}
    for d, s in r["fault_cases"].items():
        v["summary_primary_fault"][d] = {"n": s["n"], "O1": s["O1"], "O2": s["O2"], "O1_wilson95_pct": s["O1_ci"],
                                         "O2_wilson95_pct": s["O2_ci"]}
    ex = {"H17_1": r["H17_1"]["mcnemar"], "H17_2": r["H17_2"], "H17_3": r["H17_3"], "H17_6": r["H17_6"]["all_fault"],
          "H17_7": r["H17_7_industry"]}
    for fam, tab in ex.items():
        v["exec_mcnemar"][fam] = {b: {k: x.get(k) for k in ("a_only", "b_only", "p_exact", "p_holm")} for b, x in tab.items()}
    for fam in ("H17_1", "H17_2", "H17_3", "H17_6", "H17_7"):
        tab = r["primary_design_level"][fam]
        v["design_sign"][fam] = {b: {k: x.get(k) for k in ("designs_a_better", "designs_b_better", "p_exact", "p_holm")}
                                 for b, x in tab.items()}
    return v


def diff(name_a, a, name_b, b, path="", out=None, tol=1e-9):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ("missing", "n"):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {name_a if k in a else name_b}")
                continue
            diff(name_a, a[k], name_b, b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None or abs(float(a) - float(b)) > tol:
            out.append(f"{path}: {name_a}={a} {name_b}={b}")
    elif isinstance(a, list) and isinstance(b, list):
        if [round(x, 6) if isinstance(x, float) else x for x in a] != [round(x, 6) if isinstance(x, float) else x for x in b]:
            out.append(f"{path}: {name_a}={a} {name_b}={b}")
    elif a != b:
        out.append(f"{path}: {name_a}={a} {name_b}={b}")
    return out


def restrict(view: dict, exp: dict) -> dict:
    """Compare only keys present in EXPECTED (EXPECTED lists only predetermined items)."""
    if isinstance(exp, dict) and isinstance(view, dict):
        return {k: restrict(view[k], exp[k]) if k in view else view.get(k) for k in exp if k in view}
    return view


def main():
    argv = list(sys.argv)
    sd = Path(argv[1]).resolve()
    if not (sd / "EXPECTED.json").exists():
        sys.exit("refusing: not a synthetic directory (no EXPECTED.json)")
    exp = json.loads((sd / "EXPECTED.json").read_text())
    exp_cmp = {k: exp[k] for k in ("cases", "decided_state", "summary_primary_fault", "exec_mcnemar", "design_sign", "O3")}
    fro = frozen_view(sd)
    report = {"frozen_vs_expected": diff("frozen", restrict(fro, exp_cmp), "expected", exp_cmp)}
    if len(argv) > 2:
        ind = json.loads(Path(argv[2]).read_text())
        report["indep_vs_expected"] = diff("indep", restrict(ind, exp_cmp), "expected", exp_cmp)
        report["frozen_vs_indep"] = diff("frozen", restrict(fro, ind), "indep", ind)
    print(json.dumps({k: {"n_differences": len(v), "differences": v[:200]} for k, v in report.items()}, indent=1))


if __name__ == "__main__":
    main()
