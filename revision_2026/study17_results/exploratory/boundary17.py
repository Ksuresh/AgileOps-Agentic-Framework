"""Study 17 boundary-condition analysis (EXPLORATORY, post-unblinding). Definitions: DEFINITIONS.md in this folder
(fixed and hashed before this script was first run). Imports the frozen outcome_study/analyze17.py unchanged.
Writes boundary17.json next to this file. No hypothesis tests or p-values."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "outcome_study"))
sys.argv = sys.argv[:1] + ["--"]
import analyze17 as A  # noqa: E402

DIRS = ["outcome_study17a", "outcome_study17b"]
DECIDERS = ["AAF-14", "AAF-15", "Abl-noR1", "Abl-base", "Abl-noR2", "D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14",
            "BlockAnyCVE", "SecGate", "Canary", "PL-B", "PL", "Dominant", "Pipeline", "WSM", "WSM-bonus", "AlwaysRollback",
            "AlwaysNone", "B6-AD", "B6-14E-AD"]
DOM = ("security", "reliability", "cost")
ABBR = {"security": "S", "reliability": "R", "cost": "C"}

table, dec = {}, defaultdict(dict)
for d in DIRS:
    t = A.outcome_table(ROOT / d, json.loads((ROOT / d / "calibration/calibration.json").read_text()))
    table.update({f"{d}:{c}": v for c, v in t.items()})
    for n, acts in A.load_decisions(ROOT / d).items():
        for c, a in acts.items():
            dec[n][f"{d}:{c}"] = a
design = {c: table[c]["design"] for c in table}
primary = sorted(c for c, t in table.items() if t["fault"] and t["design_stratum"] != "S1P")
fault_all = sorted(c for c, t in table.items() if t["fault"])
healthy = sorted(c for c, t in table.items() if not t["fault"])


def profile(c):
    v = table[c]["actions"]["none"]["violations"]
    p = "".join(ABBR[k] for k in DOM if v[k])
    return "P-" + (p or "0")


def group(c):
    v = table[c]["actions"]["none"]["violations"]
    if v["security"]:
        return "SEC-involved"
    return "NON-SEC" if (v["reliability"] or v["cost"]) else "P-0"


def conflict(c):
    acts = table[c]["actions"]
    if min(a["n_violations"] for a in acts.values()) < 1:
        return False
    vn = acts["none"]["violations"]
    clearable = [d for d in DOM if vn[d] and any(not acts[a]["violations"][d] for a in acts)]
    return len(clearable) >= 2


def rb_sec_conflict(c):
    acts = table[c]["actions"]
    return bool(acts["none"]["violations"]["reliability"] and not acts["rollback"]["violations"]["reliability"]
                and acts["rollback"]["violations"]["security"])


def measures(d, ids):
    out = {"n": 0, "O1": 0, "O2": 0, "unnecessary_rollbacks": 0, "missed_rollbacks": 0, "rollback_only_cases": 0,
           "left_S": 0, "left_R": 0, "left_C": 0, "excess_violations": 0, "feature_kept": 0,
           "feature_O1_possible": 0, "feature_O1_achieved": 0, "chosen": defaultdict(int)}
    for c in ids:
        a = dec.get(d, {}).get(c)
        if a is None:
            continue
        st = A.STATE_OF.get(a)
        t, acts = table[c], table[c]["actions"]
        out["n"] += 1; out["chosen"][st] += 1
        ok1 = st in t["O1"]
        out["O1"] += ok1; out["O2"] += st in t["O2"]
        out["unnecessary_rollbacks"] += st == "rollback" and not ok1
        if t["O1"] == ["rollback"]:
            out["rollback_only_cases"] += 1; out["missed_rollbacks"] += st != "rollback"
        v = acts[st]["violations"]
        out["left_S"] += v["security"]; out["left_R"] += v["reliability"]; out["left_C"] += v["cost"]
        out["excess_violations"] += acts[st]["n_violations"] - t["min_violations"]
        out["feature_kept"] += acts[st]["delivered"]
        if any(acts[x]["delivered"] for x in t["O1"]):
            out["feature_O1_possible"] += 1; out["feature_O1_achieved"] += ok1 and acts[st]["delivered"]
    out["chosen"] = dict(out["chosen"])
    n = out["n"] or 1
    out["O1_pct"] = round(100 * out["O1"] / n, 1); out["O2_pct"] = round(100 * out["O2"] / n, 1)
    out["mean_excess"] = round(out["excess_violations"] / n, 3)
    return out


def boot(a, b, ids):
    sc = A.score({k: dec[k] for k in (a, b) if k in dec}, table, ids)
    return A.design_bootstrap(sc, a, b, ids, design)


res = {"note": "EXPLORATORY post-unblinding analysis; see DEFINITIONS.md. No tests, no p-values.",
       "population": {"primary": len(primary), "primary_designs": len({design[c] for c in primary}),
                      "fault_all_incl_S1P": len(fault_all), "healthy": len(healthy)}}
groups = {
    "ALL_primary": primary,
    **{g: [c for c in primary if group(c) == g] for g in ("SEC-involved", "NON-SEC", "P-0")},
    **{p: [c for c in primary if profile(c) == p] for p in sorted({profile(c) for c in primary})},
    "CONFLICT": [c for c in primary if conflict(c)], "NO-CONFLICT": [c for c in primary if not conflict(c)],
    "RB-SEC-CONFLICT": [c for c in primary if rb_sec_conflict(c)],
    "registered_S1": [c for c in primary if table[c]["stratum"] == "S1"],
    "registered_S2": [c for c in primary if table[c]["stratum"] == "S2"],
    "registered_S4": [c for c in primary if table[c]["stratum"] == "S4"],
}
res["group_sizes"] = {g: {"executions": len(ids), "designs": len({design[c] for c in ids}),
                          "OB": sum(c.startswith("outcome_study17a") for c in ids),
                          "SS": sum(c.startswith("outcome_study17b") for c in ids)} for g, ids in groups.items()}
# cross-tabs of the definitions (transparency)
res["crosstab_group_x_registered_stratum"] = {g: {s: sum(1 for c in groups[g] if table[c]["stratum"] == s) for s in ("S1", "S2", "S4")}
                                              for g in ("SEC-involved", "NON-SEC", "P-0", "CONFLICT", "RB-SEC-CONFLICT")}
res["crosstab_conflict_x_group"] = {g: {"conflict": sum(conflict(c) for c in groups[g]), "no_conflict": sum(not conflict(c) for c in groups[g])}
                                    for g in ("SEC-involved", "NON-SEC", "P-0")}
res["O1_set_of_rollback_only_cases_by_group"] = {g: sum(table[c]["O1"] == ["rollback"] for c in groups[g]) for g in groups}
res["measures"] = {g: {d: measures(d, ids) for d in DECIDERS if d in dec} for g, ids in groups.items()}
# descriptive paired differences with design-cluster intervals
pairs = [("AAF-14", "D-Sec-14"), ("AAF-15", "D-Sec-14"), ("Abl-noR1", "D-Sec-14"), ("AAF-14", "BlockAnyCVE"),
         ("AAF-15", "BlockAnyCVE"), ("AAF-14", "D-SRE-14"), ("AAF-15", "D-SRE-14"), ("AAF-14", "PL-B"), ("AAF-15", "AAF-14"),
         ("Abl-noR1", "AAF-14"), ("AAF-14", "Dominant"), ("AAF-15", "Dominant"), ("AAF-14", "WSM-bonus"), ("AAF-15", "WSM-bonus"),
         ("AAF-15", "B6-AD")]
res["paired_differences"] = {g: {f"{a}_minus_{b}": boot(a, b, groups[g]) for a, b in pairs}
                             for g in ("ALL_primary", "SEC-involved", "NON-SEC", "CONFLICT", "NO-CONFLICT", "RB-SEC-CONFLICT")}
# security-only policy: where it succeeds and fails
ds = {}
for g in ("SEC-involved", "NON-SEC", "P-0", "CONFLICT", "RB-SEC-CONFLICT"):
    rows = defaultdict(int)
    for c in groups[g]:
        a, s14, s15 = (A.STATE_OF.get(dec[x][c]) for x in ("D-Sec-14", "AAF-14", "AAF-15"))
        ok = lambda st: st in table[c]["O1"]
        rows[f"DSec {'ok' if ok(a) else 'wrong'} / AAF14 {'ok' if ok(s14) else 'wrong'}"] += 1
        rows[f"DSec {'ok' if ok(a) else 'wrong'} / AAF15 {'ok' if ok(s15) else 'wrong'}"] += 1
        if not ok(a):
            rows[f"DSec wrong: chose {a}; O1={'/'.join(table[c]['O1'])}"] += 1
    ds[g] = dict(sorted(rows.items()))
res["security_only_success_failure"] = ds
# mix sensitivity (re-weighting of observed per-group accuracies)
acc = {d: {g: (res["measures"][g][d]["O1"] / res["measures"][g][d]["n"]) if res["measures"][g][d]["n"] else None
           for g in ("SEC-involved", "NON-SEC", "P-0")} for d in DECIDERS if d in dec}
obs = {g: len(groups[g]) / len(primary) for g in ("SEC-involved", "NON-SEC", "P-0")}
mix = {"observed_shares": {g: round(v, 3) for g, v in obs.items()}, "equal_SEC_NONSEC": {}, "sweep_SEC_share": {}, "crossovers": {}}
for d, a in acc.items():
    mix["equal_SEC_NONSEC"][d] = round(0.5 * a["SEC-involved"] + 0.5 * a["NON-SEC"], 3)
    mix["sweep_SEC_share"][d] = {f"{s}%": round((s / 100) * a["SEC-involved"] + (1 - s / 100) * a["NON-SEC"], 3) for s in range(0, 101, 10)}
for x, y in [("AAF-14", "D-Sec-14"), ("AAF-15", "D-Sec-14"), ("Abl-noR1", "D-Sec-14"), ("AAF-14", "BlockAnyCVE"), ("AAF-15", "BlockAnyCVE")]:
    ax, ay = acc[x], acc[y]
    dS, dN = ax["SEC-involved"] - ay["SEC-involved"], ax["NON-SEC"] - ay["NON-SEC"]
    s = None if dS == dN else dN / (dN - dS)  # share where s*dS + (1-s)*dN = 0
    mix["crossovers"][f"{x}_vs_{y}"] = {"diff_SEC": round(dS, 3), "diff_NONSEC": round(dN, 3),
                                        "SEC_share_where_equal": None if s is None or not 0 <= s <= 1 else round(s, 3),
                                        "observed_SEC_share": round(obs["SEC-involved"] / (obs["SEC-involved"] + obs["NON-SEC"]), 3)}
loo = {}
for p in sorted({profile(c) for c in primary}):
    ids = [c for c in primary if profile(c) != p]
    loo[f"without_{p}"] = {d: round(measures(d, ids)["O1"] / len(ids), 3) for d in ("AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE", "PL-B", "D-SRE-14", "B6-AD")}
mix["leave_one_profile_out"] = loo
res["mix_sensitivity"] = mix
# per application for the key groups
res["per_application"] = {app: {g: {d: f"{measures(d, [c for c in groups[g] if c.startswith(app)])['O1']}/{sum(c.startswith(app) for c in groups[g])}"
                                    for d in ("AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE", "D-SRE-14", "PL-B", "B6-AD")}
                                for g in ("SEC-involved", "NON-SEC", "CONFLICT", "RB-SEC-CONFLICT")} for app in DIRS}
res["healthy_releases"] = {d: measures(d, healthy) for d in ("AAF-14", "AAF-15", "D-Sec-14", "BlockAnyCVE", "PL-B", "D-SRE-14")}
res["fault_all_incl_S1P"] = {g: {d: f"{measures(d, [c for c in fault_all if group(c) == g])['O1']}/{sum(group(c) == g for c in fault_all)}"
                                 for d in ("AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE")} for g in ("SEC-involved", "NON-SEC", "P-0")}
(Path(__file__).with_suffix(".json")).write_text(json.dumps(res, indent=1, default=str))
print("written", Path(__file__).with_suffix(".json"))
