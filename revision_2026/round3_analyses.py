"""Post hoc analyses requested in the third-round IEEE Access review (Reviewer 2 and 3), computed from committed
artifacts only (no new model calls, no new measurements). Every analysis here was specified AFTER the confirmatory
outcomes were known and is reported as post hoc.

A. Simple evidence-based priority list (PL): reads only decider inputs (telemetry evidence), never the injected labels.
   PL:   recent release and (reliability material or restarts >= 3)   -> rollback
         else critical CVE or policy violation                          -> patch
         else reliability material                                       -> mitigate
         else cost material                                              -> scale
         else                                                            -> none
   PL-B: as PL, but rollback only when the release made reliability worse than the pre-release baseline (the v1.4 R1
         test); this is the closest short list to the frozen rules.
B. Shallow decision trees (depth 2-4) fitted ONLY on the development Studies 9, 12 and 13 (full-evidence fault cases;
   label = O2-preferred action), evaluated on the 104 confirmatory fault cases.
C. Results excluding the three cases with the storefront measurement fault (QP-R02, QP-R04, QP-X02): 101 cases.
D. Action-label sensitivity: "Block release and fix pipeline" rescored as patch (instead of rollback).
E. Withheld evidence: pre-specified Qwen3-8B investigator vs fetch rule and rules-only (paired exact McNemar).
F. Investigator agreement (Qwen3-8B vs GPT-5.6 Luna) on the withheld variants.
G. Low-risk releases with the pre-release baseline withheld: how often v1.4 would roll back a healthy release.
H. Practitioner-label comparison (Supplement S.5) restated from committed results.
Output: revision_2026/round3_analyses.json
"""
from __future__ import annotations

import copy
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from external_validation.expert_study.analyze import mcnemar  # noqa: E402
from outcome_study import confirmatory_stats as CS  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402

MEAS_FAULT = {("outcome_study14", "QP-R02"), ("outcome_study14", "QP-R04"), ("outcome_study14", "QP-X02")}


def _n(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def features(ev: dict) -> dict:
    d, s, f, c = ev.get("deploy") or {}, ev.get("sre") or {}, ev.get("finops") or {}, ev.get("sec") or {}
    p95, p0 = _n(s.get("p95_latency_ms")), _n(s.get("p95_pre_release_ms"))
    err, e0 = _n(s.get("error_rate_pct")), _n(s.get("error_rate_pre_release_pct"))
    sat, av = _n(s.get("saturation_pct")), _n(s.get("availability_pct"))
    restarts = _n(d.get("restart_loops")) or 0.0
    rel = bool((p95 is not None and p95 >= 450) or (err is not None and err >= 8) or (sat is not None and sat >= 85)
               or (av is not None and av < 99.0))
    regress = bool((p95 is not None and p0 is not None and p95 >= 450 and p95 >= 2 * p0)
                   or (err is not None and e0 is not None and err >= 8 and err >= e0 + 5))
    cost = bool((_n(f.get("cost_spike_pct")) or 0) >= 8 or (_n(f.get("cpu_request_increase_pct")) or 0) >= 11)
    sec = bool((_n(c.get("critical_cves")) or 0) > 0 or c.get("policy_violation"))
    return {"recent_release": bool(d.get("recent_release")), "restarts3": restarts >= 3, "rel": rel, "regress": regress,
            "sec": sec, "cost": cost, "noncrit": (_n(c.get("noncritical_cves")) or 0) > 0}


def pl(fx: dict, baseline: bool) -> str:
    if fx["recent_release"] and (fx["restarts3"] or (fx["regress"] if baseline else fx["rel"])):
        return "rollback"
    if fx["sec"]:
        return "patch"
    if fx["rel"]:
        return "mitigate"
    if fx["cost"]:
        return "scale"
    return "none"


FEATS = ["recent_release", "restarts3", "rel", "regress", "sec", "cost", "noncrit"]


def dev_training():
    """All full-evidence cases (fault and non-fault) of the development Studies 9, 12, 13. Label: the first listed
    O2-best action (alphabetical when several tie). Note: no development case has a pre-release baseline, so the
    'regress' feature is 0 throughout and the trees cannot learn the release-regression test."""
    from outcome_study.analyze_gpt import load
    X, y = [], []
    for st in ("outcome_study", "outcome_study12", "outcome_study13"):
        vpath = ROOT / st / "decisions" / "variants.json"
        if not vpath.exists():
            continue
        variants = {v["id"]: v for v in json.loads(vpath.read_text())}
        table = load(st)[1]
        for cid, t in table.items():
            v = variants.get(cid)
            if v is None or cid.endswith("-W"):  # all full-evidence development cases (ids use a different scheme)
                continue
            fx = features(v["evidence"])
            X.append([int(fx[k]) for k in FEATS])
            y.append(t["O2"][0])
    return X, y


def main() -> None:
    data = CS.gather()
    full = [r for r in data.values() if not r["case"].endswith("-W") and r["group"] in CS.FAULT]
    low = [r for r in data.values() if not r["case"].endswith("-W") and r["group"] == "L"]
    wh = [r for r in data.values() if r["case"].endswith("-W")]
    out = {"note": "post hoc; specified after the confirmatory outcomes were known", "n_fault_cases": len(full)}

    # A. priority lists
    for name, base in (("PL", False), ("PL-B", True)):
        for r in full:
            fx = features(CS.VARIANTS[r["study"]][r["case"]]["evidence"])
            a = pl(fx, base)
            r["correct"][name] = a in r["O1"]
            r["correct_O2"][name] = a in r["O2"]
            r["action"][name] = a
    rules = lambda r: STATE_OF.get(r["action"].get("AAF"))
    out["A_priority_list"] = {
        n: {"O1": f"{sum(r['correct'][n] for r in full)}/{len(full)}", "O2": f"{sum(r['correct_O2'][n] for r in full)}/{len(full)}",
            "same_action_as_AAF": f"{sum(r['action'][n] == rules(r) for r in full)}/{len(full)}",
            "AAF_vs_O1": CS.compare(full, "AAF", [n], adjust=False)[n],
            "AAF_vs_O2": CS.compare([{"correct": r["correct_O2"]} for r in full], "AAF", [n], adjust=False)[n],
            "disagreements_with_AAF": sorted(f"{r['study'][-2:]}:{r['case']} PL={r['action'][n]} AAF={rules(r)} O1={r['O1']} O2={r['O2']}"
                                             for r in full if r["action"][n] != rules(r))}
        for n in ("PL", "PL-B")}

    # B. decision trees fitted on development studies only
    from sklearn.tree import DecisionTreeClassifier, export_text
    X, y = dev_training()
    out["B_tree"] = {"n_train": len(X), "train_label_counts": dict(Counter(y)),
                     "regress_feature_nonzero_in_training": sum(x[FEATS.index("regress")] for x in X)}
    for depth in (2, 3, 4):
        clf = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
        name = f"Tree-d{depth}"
        for r in full:
            fx = features(CS.VARIANTS[r["study"]][r["case"]]["evidence"])
            a = clf.predict([[int(fx[k]) for k in FEATS]])[0]
            r["correct"][name] = a in r["O1"]; r["correct_O2"][name] = a in r["O2"]; r["action"][name] = a
        out["B_tree"][name] = {"O1": f"{sum(r['correct'][name] for r in full)}/{len(full)}",
                               "O2": f"{sum(r['correct_O2'][name] for r in full)}/{len(full)}",
                               "AAF_vs_O1": CS.compare(full, "AAF", [name], adjust=False)[name],
                               "rules": export_text(clf, feature_names=FEATS)}

    # C. 101 cases (measurement-fault cases excluded)
    keep = [r for r in full if (r["study"], r["case"]) not in MEAS_FAULT]
    who = ["AAF", "AAF-14-GPT", "B1-14", "B5", "B6", "B5-GPT", "B6-GPT", "B6-14", "B6-14E", "B6-14-GPT", "B6-14E-GPT",
           "AlwaysRollback", "Dominant", "PL", "PL-B", "S:D-Sec", "S:L-Sec"]
    out["C_101_cases"] = {"n": len(keep), "O1": {d: f"{sum(r['correct'][d] for r in keep if d in r['correct'])}/{sum(1 for r in keep if d in r['correct'])}" for d in who},
                          "O2": {d: f"{sum(r['correct_O2'][d] for r in keep if d in r['correct_O2'])}/{sum(1 for r in keep if d in r['correct_O2'])}" for d in who},
                          "excluded": sorted(f"{s[-2:]}:{c}" for s, c in MEAS_FAULT),
                          "excluded_O1_sets": {f"{r['study'][-2:]}:{r['case']}": r["O1"] for r in full if (r["study"], r["case"]) in MEAS_FAULT}}

    # D. Block scored as patch
    alt = dict(STATE_OF); alt["Block release and fix pipeline"] = "patch"
    sens = {}
    for d in ("B5", "B6", "B5-GPT", "B6-GPT", "B6-14", "B6-14E", "B6-14-GPT", "B6-14E-GPT", "AAF"):
        rows = [r for r in full if r["action"].get(d)]
        act = Counter(r["action"][d] for r in rows)
        sens[d] = {"n": len(rows), "chose_block": act.get("Block release and fix pipeline", 0), "chose_escalate": act.get("Escalate for evidence/human review", 0),
                   "O1_as_scored": sum(r["correct"][d] for r in rows), "O2_as_scored": sum(r["correct_O2"][d] for r in rows),
                   "O1_block_as_patch": sum(alt.get(r["action"][d]) in r["O1"] for r in rows),
                   "O2_block_as_patch": sum(alt.get(r["action"][d]) in r["O2"] for r in rows),
                   "escalate_wrong_O1": sum(1 for r in rows if r["action"][d] == "Escalate for evidence/human review" and not r["correct"][d])}
    out["D_block_as_patch"] = sens

    # E. withheld evidence, pre-specified investigator (Qwen3-8B = "AAF") and GPT investigator
    W = [r for r in wh if all(k in r["correct"] for k in ("AAF", "B1-14", "B2-14"))]
    WG = [r for r in wh if all(k in r["correct"] for k in ("AAF-14-GPT", "B1-14", "B2-14"))]
    out["E_withheld"] = {"n_qwen": len(W), "n_gpt": len(WG),
                         "O1_qwen": {d: f"{sum(r['correct'][d] for r in W)}/{len(W)}" for d in ("AAF", "B1-14", "B2-14")},
                         "O1_gpt": {d: f"{sum(r['correct'][d] for r in WG)}/{len(WG)}" for d in ("AAF-14-GPT", "B1-14", "B2-14")},
                         "qwen_vs": CS.compare(W, "AAF", ["B1-14", "B2-14"], adjust=False),
                         "gpt_vs": CS.compare(WG, "AAF-14-GPT", ["B1-14", "B2-14"], adjust=False),
                         "b2_14_post_hoc_cases": sum(1 for r in wh if r.get("b2_14_post_hoc"))}
    # E2. same comparisons on the pre-specified variants only (Studies 15-16; B2-14 post hoc for Study 14)
    Wp = [r for r in W if not r.get("b2_14_post_hoc")]
    WGp = [r for r in WG if not r.get("b2_14_post_hoc")]
    out["E2_withheld_prespecified_only"] = {
        "n": len(Wp), "O1_qwen": {d: f"{sum(r['correct'][d] for r in Wp)}/{len(Wp)}" for d in ("AAF", "B1-14", "B2-14")},
        "O1_gpt": f"{sum(r['correct']['AAF-14-GPT'] for r in WGp)}/{len(WGp)}",
        "qwen_vs": CS.compare(Wp, "AAF", ["B1-14", "B2-14"], adjust=False),
        "gpt_vs": CS.compare(WGp, "AAF-14-GPT", ["B1-14", "B2-14"], adjust=False)}

    # F. investigator agreement on withheld variants (actions)
    dec_actions = {}
    for st in CS.STUDIES:
        A, table, dec, ok, maj, usage = CS.load(st)
        for vid in CS.VARIANTS[st]:
            if vid.endswith("-W") and dec["AAF-14"].get(vid) and dec["AAF-14-GPT"].get(vid):
                dec_actions[(st, vid)] = (maj(dec["AAF-14"][vid]), maj(dec["AAF-14-GPT"][vid]))
    out["F_investigator_agreement_withheld"] = {"n": len(dec_actions), "same_action": sum(a == b for a, b in dec_actions.values()),
                                                "differ": sorted(f"{k[0][-2:]}:{k[1]} qwen={a} gpt={b}" for k, (a, b) in dec_actions.items() if a != b)}

    # G. low-risk releases with pre-release baseline withheld (v1.4 falls back to v12 R1)
    from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14
    g = []
    for r in low:
        ev = copy.deepcopy(CS.VARIANTS[r["study"]][r["case"]]["evidence"])
        if not (ev.get("deploy") or {}).get("recent_release"):
            continue
        a_with = STATE_OF.get(V14(copy.deepcopy(ev))["selected_action"])
        sre = ev.get("sre") or {}
        for k in ("p95_pre_release_ms", "error_rate_pre_release_pct"):
            sre.pop(k, None)
            (sre.get("_evidence") or {}).pop(k, None)
        res = V14(ev)
        a_without = STATE_OF.get(res["selected_action"])
        g.append({"case": f"{r['study'][-2:]}:{r['case']}", "with_baseline": a_with, "without_baseline": a_without,
                  "O1": r["O1"], "O2": r["O2"], "p95_ms": round(_n((CS.VARIANTS[r['study']][r['case']]['evidence'].get('sre') or {}).get('p95_latency_ms')) or 0)})
    out["G_low_risk_no_baseline"] = {"n_low_risk_recent_release": len(g),
                                     "rollback_with_baseline": sum(x["with_baseline"] == "rollback" for x in g),
                                     "rollback_without_baseline": sum(x["without_baseline"] == "rollback" for x in g),
                                     "O1_correct_without_baseline": sum(x["without_baseline"] in x["O1"] for x in g),
                                     "cases": g}
    # I. LLM cost of investigation on withheld vs full evidence (GPT-5.6 Luna runs; the fetch rule makes no LLM call)
    cost = {}
    for st in CS.STUDIES:
        A, table, dec, ok, maj, usage = CS.load(st)
        ids = list(CS.VARIANTS[st])
        for who, u in usage.items():
            if len(u["calls"]) != len(ids):
                continue
            for cid, c, t in zip(ids, u["calls"], u["tokens"]):
                k = f"{who}|{'withheld' if cid.endswith('-W') else 'full'}"
                a = cost.setdefault(k, {"cases": 0, "calls": 0, "tokens": 0, "invoked": 0})
                a["cases"] += 1; a["calls"] += c; a["tokens"] += t; a["invoked"] += int(c > 0)
    for a in cost.values():
        a["calls_per_case"] = round(a["calls"] / a["cases"], 2)
    out["I_llm_cost"] = {"note": "fetch rule (B2-14) and rules only (B1-14) make no LLM call", **cost}
    # I2. pre-specified Qwen3-8B investigator (AAF-14), per run, from the raw decision shards
    q = {}
    for st in CS.STUDIES:
        for f in sorted((ROOT / st / "decisions").glob("llm_shard_*.jsonl")):
            for line in f.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("decider") != "AAF-14":
                    continue
                a = q.setdefault("withheld" if rec["case"].endswith("-W") else "full", {"runs": 0, "calls": 0, "tokens": 0, "invoked": 0, "latency_s": 0.0})
                a["runs"] += 1; a["calls"] += rec.get("n_calls") or 0
                a["tokens"] += (rec.get("usage") or {}).get("total_tokens") or 0
                a["invoked"] += int(bool(rec.get("agentic_invoked"))); a["latency_s"] += (rec.get("latency_ms") or 0) / 1000
    for a in q.values():
        a["calls_per_run"] = round(a["calls"] / a["runs"], 2); a["tokens_per_run"] = round(a["tokens"] / a["runs"])
        a["latency_s_per_run"] = round(a["latency_s"] / a["runs"], 1); a["latency_s"] = round(a["latency_s"])
    out["I2_qwen_investigator_cost"] = q
    # J. AAF on the low-risk releases (O1)
    out["J_low_risk_AAF"] = {"n": len(low), "O1_correct": sum(r["correct"]["AAF"] for r in low),
                             "misses": [f"{r['study'][-2:]}:{r['case']} AAF={r['action']['AAF']} O1={r['O1']}" for r in low if not r["correct"]["AAF"]]}

    (ROOT / "revision_2026" / "round3_analyses.json").write_text(json.dumps(out, indent=1, default=str))
    short = {k: v for k, v in out.items() if k not in ("G_low_risk_no_baseline",)}
    print(json.dumps(short, indent=1, default=str)[:12000])
    print("G:", {k: v for k, v in out["G_low_risk_no_baseline"].items() if k != "cases"})


if __name__ == "__main__":
    main()
