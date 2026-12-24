"""Study 17 pre-specified analysis (outcome_study17a/PROTOCOL.md). Pools Study 17a (Online Boutique) and 17b (Sock Shop).

Oracle: as Studies 9-16 (O1 fewest violations; O2 then feature kept, then lower footprint), outcomes averaged over the two
measurement replicates, with each service's own reliability threshold from calibration (2 x median healthy p95 on its
path; errors > 1%), security = critical CVEs above the stable image or an exposed secret, cost = footprint > 300m (three
times the normalised healthy footprint). Escalation is scored as no immediate change and also reported separately.
Fault cases (by design, as Studies 15-16 groups R, P, S, K, D, X): the measured (resolved) current release carries perf,
crash, vuln or secret, or the service runs 5 replicas (the cost condition; footprint 500m against 300m). LLM arms with three runs are
scored by their majority scored action (Amendment 1, item 11): the state (rollback, patch, mitigate, scale, none) chosen by
most completed runs; if no state has a majority, the state of the lowest-numbered completed run. Sensitivity: the
Studies 9-16 rule (majority label, ties alphabetical) and errors scored as escalation. Strata are recomputed from the
measured (resolved) composition with grid17.stratum (item 5); design strata are also reported.
Writes <dir>/analysis17.json for each application and outcome_study17a/analysis17_pooled.json."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from external_validation.expert_study.analyze import holm, mcnemar, wilson  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402
from outcome_study.grid17 import stratum as grid_stratum, s1p  # noqa: E402
import random  # noqa: E402

DIRS = [d for d in sys.argv[1:]] or ["outcome_study17a", "outcome_study17b"]
FAULT_MODS = {"perf", "crash", "vuln", "secret"}
ESC = "Escalate for evidence/human review"
EXPERTS = ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14"]
FIXED = ["AlwaysRollback", "Dominant", "BlockAnyCVE"]
LLM = ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD", "B5-AD", "B6-AD"]
INDUSTRY = ["Canary", "SecGate", "Pipeline"]  # Amendment 2: H17.7 family
LODO = ["LODO-DevOps", "LODO-SRE", "LODO-FinOps", "LODO-Sec"]  # Amendment 3: H17.8 family (leave one domain out)
ABLATION = ["Abl-base", "Abl-noR1", "Abl-noR2"]
SUPP_WSM = ["WSM", "WSM-bonus"]  # Amendment 15: supplementary family (Holm over 2), outside the original families
ALL = (["AAF-14", "AAF-15", "B1-14", "B1-15", "B2-14", "B2-15", "B3-14", "PL-B", "PL"] + LLM + ["B5-ADR", "B5-ADR-GPT"] + EXPERTS + FIXED
       + INDUSTRY + ABLATION + LODO + ["AlwaysNone"] + SUPP_WSM)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def outcome_table(here: Path, cal: dict) -> dict:
    reps = defaultdict(list)
    for p in sorted((here / "measurements").glob("rep*/*.json")):
        d = json.loads(p.read_text())
        reps[d["case"]["id"]].append(d)
    table = {}
    for cid, ds in reps.items():
        svc = ds[0]["case"]["service"]
        p95_max = cal["p95_threshold_ms"][svc]
        acts = {}
        for a in ("none", "rollback", "patch", "mitigate", "scale"):
            ms = [d["outcomes"][a] for d in ds]
            p95 = mean([m["http"]["latency_p95_ms"] for m in ms])
            err = mean([m["http"]["error_rate_pct"] for m in ms])
            sec = any(m["critical_cves_new"] > 0 or m["secret_in_config"] for m in ms)
            foot = mean([m["footprint_cpu_m"] for m in ms])
            v = {"reliability": bool(p95 is None or p95 > p95_max or err > 1.0), "security": sec, "cost": foot > 300.0}
            acts[a] = {"violations": v, "n_violations": sum(v.values()), "delivered": all(m["feature_delivered"] for m in ms),
                       "footprint": foot, "p95": p95, "err": err}
        best = min(x["n_violations"] for x in acts.values())
        o1 = sorted(a for a, x in acts.items() if x["n_violations"] == best)
        key = lambda a: (not acts[a]["delivered"], acts[a]["footprint"])
        o2 = sorted(a for a in o1 if key(a) == min(key(b) for b in o1))
        per_rep_o1 = []
        for d in ds:
            nv = {a: (lambda m: (m["http"]["latency_p95_ms"] is None or m["http"]["latency_p95_ms"] > p95_max or m["http"]["error_rate_pct"] > 1.0)
                      + (m["critical_cves_new"] > 0 or m["secret_in_config"]) + (m["footprint_cpu_m"] > 300.0))(d["outcomes"][a]) for a in acts}
            per_rep_o1.append(sorted(a for a in nv if nv[a] == min(nv.values())))
        case = ds[0]["case"]
        # infrastructure failures (Amendment 2): a state whose release should start but did not roll out or never served
        crash_states = ({"none", "patch", "mitigate", "scale"} if "crash" in case["current"] else set()) | \
                       ({"rollback"} if "crash" in case["previous"] else set())
        infra = []
        for rep, d in enumerate(ds, 1):
            for a, m in [("snapshot", d["snapshot"])] + list(d["outcomes"].items()):
                state = "none" if a == "snapshot" else a
                if state in crash_states:
                    continue
                w = m.get("warmup") or {}
                if m.get("rollout_ok") is False or (w and w.get("ready") is False):
                    infra.append(f"rep{rep}:{a}")
        gs = grid_stratum(case)
        measured_stratum = "S1P" if case.get("stratum") == "S1P" and s1p(case) else gs.split("_")[0]
        added = set(case["current"]) - set(case["previous"])
        table[cid] = {"actions": acts, "O1": o1, "O2": o2, "n_reps": len(ds), "min_violations": best, "sample": case.get("sample"),
                      "adds": "crash" if "crash" in added else ("perf" if "perf" in added else None),
                      "substituted": bool(case.get("vuln_fallback") or case.get("lowrisk_fallback")),
                      "intended": {"previous": case.get("design_previous", case["previous"]), "current": case.get("design_current", case["current"])},
                      "fault": bool(FAULT_MODS & set(case["current"])) or int(case["replicas"]) >= 5,
                      "stratum": measured_stratum, "design_stratum": case.get("stratum"), "service": svc,
                      "design": cid.split("-")[0][:2] + "-" + cid.split("-")[1], "none_has_violation": acts["none"]["n_violations"] > 0,
                      "infra_failures": infra,
                      "discriminating": len(o1) < 5, "reps_agree_O1": len(per_rep_o1) == 2 and per_rep_o1[0] == per_rep_o1[1]}
    return table


def maj(xs):
    """Studies 9-16 rule (sensitivity): majority label, ties alphabetically first."""
    c = Counter(x for x in xs if x)
    if not c:
        return None
    top = c.most_common()
    return sorted(a for a, n in top if n == top[0][1])[0]


def maj_state(runs):
    """Primary rule: majority scored state over completed runs [(run, label)]; no majority -> lowest-numbered run's."""
    runs = sorted((r, a) for r, a in runs if a)
    if not runs:
        return None
    c = Counter(STATE_OF.get(a) for _, a in runs)
    top = c.most_common()
    if len(top) == 1 or top[0][1] > top[1][1]:
        state = top[0][0]
        return next(a for _, a in runs if STATE_OF.get(a) == state)
    return runs[0][1]


def load_decisions(here: Path, rule: str = "primary") -> dict:
    dec = defaultdict(lambda: defaultdict(list))
    ddir = here / "decisions"
    for f in [ddir / "deterministic.jsonl", *sorted(ddir.glob("llm_shard_*.jsonl")), ddir / "gpt_rows.jsonl", ddir / "b3_derived.jsonl"]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error") is None and r.get("action"):
                dec[r["decider"]][r["case"]].append((r.get("run", 0), r["action"]))
            elif rule == "errors_as_escalation" and r.get("decider"):
                dec[r["decider"]][r["case"]].append((r.get("run", 0), ESC))
    if rule == "studies_9_16":
        return {d: {c: maj([a for _, a in xs]) for c, xs in cs.items()} for d, cs in dec.items()}
    return {d: {c: maj_state(xs) for c, xs in cs.items()} for d, cs in dec.items()}


def single_runs(here: Path, table: dict, prefix: str = "") -> dict:
    """Amendment 8: for every multi-run (LLM) decider, each run scored on its own on the primary fault set (original
    strata, no S1P): O1 accuracy per run and the mean, beside the majority-vote result. Practical single-run comparison."""
    raw = defaultdict(lambda: defaultdict(dict))
    ddir = here / "decisions"
    for f in [*sorted(ddir.glob("llm_shard_*.jsonl")), ddir / "gpt_rows.jsonl", ddir / "b3_derived.jsonl"]:
        if f.exists():
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("error") is None and r.get("action"):
                        raw[r["decider"]][r.get("run", 0)][prefix + r["case"]] = r["action"]
    prim = {c for c, t in table.items() if t["fault"] and t["design_stratum"] != "S1P"}
    out = {}
    for d, runs in raw.items():
        per = {}
        for run, acts in sorted(runs.items()):
            ids = [c for c in acts if c in prim]
            per[run] = round(sum(STATE_OF.get(acts[c]) in table[c]["O1"] for c in ids) / len(ids), 3) if ids else None
        vals = [v for v in per.values() if v is not None]
        out[d] = {"runs": len(runs), "O1_per_run": per, "O1_mean_single_run": round(sum(vals) / len(vals), 3) if vals else None}
    return out


def derive_b3(here: Path) -> None:
    """Amendment 3 (item 4): B3-14, always-on investigation with the rules deciding. For every completed B5-AD run (agents
    always invoked, Qwen3-8B), the v1.4 rules decide on the evidence merged with every tool result the agents retrieved
    (as B3 in Studies 2-4). No extra model calls. Written to decisions/b3_derived.jsonl."""
    import copy
    from agentic_experiments.agentic_runtime import merge_tool_result
    from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14
    ddir = here / "decisions"
    vp = ddir / "variants.json"
    if not vp.exists():
        return
    variants = {v["id"]: v for v in json.loads(vp.read_text())}
    out = []
    for f in sorted(ddir.glob("llm_shard_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("decider") != "B5-AD" or r.get("error") is not None or r["case"] not in variants:
                continue
            v = variants[r["case"]]
            ev = copy.deepcopy(v["evidence"])
            for t in r.get("tool_events") or []:
                if t.get("tool") == v.get("expected_tool") and isinstance(t.get("result"), dict):
                    ev = merge_tool_result(ev, t["result"])
            out.append({"decider": "B3-14", "case": r["case"], "variant": r["variant"], "run": r["run"],
                        "action": V14(ev)["selected_action"], "error": None})
    (ddir / "b3_derived.jsonl").write_text("\n".join(json.dumps(x) for x in out))


def llm_cost(here: Path) -> dict:
    out = defaultdict(lambda: {"rows": 0, "tokens": 0, "calls": 0})
    ddir = here / "decisions"
    for f in [*sorted(ddir.glob("llm_shard_*.jsonl")), ddir / "gpt_rows.jsonl"]:
        if f.exists():
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r.get("error") is None:
                    o = out[r["decider"]]
                    o["rows"] += 1
                    o["tokens"] += (r.get("usage") or {}).get("total_tokens", 0)
                    o["calls"] += len(r.get("call_audit") or [])
    return dict(out)


def score(dec: dict, table: dict, ids: list[str], suffix: str = "") -> dict:
    """Per decider: O1 and O2 correctness per case id (variant id = case id + suffix)."""
    out = {}
    for d, acts in dec.items():
        o1, o2, esc = {}, {}, 0
        for c in ids:
            a = acts.get(c + suffix)
            if a is None:
                continue
            st = STATE_OF.get(a)
            o1[c], o2[c] = st in table[c]["O1"], st in table[c]["O2"]
            esc += a == ESC
        out[d] = {"O1": o1, "O2": o2, "escalations": esc}
    return out


def compare(sc: dict, a: str, others: list[str], ids: list[str], adjust: bool = True) -> dict:
    """Exact McNemar; Holm over the full pre-specified family (a missing decider counts as p = 1; item 10)."""
    res = {}
    for b in others:
        if a not in sc or b not in sc:
            res[b] = {"missing": True, "p_exact": 1.0, "n": 0}
            continue
        common = [i for i in ids if i in sc[a]["O1"] and i in sc[b]["O1"]]
        res[b] = dict(mcnemar(sc[a]["O1"], sc[b]["O1"], common), n=len(common))
    if adjust and res:
        for b, p in zip(res, holm([r["p_exact"] for r in res.values()])):
            res[b]["p_holm"] = p
    return res


def compare_designs(sc: dict, a: str, others: list[str], ids: list[str], design: dict, adjust: bool = True) -> dict:
    """Amendment 4 (primary, cluster-aware): the unit is the sampled application-design (its NEW and ANCHOR executions
    together). Per design, d = (executions a got O1-correct) - (executions b got O1-correct); exact two-sided sign test on
    designs with d != 0; Holm over the full family (missing decider -> p = 1)."""
    from math import comb
    res = {}
    for b in others:
        if a not in sc or b not in sc:
            res[b] = {"missing": True, "p_exact": 1.0, "n_designs": 0}
            continue
        per = defaultdict(int)
        seen = set()
        for i in ids:
            if i in sc[a]["O1"] and i in sc[b]["O1"]:
                per[design[i]] += int(sc[a]["O1"][i]) - int(sc[b]["O1"][i])
                seen.add(design[i])
        pos, neg = sum(1 for v in per.values() if v > 0), sum(1 for v in per.values() if v < 0)
        n = pos + neg
        p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(pos, neg) + 1)) / 2 ** n) if n else 1.0
        res[b] = {"designs_a_better": pos, "designs_b_better": neg, "designs_tied": len(seen) - n, "n_designs": len(seen), "p_exact": p}
    if adjust and res:
        for b, p in zip(res, holm([r["p_exact"] for r in res.values()])):
            res[b]["p_holm"] = p
    return res


def design_bootstrap(sc: dict, a: str, b: str, ids: list[str], design: dict, B: int = 10000) -> dict | None:
    """Sensitivity (item 9): cluster bootstrap over designs (NEW and ANCHOR copies of a design resampled together) of the
    difference in O1 accuracy a - b; seed 1717."""
    if a not in sc or b not in sc:
        return None
    ids = [i for i in ids if i in sc[a]["O1"] and i in sc[b]["O1"]]
    by = defaultdict(list)
    for i in ids:
        by[design[i]].append(sc[a]["O1"][i] - sc[b]["O1"][i])
    keys = sorted(by)
    if not keys:
        return None
    rng = random.Random(1717)
    est = sum(sum(v) for v in by.values()) / len(ids)
    boots = []
    for _ in range(B):
        pick = [by[keys[rng.randrange(len(keys))]] for _ in keys]
        n = sum(len(p) for p in pick)
        boots.append(sum(sum(p) for p in pick) / n)
    boots.sort()
    return {"diff": round(est, 3), "ci95": [round(boots[int(0.025 * B)], 3), round(boots[int(0.975 * B) - 1], 3)], "n_designs": len(keys)}


def summary(sc: dict, ids: list[str]) -> dict:
    out = {}
    for d in ALL:
        if d not in sc:
            continue
        got = [i for i in ids if i in sc[d]["O1"]]
        k1, k2 = sum(sc[d]["O1"][i] for i in got), sum(sc[d]["O2"][i] for i in got)
        out[d] = {"n": len(got), "O1": k1, "O1_ci": wilson(k1, len(got)), "O2": k2, "O2_ci": wilson(k2, len(got))}
    return out


def analyse(table: dict, dec: dict) -> dict:
    # Amendment 4: primary analysis set = fault cases of the original sample (design strata S1, S2, S4; 37 designs, 74
    # executions); the supplementary S1P sample is reported separately and in an all-cases secondary aggregate.
    fault_all = sorted(c for c, t in table.items() if t["fault"])
    fault = [c for c in fault_all if table[c]["design_stratum"] != "S1P"]
    s1p = [c for c in fault_all if table[c]["design_stratum"] == "S1P"]
    design = {c: table[c]["design"] for c in table}
    disc = [c for c in fault if table[c]["discriminating"]]
    sc = score(dec, table, sorted(table))
    res = {"n_cases": len(table), "n_fault": len(fault), "n_fault_designs": len({design[c] for c in fault}),
           "n_fault_all_incl_S1P": len(fault_all), "n_discriminating_fault": len(disc),
           "replicate_O1_agreement": f"{sum(t['reps_agree_O1'] for t in table.values())}/{len(table)}",
           # Amendment 13: agreement per service, so a narrow-margin service (Sock Shop catalogue) is visible on its own
           "replicate_O1_agreement_by_service": {sv: f"{sum(t['reps_agree_O1'] for t in table.values() if t['service'] == sv)}/"
                                                     f"{sum(1 for t in table.values() if t['service'] == sv)}"
                                                 for sv in sorted({t["service"] for t in table.values()})},
           "fault_cases": summary(sc, fault), "discriminating": summary(sc, disc)}
    # H17.1 priority list vs AAF v1.4
    same = [c for c in fault if dec.get("PL-B", {}).get(c) and STATE_OF.get(dec["PL-B"][c]) == STATE_OF.get(dec.get("AAF-14", {}).get(c))]
    res["H17_1"] = {"same_action": f"{len(same)}/{len(fault)}", "mcnemar": compare(sc, "AAF-14", ["PL-B"], fault, adjust=False)}
    # primary (Amendment 4): design-level sign tests; execution-level McNemar kept as secondary
    res["primary_design_level"] = {"H17_1": compare_designs(sc, "AAF-14", ["PL-B"], fault, design, adjust=False),
                                   "H17_2": compare_designs(sc, "AAF-14", EXPERTS + FIXED, fault, design),
                                   "H17_3": compare_designs(sc, "AAF-14", LLM, fault, design),
                                   "H17_6": compare_designs(sc, "AAF-15", ["AAF-14"], fault, design, adjust=False),
                                   "H17_7": compare_designs(sc, "AAF-14", INDUSTRY, fault, design),
                                   "H17_8": compare_designs(sc, "AAF-14", LODO, fault, design)}
    res["S1P_supplementary"] = {"summary": summary(sc, s1p),
                                "AAF-15_vs_AAF-14": compare_designs(sc, "AAF-15", ["AAF-14"], s1p, design, adjust=False),
                                "B1-15_vs_B1-14": compare_designs(sc, "B1-15", ["B1-14"], s1p, design, adjust=False)}
    res["all_cases_incl_S1P"] = summary(sc, fault_all)
    # Amendment 5: first draw vs enlargement draw (same strata, different seed), descriptive
    ext = {c for c in table if table[c].get("sample") == "A5"}
    res["by_draw"] = {"first_draw": summary(sc, [c for c in fault if c not in ext]), "enlargement_A5": summary(sc, [c for c in fault if c in ext])}
    subst = [c for c in fault if table[c].get("substituted")]  # Amendment 4: intended vs realised compositions
    res["substitution"] = {"n_substituted_fault": len(subst), "cases": subst,
                           "H17_2_without": compare_designs(sc, "AAF-14", EXPERTS + FIXED, [c for c in fault if c not in subst], design),
                           "H17_3_without": compare_designs(sc, "AAF-14", LLM, [c for c in fault if c not in subst], design)}
    c1 = {}  # Amendment 4: where v1.5 chose mitigate and v1.4 rollback, the measured consequences of both actions
    for c in fault_all:
        a15, a14 = STATE_OF.get(dec.get("B1-15", {}).get(c)), STATE_OF.get(dec.get("B1-14", {}).get(c))
        if a15 == "mitigate" and a14 == "rollback":
            acts = table[c]["actions"]
            c1[c] = {"O1": table[c]["O1"], "mitigate_violations": acts["mitigate"]["violations"],
                     "rollback_violations": acts["rollback"]["violations"], "stratum": table[c]["stratum"]}
    res["C1_measured"] = c1
    s1c = [c for c in fault_all if table[c]["stratum"] in ("S1", "S1P") and table[c]["adds"] == "crash"]
    s1q = [c for c in fault_all if table[c]["stratum"] in ("S1", "S1P") and table[c]["adds"] == "perf"]
    res["S1_by_added_fault"] = {"crash (C1 does not apply)": summary(sc, s1c), "perf": summary(sc, s1q)}
    res["H17_2"] = compare(sc, "AAF-14", EXPERTS + FIXED, fault)
    res["H17_3"] = compare(sc, "AAF-14", LLM, fault)
    res["H17_7_industry"] = compare(sc, "AAF-14", INDUSTRY, fault)
    res["H17_8_leave_one_domain_out"] = compare(sc, "AAF-14", LODO, fault)
    res["reasoning_control"] = {"B5-ADR_vs_B5-AD": compare(sc, "B5-ADR", ["B5-AD"], fault, adjust=False),
                                "B5-ADR-GPT_vs_B5-AD-GPT": compare(sc, "B5-ADR-GPT", ["B5-AD-GPT"], fault, adjust=False),
                                "AAF-14_vs": compare(sc, "AAF-14", ["B5-ADR", "B5-ADR-GPT"], fault, adjust=False)}
    res["ablation"] = compare(sc, "AAF-14", ABLATION + ["B1-14"], fault, adjust=False)
    # Amendment 15: supplementary weighted-sum comparison (original families and Holm corrections unchanged)
    wsm = {"design_level_holm2": compare_designs(sc, "AAF-14", SUPP_WSM, fault, design),
           "execution_level": compare(sc, "AAF-14", SUPP_WSM, fault),
           "effect_AAF14_minus": {b: design_bootstrap(sc, "AAF-14", b, fault, design) for b in SUPP_WSM if b in sc},
           "summary": summary(sc, fault),
           "ladder_O1": {d: (f"{sum(sc[d]['O1'][c] for c in fault if c in sc[d]['O1'])}/{sum(1 for c in fault if c in sc[d]['O1'])}" if d in sc else None)
                         for d in ["WSM", "WSM-bonus", "Abl-base", "B1-14", "AAF-14"]}}
    for b in SUPP_WSM:
        if b in dec and "AAF-14" in dec:
            same = [c for c in fault if STATE_OF.get(dec[b].get(c)) == STATE_OF.get(dec["AAF-14"].get(c))]
            wsm[f"action_agreement_{b}"] = f"{len(same)}/{len(fault)}"
            wsm[f"disagreements_{b}"] = {c: {"AAF-14": dec["AAF-14"].get(c), b: dec[b].get(c), "O1": table[c]["O1"],
                                              "stratum": table[c]["stratum"]} for c in fault if c not in same}
    # Amendment 16: layer-by-layer descriptive differences (no tests; outside the S17-WSM family). The step WSM-bonus ->
    # Abl-base adds the interaction policy AND the materiality gate's escalate branch; cases where that branch applied
    # (Abl-base chose Escalate) are counted so the two can be separated.
    ladder = [("WSM", "WSM-bonus"), ("WSM-bonus", "Abl-base"), ("Abl-base", "B1-14"), ("B1-14", "AAF-14"), ("PL-B", "AAF-14")]
    wsm["ladder_steps_descriptive"] = {f"{hi}_minus_{lo}": design_bootstrap(sc, hi, lo, fault, design)
                                       for lo, hi in ladder if lo in sc and hi in sc}
    wsm["abl_base_escalations_gate"] = {"fault_cases": [c for c in fault if dec.get("Abl-base", {}).get(c) == ESC],
                                        "note": "where these occur, WSM-bonus vs Abl-base differs by the escalate branch as well as the interaction policy"}
    res["supplementary_WSM"] = wsm
    # error directions (Amendment 2): wrong decisions by the action chosen; missed rollbacks (rollback the only O1 action)
    err = {}
    for d in ALL:
        if d not in sc:
            continue
        wrong = Counter(STATE_OF.get(dec[d].get(c)) for c in fault if c in sc[d]["O1"] and not sc[d]["O1"][c])
        missed_rb = sum(1 for c in fault if table[c]["O1"] == ["rollback"] and c in sc[d]["O1"] and not sc[d]["O1"][c])
        err[d] = {"wrong_by_chosen_action": dict(wrong), "missed_rollbacks": missed_rb,
                  "unnecessary_rollbacks": wrong.get("rollback", 0)}
    res["error_directions"] = err
    infra_cases = [c for c in table if table[c]["infra_failures"]]
    res["infrastructure_failures"] = {"cases": len(infra_cases), "detail": {c: table[c]["infra_failures"] for c in infra_cases}}
    clean = [c for c in fault if c not in infra_cases]
    res["sensitivity_excluding_infra_failures"] = {"n": len(clean), "summary": summary(sc, clean),
                                                   "H17_2": compare(sc, "AAF-14", EXPERTS + FIXED, clean)}
    design = {c: table[c]["design"] for c in table}
    # Amendment 6: effect size (accuracy difference, AAF minus comparator) with design-cluster bootstrap CI for every
    # comparison in every registered family
    res["design_bootstrap_AAF14_minus"] = {b: design_bootstrap(sc, "AAF-14", b, fault, design)
                                           for b in EXPERTS + FIXED + LLM + INDUSTRY + LODO + ABLATION + ["PL-B", "AAF-15", "B1-14"]}
    res["key_comparisons"] = {"note": "Amendment 6: the comparisons that answer the thesis; all other families are supporting",
                              "H17_2_single_domain": res["primary_design_level"]["H17_2"],
                              "H17_3_agentic_only": res["primary_design_level"]["H17_3"]}
    # grid-weighted accuracy (item 9): each sampled design weighted by its stratum's grid size / designs sampled from it
    # Amendment 8: inverse-inclusion-probability weights by SAMPLING stratum. S4 was sampled as two strata: with a fault
    # modifier (192 grid designs) and without one (48; half of them are over-provisioned, i.e. cost faults). A design's
    # weight = grid size of its sampling stratum / designs of that stratum in the primary set, per application (each
    # application sampled independently from the same grid); the pooled value is the mean of the two applications'
    # estimates. S1P (drawn separately) is outside the primary set and its effect on S1 inclusion probabilities is ignored.
    GRID = {"S1": 96, "S2": 96, "S4_fault": 192, "S4_nofault": 48}
    def samp_stratum(c):
        s = table[c]["design_stratum"]
        if s != "S4":
            return s
        return "S4_fault" if FAULT_MODS & set(table[c]["intended"]["current"]) else "S4_nofault"
    def app_of(c):
        return c.split(":")[-1][:2]
    def weighted(d):
        est = []
        for app in sorted({app_of(c) for c in fault}):
            ids_app = [c for c in fault if app_of(c) == app]
            n_des = defaultdict(set)
            for c in ids_app:
                n_des[samp_stratum(c)].add(table[c]["design"])
            num = den = 0.0
            for c in ids_app:
                if c in sc.get(d, {}).get("O1", {}):
                    w = GRID[samp_stratum(c)] / len(n_des[samp_stratum(c)])
                    num += w * sc[d]["O1"][c]; den += w
            if den:
                est.append(num / den)
        return round(sum(est) / len(est), 3) if est else None
    res["grid_weighted_O1_fault"] = {d: weighted(d) for d in ALL if d in sc}
    res["fault_cases_where_none_violates"] = f"{sum(table[c]['none_has_violation'] for c in fault)}/{len(fault)}"
    res["cases_with_2_replicates"] = f"{sum(t['n_reps'] == 2 for t in table.values())}/{len(table)}"
    strata = defaultdict(list)
    for c in fault:
        strata[table[c]["stratum"]].append(c)
    res["H17_4_per_stratum"] = {s: summary(sc, ids) for s, ids in sorted(strata.items())}
    res["H17_6"] = {"all_fault": compare(sc, "AAF-15", ["AAF-14"], fault, adjust=False),
                    "rules_alone": compare(sc, "B1-15", ["B1-14"], fault, adjust=False),
                    "S1_S2": compare(sc, "AAF-15", ["AAF-14"], strata.get("S1", []) + strata.get("S2", []), adjust=False)}
    # H17.5 (Amendment 1, item 6) no-baseline variants: rollbacks where rollback is not O1-correct, by stratum; rollbacks of
    # healthy releases; O1 on all cases; full-evidence vs no-baseline O1 (McNemar)
    nb = score(dec, table, sorted(table), "-NB")
    h175 = {}
    for d in ("B1-14", "B1-15", "PL-B", "PL"):
        if d not in nb:
            continue
        wrong_rb = defaultdict(int)
        for c in table:
            a = dec[d].get(c + "-NB")
            if a and STATE_OF.get(a) == "rollback" and "rollback" not in table[c]["O1"]:
                wrong_rb[table[c]["stratum"] if table[c]["fault"] else "healthy"] += 1
        both = [c for c in nb[d]["O1"] if c in sc[d]["O1"]]
        h175[d] = {"wrong_rollbacks_by_stratum": dict(wrong_rb), "O1_all_nobaseline": f"{sum(nb[d]['O1'].values())}/{len(nb[d]['O1'])}",
                   "full_vs_nobaseline": mcnemar(sc[d]["O1"], nb[d]["O1"], both)}
    res["H17_5"] = h175
    # Withheld evidence (Studies 9-16 design)
    wh = score(dec, table, sorted(table), "-W")
    # H2a (Amendment 3): selective (AAF-14) vs always-on investigation (B3-14) vs rules alone, on withheld variants
    wids = sorted(set().union(*[set(v["O1"]) for v in wh.values()])) if wh else []
    res["withheld"] = {"summary": summary(wh, wids),
                       "AAF-14_vs": compare(wh, "AAF-14", ["B1-14", "B2-14", "B3-14"], wids, adjust=False),
                       "AAF-15_vs": compare(wh, "AAF-15", ["B1-15", "B2-15"], wids, adjust=False)}
    res["escalations_fault_full"] = {d: sc[d]["escalations"] for d in ALL if d in sc}
    res["O1_excluding_escalations"] = {d: f"{sum(v for c, v in sc[d]['O1'].items() if c in fault and dec[d].get(c) != ESC)}/"
                                          f"{sum(1 for c in sc[d]['O1'] if c in fault and dec[d].get(c) != ESC)}" for d in ALL if d in sc}
    res["per_case"] = {c: {"O1": table[c]["O1"], "O2": table[c]["O2"], "stratum": table[c]["stratum"], "service": table[c]["service"],
                           "fault": table[c]["fault"], **{d: dec.get(d, {}).get(c) for d in ALL}} for c in sorted(table)}
    return res


def main() -> None:
    tables, decs = {}, {}
    for d in DIRS:
        here = ROOT / d if not d.startswith("/") else Path(d)
        cal = json.loads((here / "calibration" / "calibration.json").read_text())
        derive_b3(here)
        tables[d], decs[d] = outcome_table(here, cal), load_decisions(here)
        res = analyse(tables[d], decs[d])
        res["llm_cost"] = llm_cost(here)  # totals over ALL runs: the cost of the majority-vote result (Amendment 8)
        for name, cst in res["llm_cost"].items():
            n_runs = max(1, len({r for r in single_runs(here, tables[d]).get(name, {}).get("O1_per_run", {})}))
            cst["runs"] = n_runs
            cst["tokens_per_single_run"] = round(cst["tokens"] / n_runs)
            cst["calls_per_single_run"] = round(cst["calls"] / n_runs)
        res["single_run_performance"] = single_runs(here, tables[d])
        (here / "analysis17.json").write_text(json.dumps(res, indent=1, default=str))
        print(d, json.dumps({k: res[k] for k in ("n_cases", "n_fault", "n_discriminating_fault", "H17_1")}, default=str))
    pooled_t = {f"{d}:{c}": t for d in DIRS for c, t in tables[d].items()}
    pooled_d = defaultdict(dict)
    for d in DIRS:
        for name, acts in decs[d].items():
            for c, a in acts.items():
                pooled_d[name][f"{d}:{c}"] = a
    res = analyse(pooled_t, pooled_d)
    for rule in ("studies_9_16", "errors_as_escalation"):  # sensitivity of the majority rule (item 11)
        alt = defaultdict(dict)
        for d in DIRS:
            here = ROOT / d if not d.startswith("/") else Path(d)
            for name, acts in load_decisions(here, rule).items():
                for c, a in acts.items():
                    alt[name][f"{d}:{c}"] = a
        r2 = analyse(pooled_t, alt)
        res[f"sensitivity_{rule}"] = {k: r2[k] for k in ("fault_cases", "H17_2", "H17_3", "H17_6")}
    out = (ROOT / DIRS[0]) if not DIRS[0].startswith("/") else Path(DIRS[0])
    (out / "analysis17_pooled.json").write_text(json.dumps(res, indent=1, default=str))
    print("pooled", json.dumps({k: res[k] for k in ("n_cases", "n_fault", "H17_1", "H17_2", "H17_3")}, default=str)[:3000])


if __name__ == "__main__":
    main()
