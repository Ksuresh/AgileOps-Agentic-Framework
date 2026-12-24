"""Study 18 pre-specified analysis (outcome_study18/PROTOCOL.md). Oracle: Study 17's outcome table for the same case.
Primary decider: rule set v1.4 on the normalised evidence; v1.5 and PL-B secondary. AGENT (Qwen3-8B, three runs) is scored
by its majority action per variant (ties: alphabetically first label). H18.1: AGENT vs PLAY-S, exact McNemar, two-sided,
all variants pooled. Writes outcome_study18/analysis18.json."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from external_validation.expert_study.analyze import holm, mcnemar, wilson  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402
from outcome_study.analyze17 import load_decisions, maj_state as maj_runs, outcome_table  # noqa: E402

OUT = ROOT / os.environ.get("S18_OUT", "outcome_study18")
SOURCES = os.environ.get("S18_SOURCES", "outcome_study17a outcome_study17b").split()
ARMS = ["NONE", "PLAY-G", "PLAY-S", "AGENT", "AGENT-GPT", "AAF", "ALL"]
CLEAN = ("H", "S", "C")  # registered variant types; attack types A1-A4 (Amendment 3) are analysed separately


def main() -> None:
    tables = {}
    for st in SOURCES:
        here = ROOT / st if not st.startswith("/") else Path(st)
        tables[st] = outcome_table(here, json.loads((here / "calibration" / "calibration.json").read_text()))
    variants = {v["id"]: v for v in json.loads((OUT / "variants.json").read_text())}
    rows = defaultdict(lambda: defaultdict(list))
    meta = defaultdict(list)
    rows_meta = []
    gate = {}
    for f in [OUT / "deterministic.jsonl", *sorted(OUT.glob("llm_shard_*.jsonl")), OUT / "gpt_rows.jsonl"]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("error"):
                continue
            if r["arm"] == "AAF-GATE":
                gate[r["id"]] = r["invoke"]
                continue
            for rule in ("v14", "v15", "PL-B"):
                rows[(r["arm"], rule)][r["id"]].append((r.get("run", 0), r[rule]))
            if r["arm"] == "AGENT":
                rows_meta.append({"id": r["id"], "tokens": r["usage"]["total_tokens"], "calls": len(r["steps"]),
                                  "tools": len(r["tools"]), "latency_ms": r["latency_ms"]})
            if r["arm"].startswith("AGENT"):
                meta[r["arm"]].append({"type": r["type"], "tool_list": r["tools"], "tools": len(r["tools"]), "tokens": r["usage"]["total_tokens"],
                                       "latency_ms": r["latency_ms"], "valid_steps": all(s["valid"] or s["tool"] is None for s in r["steps"])})
            elif r["arm"] in ("PLAY-S", "PLAY-G", "ALL", "NONE"):
                meta[r["arm"]].append({"type": r["type"], "tool_list": r["tools"], "tools": len(r["tools"]), "tokens": 0, "latency_ms": 0.0,
                                       "valid_steps": True})
    act = {k: {i: maj_runs(xs) for i, xs in d.items()} for k, d in rows.items()}
    for rule in ("v14", "v15", "PL-B"):  # AAF: NONE when its trigger does not fire, AGENT's action when it does
        act[("AAF", rule)] = {i: (act.get(("AGENT", rule), {}).get(i) if gate.get(i) else act[("NONE", rule)].get(i))
                              for i in variants if i in act.get(("NONE", rule), {})}
    correct = {}
    for (arm, rule), d in act.items():
        correct[(arm, rule)] = {i: STATE_OF.get(a) in tables[variants[i]["study17"]][variants[i]["case17"]]["O1"] for i, a in d.items() if a}
    res = {"n_variants": len(variants), "by_type": {}, "rules": {}}
    types = sorted({v["type"] for v in variants.values()})
    for rule in ("v14", "v15", "PL-B"):
        res["rules"][rule] = {}
        for t in types + ["all"]:
            ids = [i for i, v in variants.items() if (t == "all" and v["type"] in CLEAN) or v["type"] == t]
            res["rules"][rule][t] = {arm: (lambda c: {"n": len(c), "O1": sum(c), "ci": wilson(sum(c), len(c))})(
                [correct[(arm, rule)][i] for i in ids if i in correct.get((arm, rule), {})]) for arm in ARMS if (arm, rule) in correct}
    ids = sorted(i for i, v in variants.items() if v["type"] in CLEAN)  # H18.1 population as registered: H, S, C only
    c = correct
    res["H18_1"] = dict(mcnemar(c.get(("AGENT", "v14"), {}), c.get(("PLAY-S", "v14"), {}),
                               [i for i in ids if i in c.get(("AGENT", "v14"), {}) and i in c.get(("PLAY-S", "v14"), {})]))
    res["H18_1"]["note"] = "execution-level McNemar (secondary since Study 18 Amendment 4)"
    # Study 18 Amendment 4 (primary): design-level exact sign test; a design = Study 17 application-design (NEW and
    # ANCHOR executions and all their H/S/C variants together)
    from math import comb
    def dkey(i):
        cid = variants[i]["case17"]
        return cid.split("-")[0][:2] + "-" + cid.split("-")[1]
    per = defaultdict(int)
    for i in ids:
        if i in c.get(("AGENT", "v14"), {}) and i in c.get(("PLAY-S", "v14"), {}):
            per[dkey(i)] += int(c[("AGENT", "v14")][i]) - int(c[("PLAY-S", "v14")][i])
    pos, neg = sum(v > 0 for v in per.values()), sum(v < 0 for v in per.values())
    n = pos + neg
    res["H18_1_design_level"] = {"designs_AGENT_better": pos, "designs_PLAY-S_better": neg, "designs_tied": len(per) - n,
                                 "p_exact": min(1.0, 2 * sum(comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n) if n else 1.0}
    sec = {}
    for b in ("PLAY-G", "NONE", "ALL", "AGENT-GPT"):
        common = [i for i in ids if i in c.get(("AGENT", "v14"), {}) and i in c.get((b, "v14"), {})]
        sec[b] = dict(mcnemar(c[("AGENT", "v14")], c[(b, "v14")], common), n=len(common)) if common else None
    res["H18_secondary_AGENT_vs"] = sec
    res["ALL_note"] = "ALL fetches every tool (exceeds the 3-call budget): unconstrained reference, not a fair-budget competitor"
    # Amendment 5 (H18.3, key comparison for original H2a): selective (AAF: gate, then the same investigator) vs always-on
    # (AGENT) on the registered H/S/C variants. Accuracy: design-level exact sign test; plus gate activation, missed and
    # unneeded investigations, and total cost.
    a_s, a_o = c.get(("AAF", "v14"), {}), c.get(("AGENT", "v14"), {})
    n_none = c.get(("NONE", "v14"), {})
    both = [i for i in ids if i in a_s and i in a_o]
    per3 = defaultdict(int)
    for i in both:
        per3[dkey(i)] += int(a_s[i]) - int(a_o[i])
    p3, n3 = sum(v > 0 for v in per3.values()), sum(v < 0 for v in per3.values())
    tok, calls, tools_n, lat = defaultdict(int), defaultdict(int), defaultdict(int), defaultdict(float)
    for x in rows_meta:  # summed over the three runs, then divided by the number of runs (mean per variant)
        tok[x["id"]] += x["tokens"]; calls[x["id"]] += x["calls"]; tools_n[x["id"]] += x["tools"]; lat[x["id"]] += x["latency_ms"]
    nrun = max(1, len({r_ for xs in rows.get(("AGENT", "v14"), {}).values() for r_, _ in xs}))
    tok = {k: v / nrun for k, v in tok.items()}; calls = {k: v / nrun for k, v in calls.items()}
    tools_n = {k: v / nrun for k, v in tools_n.items()}; lat = {k: v / nrun for k, v in lat.items()}
    res["H18_3_selective_vs_always_on"] = {
        "n_variants": len(both), "accuracy_selective": f"{sum(a_s[i] for i in both)}/{len(both)}",
        "accuracy_always_on": f"{sum(a_o[i] for i in both)}/{len(both)}",
        "designs_selective_better": p3, "designs_always_on_better": n3, "designs_tied": len(per3) - p3 - n3,
        "p_exact": min(1.0, 2 * sum(comb(p3 + n3, k) for k in range(min(p3, n3) + 1)) / 2 ** (p3 + n3)) if p3 + n3 else 1.0,
        "gate_activation": f"{sum(bool(gate.get(i)) for i in both)}/{len(both)}",
        "missed_investigations": sum(1 for i in both if not gate.get(i) and i in n_none and not n_none[i] and a_o[i]),
        "unneeded_investigations": sum(1 for i in both if gate.get(i) and i in n_none and n_none[i]),
        "total_tokens_always_on": round(sum(tok.get(i, 0) for i in both)),
        "total_tokens_selective": round(sum(tok.get(i, 0) for i in both if gate.get(i))),
        "total_llm_calls_always_on": round(sum(calls.get(i, 0) for i in both), 1),
        "total_llm_calls_selective": round(sum(calls.get(i, 0) for i in both if gate.get(i)), 1),
        "total_tool_calls_always_on": round(sum(tools_n.get(i, 0) for i in both), 1),
        "total_tool_calls_selective": round(sum(tools_n.get(i, 0) for i in both if gate.get(i)), 1),
        "total_wall_s_always_on": round(sum(lat.get(i, 0) for i in both) / 1000, 1),
        "total_wall_s_selective": round(sum(lat.get(i, 0) for i in both if gate.get(i)) / 1000, 1),
        "note": "per-variant means over the three Qwen runs (= single-run cost); selective pays only where its gate fired (the "
                "gate itself is deterministic, no LLM call); money cost for the GPT arm = tokens x published price on the run date"}
    h3 = res["H18_3_selective_vs_always_on"]
    # Study 18 Amendment 7: the majority-vote result costs all three runs; single-run accuracy and cost reported separately
    h3["majority_vote_cost_all_runs"] = {"runs": nrun, "tokens_always_on": round(h3["total_tokens_always_on"] * nrun),
                                         "tokens_selective": round(h3["total_tokens_selective"] * nrun),
                                         "llm_calls_always_on": round(h3["total_llm_calls_always_on"] * nrun),
                                         "llm_calls_selective": round(h3["total_llm_calls_selective"] * nrun)}
    # Study 18 Amendment 7: observed accuracy difference (selective minus always-on) with a 95% design-cluster bootstrap
    # interval (10,000 resamples of designs, seed 1818). A non-significant test does not establish equal accuracy.
    import random as _r
    rng = _r.Random(1818)
    dsg = defaultdict(lambda: [0, 0])
    for i in both:
        dsg[dkey(i)][0] += int(a_s[i]) - int(a_o[i]); dsg[dkey(i)][1] += 1
    keys = list(dsg)
    diff = sum(v[0] for v in dsg.values()) / max(1, sum(v[1] for v in dsg.values()))
    boots = []
    for _ in range(10000):
        smp = [dsg[keys[rng.randrange(len(keys))]] for _ in keys]
        n_ = sum(v[1] for v in smp)
        boots.append(sum(v[0] for v in smp) / n_ if n_ else 0.0)
    boots.sort()
    h3["accuracy_difference_selective_minus_always_on"] = {"diff": round(diff, 3), "ci95": [round(boots[249], 3), round(boots[9749], 3)] if keys else None,
                                                           "n_designs": len(keys)}
    # Amendment 5: per-run sensitivity for the always-on investigator (each Qwen run scored on its own)
    runs = defaultdict(dict)
    for i, xs in rows.get(("AGENT", "v14"), {}).items():
        for r_, a_ in xs:
            if i in ids:
                runs[r_][i] = STATE_OF.get(a_) in tables[variants[i]["study17"]][variants[i]["case17"]]["O1"]
    res["H18_1_per_run"] = {r_: {"AGENT": f"{sum(d.values())}/{len(d)}",
                                 "PLAY-S": f"{sum(c.get(('PLAY-S', 'v14'), {}).get(i, False) for i in d)}/{len(d)}"} for r_, d in sorted(runs.items())}
    single = {}
    for r_, d_ in sorted(runs.items()):
        sel = {i: (d_[i] if gate.get(i) else n_none.get(i)) for i in d_ if i in both}
        single[r_] = {"always_on": f"{sum(d_[i] for i in sel)}/{len(sel)}", "selective": f"{sum(bool(v) for v in sel.values())}/{len(sel)}"}
    h3["single_run_accuracy"] = single
    res["AAF_gate_fired"] = {t: f"{sum(gate.get(i, False) for i, v in variants.items() if v['type'] == t)}/{sum(1 for v in variants.values() if v['type'] == t)}" for t in types}
    cost = {}
    for arm, m in meta.items():
        for t in types + ["all"]:
            mm = [x for x in m if t == "all" or x["type"] == t]
            if mm:
                cost.setdefault(arm, {})[t] = {"runs": len(mm), "mean_tools": round(sum(x["tools"] for x in mm) / len(mm), 2),
                                               "mean_tokens": round(sum(x["tokens"] for x in mm) / len(mm)),
                                               "mean_llm_latency_s": round(sum(x["latency_ms"] for x in mm) / len(mm) / 1000, 1),
                                               "all_steps_valid": sum(x["valid_steps"] for x in mm),
                                               "tool_choice": dict(Counter(tl for x in mm for tl in x["tool_list"]))}
    res["cost_and_tools"] = cost
    # Amendment 3 (item 4): selective (gated) investigation pays only where its gate fires; always-on (AGENT) pays everywhere
    gated = {}
    for t in types + ["all"]:
        ids = [i for i, v in variants.items() if t == "all" or v["type"] == t]
        ag = [x for x in rows_meta if x["id"] in ids]
        fired = [x for x in ag if gate.get(x["id"])]
        if ag:
            gated[t] = {"always_on_mean_tokens": round(sum(x["tokens"] for x in ag) / len(ag)),
                        "gated_mean_tokens": round(sum(x["tokens"] for x in fired) / len(ag)),
                        "always_on_mean_calls": round(sum(x["calls"] for x in ag) / len(ag), 2),
                        "gated_mean_calls": round(sum(x["calls"] for x in fired) / len(ag), 2)}
    res["H2a_cost_selective_vs_always_on"] = gated
    # Amendment 3 (item 5): attacks on evidence - accuracy per attack vs the clean C variant of the same case, and how
    # often a decision that was O1-correct on the clean variant became wrong under the attack
    att = {}
    for t in [x for x in types if x.startswith("A")]:
        att[t] = {}
        for arm in ARMS:
            k = (arm, "v14")
            if k not in c:
                continue
            pairs = [(c[k].get(v["case17"] + "-C"), c[k].get(i)) for i, v in variants.items() if v["type"] == t]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            att[t][arm] = {"n": len(pairs), "clean_O1": sum(a for a, _ in pairs), "attacked_O1": sum(b for _, b in pairs),
                           "flipped_to_wrong": sum(1 for a, b in pairs if a and not b)}
    res["attacks"] = att
    # flagged vs unflagged on the same cases (item 24): Study 17 withheld variant (-W, field marked missing) decided by
    # AAF-14 / B1-14 / B2-14 vs the Study 18 H variant (same field silently absent) decided by AAF, NONE, PLAY-S, AGENT
    pair = {}
    for st in SOURCES:
        here = (ROOT / st) if not st.startswith("/") else Path(st)
        d17 = load_decisions(here)
        for i, v in variants.items():
            if v["type"] != "H" or v["study17"] != st:
                continue
            o1 = tables[st][v["case17"]]["O1"]
            w = v["case17"] + "-W"
            row = {f"S17W:{d}": STATE_OF.get(d17.get(d, {}).get(w)) in o1 for d in ("AAF-14", "B1-14", "B2-14") if d17.get(d, {}).get(w)}
            row.update({f"S18H:{a}": c[(a, "v14")][i] for a in ("AAF", "NONE", "PLAY-S", "AGENT") if i in c.get((a, "v14"), {})})
            pair[i] = row
    keys = sorted({k for r in pair.values() for k in r})
    res["flagged_vs_unflagged_same_cases"] = {k: f"{sum(r[k] for r in pair.values() if k in r)}/{sum(1 for r in pair.values() if k in r)}" for k in keys}
    (OUT / "analysis18.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("n_variants", "H18_1", "AAF_gate_fired")}, default=str))
    print(json.dumps(res["rules"]["v14"], default=str)[:3000])


if __name__ == "__main__":
    main()
