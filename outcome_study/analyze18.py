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
from outcome_study.analyze17 import maj, outcome_table  # noqa: E402

OUT = ROOT / os.environ.get("S18_OUT", "outcome_study18")
SOURCES = os.environ.get("S18_SOURCES", "outcome_study17a outcome_study17b").split()
ARMS = ["NONE", "PLAY-G", "PLAY-S", "AGENT", "AGENT-GPT", "AAF", "ALL"]


def main() -> None:
    tables = {}
    for st in SOURCES:
        here = ROOT / st if not st.startswith("/") else Path(st)
        tables[st] = outcome_table(here, json.loads((here / "calibration" / "calibration.json").read_text()))
    variants = {v["id"]: v for v in json.loads((OUT / "variants.json").read_text())}
    rows = defaultdict(lambda: defaultdict(list))
    meta = defaultdict(list)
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
                rows[(r["arm"], rule)][r["id"]].append(r[rule])
            if r["arm"].startswith("AGENT"):
                meta[r["arm"]].append({"tools": len(r["tools"]), "tokens": r["usage"]["total_tokens"], "latency_ms": r["latency_ms"],
                                       "valid_steps": all(s["valid"] or s["tool"] is None for s in r["steps"])})
    act = {k: {i: maj(xs) for i, xs in d.items()} for k, d in rows.items()}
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
            ids = [i for i, v in variants.items() if t == "all" or v["type"] == t]
            res["rules"][rule][t] = {arm: (lambda c: {"n": len(c), "O1": sum(c), "ci": wilson(sum(c), len(c))})(
                [correct[(arm, rule)][i] for i in ids if i in correct.get((arm, rule), {})]) for arm in ARMS if (arm, rule) in correct}
    ids = sorted(variants)
    c = correct
    res["H18_1"] = dict(mcnemar(c.get(("AGENT", "v14"), {}), c.get(("PLAY-S", "v14"), {}),
                               [i for i in ids if i in c.get(("AGENT", "v14"), {}) and i in c.get(("PLAY-S", "v14"), {})]))
    sec = {}
    for b in ("PLAY-G", "NONE", "ALL", "AGENT-GPT"):
        common = [i for i in ids if i in c.get(("AGENT", "v14"), {}) and i in c.get((b, "v14"), {})]
        sec[b] = dict(mcnemar(c[("AGENT", "v14")], c[(b, "v14")], common), n=len(common)) if common else None
    res["H18_secondary_AGENT_vs"] = sec
    res["AAF_gate_fired"] = {t: f"{sum(gate.get(i, False) for i, v in variants.items() if v['type'] == t)}/{sum(1 for v in variants.values() if v['type'] == t)}" for t in types}
    res["agent_cost"] = {arm: {"runs": len(m), "mean_tools": round(sum(x["tools"] for x in m) / len(m), 2), "mean_tokens": round(sum(x["tokens"] for x in m) / len(m)),
                               "mean_latency_s": round(sum(x["latency_ms"] for x in m) / len(m) / 1000, 1),
                               "all_steps_valid": sum(x["valid_steps"] for x in m)} for arm, m in meta.items() if m}
    # flagged vs unflagged: Study 17 withheld variants (-W, flagged missing) vs Study 18 H variants (same case, unflagged)
    flag = {}
    for st in SOURCES:
        a17 = json.loads(((ROOT / st) if not st.startswith("/") else Path(st)).joinpath("analysis17.json").read_text()) if \
            ((ROOT / st) if not st.startswith("/") else Path(st)).joinpath("analysis17.json").exists() else None
        if a17:
            flag[st] = a17.get("withheld", {}).get("summary", {}).get("AAF-14")
    res["flagged_withheld_AAF14_study17"] = flag
    (OUT / "analysis18.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("n_variants", "H18_1", "AAF_gate_fired")}, default=str))
    print(json.dumps(res["rules"]["v14"], default=str)[:3000])


if __name__ == "__main__":
    main()
