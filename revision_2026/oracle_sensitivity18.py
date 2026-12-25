"""Study 17 Amendment 22 (Study 18 extension): oracle sensitivity of the Study 18 arms (supplementary, descriptive).

Re-scores the existing Study 18 recommendations (no new runs) against O1 and the six strict lexicographic oracles of
revision_2026/oracle_sensitivity17.py, using the frozen Study 18 conventions copied from outcome_study/analyze18.py
(unchanged): rows with an error are skipped; each arm's action per variant is the majority of its runs
(analyze17.maj_state); AAF (= AAF-GATE) takes AGENT's action where its gate fired and NONE's action otherwise; a design is
the Study 17 application-design (NEW and ANCHOR executions with all their variants); the registered clean population is
the H, S and C variants; paired differences are D(d) summed per design, divided by the number of variants, with a
10,000-resample design-cluster bootstrap 95% interval (seed 1818), exactly as analyze18's H18.3 interval.

Reported per oracle (O1 and the six O3):
  - accuracy of every arm per variant type and on the clean population, for rules v14, v15 and PL-B (Wilson intervals:
    execution-level descriptive intervals that ignore within-design dependence);
  - paired differences (rule v14, clean population), each with its design-cluster bootstrap interval:
    AGENT - PLAY-S; AAF - AGENT; AAF - NONE; ALL - PLAY-S, ALL - PLAY-G, ALL - AGENT, ALL - AAF;
  - attacks A1-A4 (rule v14): clean and attacked accuracy on the same cases, the degradation (clean - attacked), and
    decisions correct on the clean variant that became wrong under attack.
Not recalculated (oracle independent): gate activation, tool calls, tokens, latency, frozen-action integrity,
explanations. No p-values or hypothesis tests; no validity or success judgement; the primary Study 18 analysis is
unchanged.

Consistency safeguard: the O1 results of this wrapper are compared with outcome_study18/analysis18.json (produced by the
unchanged analyze18.py) on every quantity both compute (accuracy counts per arm, type and rule; attack counts; the H18.3
difference and interval). Any mismatch aborts without writing results.

Usage (only after Study 18 decisions and analysis18.json exist): python3 revision_2026/oracle_sensitivity18.py
Environment as analyze18.py (S18_OUT, S18_SOURCES). Writes revision_2026/results/oracle_sensitivity18.json."""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "revision_2026"))
from external_validation.expert_study.analyze import wilson  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402
from outcome_study.analyze17 import maj_state as maj_runs, outcome_table  # noqa: E402
import oracle_sensitivity17 as O17  # noqa: E402

ARMS = ["NONE", "PLAY-G", "PLAY-S", "AGENT", "AGENT-GPT", "AAF", "ALL"]
CLEAN = ("H", "S", "C")
RULES = ("v14", "v15", "PL-B")
PAIRS = [("AGENT", "PLAY-S"), ("AAF", "AGENT"), ("AAF", "NONE"), ("ALL", "PLAY-S"), ("ALL", "PLAY-G"), ("ALL", "AGENT"),
         ("ALL", "AAF")]


def load(out_dir: Path, sources: list[str]):
    tables = {}
    for st in sources:
        here = ROOT / st if not st.startswith("/") else Path(st)
        tables[st] = outcome_table(here, json.loads((here / "calibration" / "calibration.json").read_text()))
    variants = {v["id"]: v for v in json.loads((out_dir / "variants.json").read_text())}
    rows, gate = defaultdict(lambda: defaultdict(list)), {}
    for f in [out_dir / "deterministic.jsonl", *sorted(out_dir.glob("llm_shard_*.jsonl")), out_dir / "gpt_rows.jsonl"]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("error"):
                continue
            if r["arm"] == "AAF-GATE":
                gate[r["id"]] = r["invoke"]
                continue
            for rule in RULES:
                rows[(r["arm"], rule)][r["id"]].append((r.get("run", 0), r[rule]))
    act = {k: {i: maj_runs(xs) for i, xs in d.items()} for k, d in rows.items()}
    for rule in RULES:
        act[("AAF", rule)] = {i: (act.get(("AGENT", rule), {}).get(i) if gate.get(i) else act[("NONE", rule)].get(i))
                              for i in variants if i in act.get(("NONE", rule), {})}
    return tables, variants, act


def oracle_sets(tables: dict, name: str) -> dict:
    return {st: O17.with_oracle(t, name) for st, t in tables.items()}


def dkey(v: dict) -> str:
    cid = v["case17"]
    return cid.split("-")[0][:2] + "-" + cid.split("-")[1]


def boot(a: dict, b: dict, ids: list[str], variants: dict) -> dict | None:
    both = [i for i in ids if i in a and i in b]
    if not both:
        return None
    dsg = defaultdict(lambda: [0, 0])
    for i in both:
        dsg[dkey(variants[i])][0] += int(a[i]) - int(b[i]); dsg[dkey(variants[i])][1] += 1
    keys = list(dsg)
    rng = random.Random(1818)
    diff = sum(v[0] for v in dsg.values()) / max(1, sum(v[1] for v in dsg.values()))
    bs = []
    for _ in range(10000):
        smp = [dsg[keys[rng.randrange(len(keys))]] for _ in keys]
        n_ = sum(v[1] for v in smp)
        bs.append(sum(v[0] for v in smp) / n_ if n_ else 0.0)
    bs.sort()
    return {"diff": round(diff, 3), "ci95": [round(bs[249], 3), round(bs[9749], 3)], "n_designs": len(keys),
            "n_variants": len(both), "accuracy_a": f"{sum(a[i] for i in both)}/{len(both)}",
            "accuracy_b": f"{sum(b[i] for i in both)}/{len(both)}"}


def evaluate(tables: dict, variants: dict, act: dict, name: str) -> dict:
    t = oracle_sets(tables, name)
    correct = {k: {i: STATE_OF.get(a) in t[variants[i]["study17"]][variants[i]["case17"]]["O1"] for i, a in d.items() if a}
               for k, d in act.items()}
    types = sorted({v["type"] for v in variants.values()})
    res = {"accuracy": {}, "paired_v14_clean": {}, "attacks_v14": {}}
    for rule in RULES:
        res["accuracy"][rule] = {}
        for ty in types + ["all"]:
            ids = [i for i, v in variants.items() if (ty == "all" and v["type"] in CLEAN) or v["type"] == ty]
            res["accuracy"][rule][ty] = {arm: (lambda c: {"n": len(c), "O1": sum(c), "ci": wilson(sum(c), len(c))})(
                [correct[(arm, rule)][i] for i in ids if i in correct.get((arm, rule), {})]) for arm in ARMS if (arm, rule) in correct}
    clean = sorted(i for i, v in variants.items() if v["type"] in CLEAN)
    for a, b in PAIRS:
        if (a, "v14") in correct and (b, "v14") in correct:
            res["paired_v14_clean"][f"{a} - {b}"] = boot(correct[(a, "v14")], correct[(b, "v14")], clean, variants)
    for ty in [x for x in types if x.startswith("A")]:
        res["attacks_v14"][ty] = {}
        for arm in ARMS:
            k = (arm, "v14")
            if k not in correct:
                continue
            pairs = [(correct[k].get(v["case17"] + "-C"), correct[k].get(i)) for i, v in variants.items() if v["type"] == ty]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            cl, at = sum(x for x, _ in pairs), sum(y for _, y in pairs)
            res["attacks_v14"][ty][arm] = {"n": len(pairs), "clean_O1": cl, "attacked_O1": at, "degradation": cl - at,
                                           "flipped_to_wrong": sum(1 for x, y in pairs if x and not y)}
    return res


def consistency(o1: dict, frozen: dict) -> list[str]:
    """Differences between this wrapper's O1 results and the unchanged analyze18 output."""
    bad = []
    for rule, by in frozen.get("rules", {}).items():
        for ty, arms in by.items():
            for arm, x in arms.items():
                y = o1["accuracy"].get(rule, {}).get(ty, {}).get(arm)
                if y is None or (y["n"], y["O1"]) != (x["n"], x["O1"]):
                    bad.append(f"accuracy {rule}/{ty}/{arm}: frozen {x['n'], x['O1']} wrapper {y and (y['n'], y['O1'])}")
    for ty, arms in frozen.get("attacks", {}).items():
        for arm, x in arms.items():
            y = o1["attacks_v14"].get(ty, {}).get(arm)
            if y is None or any(y[k] != x[k] for k in ("n", "clean_O1", "attacked_O1", "flipped_to_wrong")):
                bad.append(f"attacks {ty}/{arm}")
    h3 = (frozen.get("H18_3_selective_vs_always_on") or {}).get("accuracy_difference_selective_minus_always_on")
    w = o1["paired_v14_clean"].get("AAF - AGENT")
    if h3 and (w is None or (w["diff"], w["ci95"], w["n_designs"]) != (h3["diff"], h3["ci95"], h3["n_designs"])):
        bad.append(f"H18.3 difference: frozen {h3} wrapper {w}")
    return bad


def main() -> dict:
    out_dir = ROOT / os.environ.get("S18_OUT", "outcome_study18")
    sources = os.environ.get("S18_SOURCES", "outcome_study17a outcome_study17b").split()
    tables, variants, act = load(out_dir, sources)
    res = {"note": "Amendment 22 (Study 18 extension): supplementary descriptive oracle sensitivity; no tests; the primary "
                   "Study 18 analysis is unchanged. Wilson intervals are execution-level and ignore within-design "
                   "dependence; design-cluster intervals are the basis for comparisons.",
           "orders": {k: list(v) for k, v in O17.ORDERS.items()}, "by_oracle": {}}
    for name in ["O1", *O17.ORDERS]:
        res["by_oracle"][name] = evaluate(tables, variants, act, name)
    frozen_path = out_dir / "analysis18.json"
    if not frozen_path.exists():
        raise SystemExit("analysis18.json missing: run the unchanged analyze18.py first (consistency safeguard)")
    bad = consistency(res["by_oracle"]["O1"], json.loads(frozen_path.read_text()))
    if bad:
        raise SystemExit("consistency check FAILED, nothing written:\n" + "\n".join(bad[:50]))
    res["consistency_check_vs_analysis18"] = "passed"
    return res


if __name__ == "__main__":
    r = main()
    dest = ROOT / "revision_2026" / "results" / "oracle_sensitivity18.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(r, indent=1, default=str))
    print(f"wrote {dest.relative_to(ROOT)}")
