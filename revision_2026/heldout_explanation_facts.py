"""Held-out test of the frozen fact-based explanation evaluator (Amendment 18).

Run ONCE, after the evaluator was frozen (commit 2eed568, sha256 26ef7535...).
Results are reported as they come out; the evaluator is not changed afterwards.

Held-out material (never used while building or tuning the evaluator):
  external_validation/explanations/results/20261021T125701Z
  96 records disjoint from the tuning set (fresh_20261021T132929Z), 768 real LLM answers
  (gpt-5.6-luna, Oct 2026) with different prompts and wording.

Errors are injected with the ORIGINAL Oct 2026 perturb() function of
external_validation/explanations/run_explanations.py (imported, not rewritten), which was
written to test the LLM judge, not this evaluator. It is applied to every 'why' answer
(not a sample of 30), seed 20261022 as in the original.

Detection rules, fixed before the run:
  number   : caught      = numeric_wrong rises vs the unperturbed answer
             unverifiable = not caught, but numeric_unparsed rises (the evaluator says it cannot check it)
             applicable   = the changed number is one the unperturbed answer had verified as correct
  invented : caught      = unsupported reasons or numeric_wrong rise
             unverifiable = not caught, but numeric_unparsed rises
  action   : caught      = contradictory_action becomes true
Unperturbed answers: flag rates are reported (numeric_wrong>0, contradictory_action), not called
false positives, because the LLM answers may genuinely be wrong.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_validation" / "explanations"))

from revision_2026.explanation_facts import evaluate  # noqa: E402
import run_explanations as rx  # noqa: E402

HELD = ROOT / "external_validation/explanations/results/20261021T125701Z"


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def rate(k, n):
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "wilson95": wilson(k, n)}


def main():
    recs = {r["record_id"]: r for r in json.loads((HELD / "records.json").read_text())}
    answers = [json.loads(l) for l in (HELD / "answers.jsonl").open() if l.strip()]
    answers = [a for a in answers if a.get("answer")]
    base = {}
    for a in answers:
        base[(a["record_id"], a["kind"])] = evaluate(a["answer"], recs[a["record_id"]])

    # unperturbed flag rates and coverage
    by_kind = {}
    for k in sorted({a["kind"] for a in answers}):
        ev = [base[(a["record_id"], a["kind"])] for a in answers if a["kind"] == k]
        n = len(ev)
        by_kind[k] = {
            "answers": n,
            "numeric_wrong_flag": rate(sum(e["numeric_wrong"] > 0 for e in ev), n),
            "contradictory_action_flag": rate(sum(bool(e["contradictory_action"]) for e in ev), n),
            "numbers_checked": sum(e["numeric_correct"] + e["numeric_wrong"] for e in ev),
            "numbers_unparsed": sum(e["numeric_unparsed"] for e in ev),
            "numbers_relational": sum(e.get("numeric_relational", 0) for e in ev),
            "extraction_coverage_mean": round(sum(e["extraction_coverage"] for e in ev) / n, 3) if n else None,
        }

    rng = random.Random(rx.SEED)
    whys = [a for a in answers if a["kind"] == "why"]
    rng.shuffle(whys)
    res = {k: Counter() for k in ("number", "invented", "action")}
    examples = {k: [] for k in res}
    for kind in ("number", "invented", "action"):
        for a in whys:
            rec = recs[a["record_id"]]
            p = rx.perturb(a["answer"], rec, kind, rng)
            if p is None:
                res[kind]["not_perturbable"] += 1
                continue
            b, e = base[(a["record_id"], "why")], evaluate(p, rec)
            res[kind]["n"] += 1
            if kind == "number":
                caught = e["numeric_wrong"] > b["numeric_wrong"]
                unver = not caught and e["numeric_unparsed"] > b["numeric_unparsed"]
                applicable = b["numeric_correct"] > e["numeric_correct"] or caught
                res[kind]["applicable"] += applicable
                res[kind]["caught_when_applicable"] += caught and applicable
            elif kind == "invented":
                caught = len(e["unsupported_reasons"]) > len(b["unsupported_reasons"]) or e["numeric_wrong"] > b["numeric_wrong"]
                unver = not caught and e["numeric_unparsed"] > b["numeric_unparsed"]
            else:
                caught = bool(e["contradictory_action"]) and not bool(b["contradictory_action"])
                unver = False
            res[kind]["caught"] += caught
            res[kind]["unverifiable"] += unver
            res[kind]["missed"] += not caught and not unver
            if not caught and len(examples[kind]) < 5:
                examples[kind].append({"record_id": a["record_id"], "tail": p[-220:]})

    out = {
        "evaluator_sha256": __import__("hashlib").sha256((ROOT / "revision_2026/explanation_facts.py").read_bytes()).hexdigest(),
        "held_out_set": str(HELD.relative_to(ROOT)),
        "records": len(recs), "answers": len(answers),
        "unperturbed_by_question": by_kind,
        "injected": {k: {"n": v["n"], "not_perturbable": v["not_perturbable"],
                         "caught": rate(v["caught"], v["n"]),
                         "unverifiable_not_caught": rate(v["unverifiable"], v["n"]),
                         "missed": rate(v["missed"], v["n"]),
                         **({"applicable": v["applicable"], "caught_when_applicable": rate(v["caught_when_applicable"], v["applicable"])} if k == "number" else {})}
                     for k, v in res.items()},
        "missed_examples": examples,
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("records", "answers", "injected")}, indent=1))


if __name__ == "__main__":
    main()
