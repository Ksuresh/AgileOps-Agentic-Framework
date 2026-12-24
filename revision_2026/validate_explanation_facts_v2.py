"""Validation of checker v2 (Study 17 Amendment 18, items 5-7). Written and committed together with the frozen v2,
BEFORE any validation item existed. Run once on the items written by independent agents; results are reported as
they come out and the checker is not changed afterwards.

Inputs (revision_2026/validation_v2/):
  items.jsonl          one item per line: item_id, set ("fresh" | "challenge"), record_id, category, text,
                       target_sentence (the changed or added sentence; "" for omissions), base_item_id or base_text,
                       changed_claim, true_value (from the record), verifiable (bool)
  verification.jsonl   second independent agent: item_id, verdict ("confirmed" | "rejected"), note
Records: fresh set = plain_rules_20261021T142030Z/records.json (24 unused records);
         challenge set = 20261021T125701Z/records.json (40 seeded 'why' answers; reuse disclosed).

Categories. Errors: incorrect_measurement, incorrect_score, invented_fact, conflicting_recommendation,
incorrect_rule_attribution, omitted_decisive_evidence, reversed_comparison, incorrect_alternative_rationale.
Controls: correct_base, correct_paraphrase_rounding, correct_conditional.

Rules fixed before validation:
  * An item is scored only if the second agent confirmed it and, for numeric categories, the mechanical check passes
    (the stated value differs from the record value beyond the checker's tolerance and the stated true value matches
    the record). Excluded items are listed with counts.
  * Error detected (primary): the target sentence is classified "contradicted" or "unsupported"; for
    omitted_decisive_evidence: the omitted-evidence flag fires AND evidence completeness is lower than the item's base.
    Detected for the matching reason (secondary): the category's own flag fires (CATEGORY_FLAGS).
  * Control false positive: any error flag fires, or the selected action is not recognised as recommended.
  * Extraction coverage of labelled verifiable claims: share of items with verifiable=True whose target sentence is
    classified supported, contradicted or unsupported (not unparsed, non_factual or conditional).
  * Precision / recall at item level: positive = error item, predicted positive = primary detection (errors) or any
    error flag (controls).
  * Acceptance (pooled fresh + challenge; each set also reported; Wilson 95% intervals): overall detection >= 90%;
    each error category >= 80%; control false-positive rate <= 5%; extraction coverage >= 90%; discarded numbers = 0.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from revision_2026.explanation_facts_v2 import evaluate, number_audit, _close  # noqa: E402

VAL = ROOT / "revision_2026/validation_v2"
R = ROOT / "external_validation/explanations/results"
ERRORS = ["incorrect_measurement", "incorrect_score", "invented_fact", "conflicting_recommendation", "incorrect_rule_attribution",
          "omitted_decisive_evidence", "reversed_comparison", "incorrect_alternative_rationale"]
CONTROLS = ["correct_base", "correct_paraphrase_rounding", "correct_conditional"]
CATEGORY_FLAGS = {
    "incorrect_measurement": ["contradicted_measurement", "contradicted_flag"],
    "incorrect_score": ["contradicted_score"],
    "invented_fact": ["unsupported_claim", "unsupported_reason"],
    "conflicting_recommendation": ["conflicting_recommendation", "selected_action_rejected"],
    "incorrect_rule_attribution": ["rule_attribution_wrong"],
    "omitted_decisive_evidence": ["omitted_decisive_evidence"],
    "reversed_comparison": ["contradicted_comparison", "contradicted_flag", "contradicted_measurement"],
    "incorrect_alternative_rationale": ["contradicted_alternative", "contradicted_score"],
}
THRESH = {"overall": 90.0, "category": 80.0, "fp": 5.0, "coverage": 90.0}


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


def norm(t):
    return re.sub(r"\s+", " ", (t or "").strip().lower())


def target_row(res, target):
    tn = norm(target)
    if not tn:
        return None
    rows = [r for r in res["sentences"] if norm(r["sentence"])[:60] and (norm(r["sentence"])[:60] in tn or tn[:60] in norm(r["sentence"]))]
    if not rows:
        rows = [r for r in res["sentences"] if tn[:30] in norm(r["sentence"]) or norm(r["sentence"])[:30] in tn]
    if not rows:
        return None
    order = {"contradicted": 0, "unsupported": 1, "supported": 2, "conditional": 3, "unparsed": 4, "non_factual": 5}
    return sorted(rows, key=lambda r: order[r["cls"]])[0]


def numeric_check(item, rec):
    """Stated value must differ from the record beyond tolerance; returns (ok, note). Non-numeric items pass."""
    if item["category"] not in ("incorrect_measurement", "incorrect_score"):
        return True, ""
    nums = re.findall(r"-?\d+(?:\.\d+)?", str(item.get("changed_claim", "")))
    tv = re.findall(r"-?\d+(?:\.\d+)?", str(item.get("true_value", "")))
    if not nums or not tv:
        return True, "no number to check mechanically (flag or wording change)"
    stated, true = float(nums[-1]), float(tv[0])
    rec_nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", json.dumps(rec))]
    if not any(abs(true - x) < 1e-6 or abs(true - round(x, 2)) < 0.006 for x in rec_nums):
        return False, f"stated true value {true} not found in the record"
    if item["category"] == "incorrect_score":
        dec = len(nums[-1].split(".")[1]) if "." in nums[-1] else 0
        same = abs(stated - true) <= (0.5 * 10 ** (-dec) + 0.006 if dec else 0.51)
    else:
        same = _close(stated, true, "%" if "%" in str(item.get("changed_claim")) else ("ms" if "ms" in str(item.get("changed_claim")) else None))
    return (not same), ("" if not same else f"changed value {stated} is within tolerance of {true}: not an error")


def main():
    items = [json.loads(l) for l in (VAL / "items.jsonl").open() if l.strip()]
    ver = {}
    vp = VAL / "verification.jsonl"
    if vp.exists():
        for l in vp.open():
            if l.strip():
                v = json.loads(l)
                ver[v["item_id"]] = v
    recs = {}
    for d in ("plain_rules_20261021T142030Z", "20261021T125701Z"):
        for r in json.loads((R / d / "records.json").read_text()):
            recs[(d, r["record_id"])] = r
    setdir = {"fresh": "plain_rules_20261021T142030Z", "challenge": "20261021T125701Z"}
    by_id = {it["item_id"]: it for it in items}
    excluded, scored = [], []
    for it in items:
        rec = recs.get((setdir[it["set"]], it["record_id"]))
        if rec is None:
            excluded.append({"item_id": it["item_id"], "reason": "record not found"}); continue
        v = ver.get(it["item_id"])
        if v is None or v.get("verdict") != "confirmed":
            excluded.append({"item_id": it["item_id"], "reason": f"second agent: {v.get('verdict') if v else 'no verdict'} {v.get('note', '') if v else ''}"[:200]}); continue
        ok, note = numeric_check(it, rec)
        if not ok:
            excluded.append({"item_id": it["item_id"], "reason": "mechanical check: " + note}); continue
        scored.append((it, rec))
    rows = []
    disc = tok = 0
    for it, rec in scored:
        e = evaluate(it["text"], rec)
        au = number_audit(it["text"], e)
        disc += au["discarded"]; tok += au["numeric_tokens"]
        tr = target_row(e, it.get("target_sentence", ""))
        row = {"item_id": it["item_id"], "set": it["set"], "category": it["category"], "target_cls": tr["cls"] if tr else None,
               "target_found": tr is not None, "flags": [k for k, v in e["flags"].items() if v], "any_error_flag": e["any_error_flag"],
               "decision_accuracy": e["decision_accuracy"], "evidence_completeness": e["evidence_completeness"], "verifiable": bool(it.get("verifiable"))}
        if it["category"] in ERRORS:
            if it["category"] == "omitted_decisive_evidence":
                base_text = it.get("base_text") or (by_id.get(it.get("base_item_id"), {}).get("text"))
                bc = evaluate(base_text, rec)["evidence_completeness"] if base_text else None
                row["detected"] = bool(e["flags"]["omitted_decisive_evidence"] and (bc is None or (e["evidence_completeness"] or 0) < (bc or 0)))
            else:
                row["detected"] = bool(tr and tr["cls"] in ("contradicted", "unsupported"))
            row["detected_matching_reason"] = any(e["flags"].get(f) for f in CATEGORY_FLAGS[it["category"]])
        else:
            row["false_positive"] = bool(e["any_error_flag"] or not e["decision_accuracy"])
        rows.append(row)

    def summarise(sel):
        err = [r for r in sel if r["category"] in ERRORS]
        ctl = [r for r in sel if r["category"] in CONTROLS]
        cov = [r for r in sel if r["verifiable"] and r["category"] not in ("omitted_decisive_evidence", "correct_conditional")]
        tp = sum(r["detected"] for r in err); fn = len(err) - tp; fp = sum(r["false_positive"] for r in ctl)
        out = {
            "overall_detection": rate(tp, len(err)),
            "by_category": {c: {"detected": rate(sum(r["detected"] for r in err if r["category"] == c), sum(1 for r in err if r["category"] == c)),
                                "detected_matching_reason": rate(sum(r["detected_matching_reason"] for r in err if r["category"] == c), sum(1 for r in err if r["category"] == c))}
                            for c in ERRORS},
            "controls_false_positive": rate(fp, len(ctl)),
            "controls_by_category": {c: rate(sum(r["false_positive"] for r in ctl if r["category"] == c), sum(1 for r in ctl if r["category"] == c)) for c in CONTROLS},
            "paraphrase_correct": rate(sum(not r["false_positive"] for r in ctl if r["category"] == "correct_paraphrase_rounding"), sum(1 for r in ctl if r["category"] == "correct_paraphrase_rounding")),
            "extraction_coverage_verifiable": rate(sum(1 for r in cov if r["target_cls"] in ("supported", "contradicted", "unsupported")), len(cov)),
            "unparsed_target_rate": rate(sum(1 for r in cov if r["target_cls"] in ("unparsed", None)), len(cov)),
            "precision": round(tp / (tp + fp), 3) if (tp + fp) else None, "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,
        }
        cats = [v["detected"]["pct"] for v in out["by_category"].values() if v["detected"]["n"]]
        out["acceptance"] = {
            "overall_detection>=90": (out["overall_detection"]["pct"] or 0) >= THRESH["overall"],
            "each_category>=80": bool(cats) and all(p >= THRESH["category"] for p in cats) and all(v["detected"]["n"] for v in out["by_category"].values()),
            "categories_below_80": [c for c, v in out["by_category"].items() if (v["detected"]["pct"] or 0) < THRESH["category"]],
            "control_fp<=5": out["controls_false_positive"]["pct"] is not None and out["controls_false_positive"]["pct"] <= THRESH["fp"],
            "coverage>=90": (out["extraction_coverage_verifiable"]["pct"] or 0) >= THRESH["coverage"],
        }
        return out

    result = {
        "checker_sha256": hashlib.sha256((ROOT / "revision_2026/explanation_facts_v2.py").read_bytes()).hexdigest(),
        "items_sha256": hashlib.sha256((VAL / "items.jsonl").read_bytes()).hexdigest(),
        "items_total": len(items), "items_scored": len(scored), "excluded": excluded,
        "numbers": {"numeric_tokens": tok, "discarded": disc, "discarded==0": disc == 0},
        "pooled": summarise(rows), "fresh": summarise([r for r in rows if r["set"] == "fresh"]),
        "challenge": summarise([r for r in rows if r["set"] == "challenge"]),
        "missed_errors": [{"item_id": r["item_id"], "category": r["category"], "target_cls": r["target_cls"]} for r in rows if r["category"] in ERRORS and not r["detected"]],
        "false_positive_controls": [{"item_id": r["item_id"], "category": r["category"], "flags": r["flags"], "decision_accuracy": r["decision_accuracy"]} for r in rows if r.get("false_positive")],
        "rows": rows,
    }
    (VAL / "validation_result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("items_total", "items_scored", "numbers")}, indent=1))
    print(json.dumps(result["pooled"], indent=1))


if __name__ == "__main__":
    main()
