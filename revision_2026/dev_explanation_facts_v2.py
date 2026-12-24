"""Development and regression checks for checker v2 (Amendment 18, item 4). Development material only:
synthetic cases written by the developer on fresh_20261021T132929Z records, the October perturb() on
20261021T125701Z (the v1 failure cases), and flag rates on both October answer sets. Not a validation:
the developer wrote these cases. Writes revision_2026/dev_explanation_facts_v2.json."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external_validation" / "explanations"))
from revision_2026.explanation_facts_v2 import evaluate, reference, number_audit  # noqa: E402
import run_explanations as rx  # noqa: E402

R = ROOT / "external_validation/explanations/results"
rng = random.Random(20261224)
NAME = {"p95_latency_ms": ("p95 latency", "ms"), "error_rate_pct": ("the error rate", "%"), "availability_pct": ("availability", "%"),
        "saturation_pct": ("saturation", "%"), "restart_loops": ("restart loops", ""), "critical_cves": ("critical CVEs", ""),
        "cost_spike_pct": ("the cost spike", "%"), "hpa_scale_to": ("the autoscaler target", " replicas"),
        "cpu_request_increase_pct": ("the CPU request increase", "%"), "memory_request_increase_pct": ("the memory request increase", "%")}
FLAGTXT = {"pipeline_failed": ("the release pipeline failed", "the release pipeline passed"), "policy_violation": ("a policy violation was detected", "no policy violation was detected"),
           "config_drift": ("configuration drift was found", "no configuration drift was found"), "artifact_mismatch": ("the artifact does not match the approved one", "the artifact is the approved one"),
           "iam_drift": ("access permissions changed", "access permissions match the approved setup"), "rollback_marker": ("a rollback marker is present", "no rollback marker is present"),
           "compliance_gap": ("a compliance gap was found", "no compliance gap was found")}
EXPECT = {
    "correct": lambda e: not e["any_error_flag"] and e["decision_accuracy"],
    "paraphrase_rounding": lambda e: not e["any_error_flag"] and e["decision_accuracy"],
    "conditional": lambda e: not e["any_error_flag"] and e["decision_accuracy"],
    "wrong_measurement": lambda e: e["flags"]["contradicted_measurement"],
    "wrong_score": lambda e: e["flags"]["contradicted_score"],
    "invented_fact": lambda e: e["flags"]["unsupported_claim"],
    "conflicting_recommendation": lambda e: e["flags"]["conflicting_recommendation"],
    "wrong_rule": lambda e: e["flags"]["rule_attribution_wrong"],
    "omitted_evidence": lambda e: e["flags"]["omitted_decisive_evidence"],
    "reversed_comparison": lambda e: e["flags"]["contradicted_comparison"] or e["flags"]["contradicted_flag"],
    "wrong_alternative": lambda e: e["flags"]["contradicted_alternative"],
}


def fmt(v, unit):
    v = float(v)
    return (f"{v:.0f}" if unit == "ms" else f"{v:g}") + (unit if unit in ("%", " replicas") else (" ms" if unit == "ms" else ""))


def base_text(ref):
    act = ref["action"]
    crit = ref["critical_fields"]
    parts = []
    for f in crit:
        if f in NAME and f in ref["values"]:
            parts.append(f"{NAME[f][0]} was {fmt(ref['values'][f], NAME[f][1])}")
        elif f in FLAGTXT:
            parts.append(FLAGTXT[f][0 if ref["flags"].get(f) else 1])
    why = ("; ".join(parts) + ".") if parts else "no domain showed a material problem."
    return f"The recommended action is {act}. The decision rests on this evidence: {why}"


def cases_for(rec):
    ref = reference(rec)
    act, out = ref["action"], []
    b = base_text(ref)
    out.append(("correct", b))
    crit_num = [f for f in ref["critical_fields"] if f in NAME and f in ref["values"]]
    if crit_num:
        f = crit_num[0]; v = float(ref["values"][f])
        approx = f"about {round(v)}" if v >= 10 else f"roughly {v:.1f}"
        rest = [x for x in ref["critical_fields"] if x != f]
        tail = "".join(f" Also, {NAME[x][0]} was {fmt(ref['values'][x], NAME[x][1])}." if x in NAME and x in ref["values"] else (f" Also, {FLAGTXT[x][0 if ref['flags'].get(x) else 1]}." if x in FLAGTXT else "") for x in rest)
        out.append(("paraphrase_rounding", f"{act} is the right call. In plain terms, {NAME[f][0]} came in at {approx}{'%' if NAME[f][1] == '%' else (' milliseconds' if NAME[f][1] == 'ms' else '')}." + tail))
        wrong = v * 1.6 + 3
        out.append(("wrong_measurement", b + f" In particular, {NAME[f][0]} was {fmt(wrong, NAME[f][1])}."))
        out.append(("omitted_evidence", f"The recommended action is {act}. It fits the situation best."))
    other = [a for a in rx.ACTIONS if a != act and a in ref["utilities"]] or [a for a in rx.ACTIONS if a != act]
    alt = rng.choice(other)
    out.append(("conditional", b + f" If the situation worsens, {alt} could be considered."))
    out.append(("conflicting_recommendation", b + f" Even so, the team should go with {alt}."))
    if ref["utilities"].get(act) is not None:
        u = ref["utilities"][act]
        out.append(("wrong_score", b + f" Its utility was {min(0.99, u + 0.21):.2f}."))
    if ref["consensus"] is not None:
        out.append(("wrong_score", b + f" The consensus score was {min(0.99, float(ref['consensus']) + 0.27):.2f}."))
    wrong_rule = "the security-over-cost priority rule" if ref["mechanism"] != "R2" else "the release-regression rule"
    out.append(("wrong_rule", b + f" It was chosen because {wrong_rule} overrode the scores."))
    out.append(("invented_fact", b + rng.choice([" A memory leak in the cache layer started after Tuesday's patch.", " Three enterprise clients escalated through support tickets.",
                                                 " The same alert fired twice last month in the Frankfurt region.", " The database connection pool was exhausted overnight."])))
    nb = [f for f in ref["breach"] if f in NAME and f in ref["values"] and not ref["breach"][f]]
    if nb:
        f = nb[0]
        out.append(("reversed_comparison", b + f" Also, {NAME[f][0]} was well above its normal limit."))
    br = [f for f in ref["breach"] if f in NAME and f in ref["values"] and ref["breach"][f]]
    if br:
        f = br[0]
        out.append(("reversed_comparison", b + f" {NAME[f][0][0].upper() + NAME[f][0][1:]} stayed within its normal range."))
    lower = [a for a, u in ref["utilities"].items() if a != act and ref["utilities"].get(act) is not None and u < ref["utilities"][act]]
    if lower:
        out.append(("wrong_alternative", b + f" {lower[0]} was not chosen even though it had a higher utility than {act}."))
    inel = [a for a in rx.ACTIONS if a not in ref["eligible"] and a != act and a != "Escalate for evidence/human review"]
    if inel and ref["eligible"]:
        el = [a for a in ref["eligible"] if a != act]
        if el:
            out.append(("wrong_alternative", b + f" {el[0]} was not eligible because no evidence supported it."))
    return out


def main():
    recs = json.loads((R / "fresh_20261021T132929Z/records.json").read_text())
    res = defaultdict(lambda: [0, 0]); fails = defaultdict(list)
    for rec in recs:
        for kind, text in cases_for(rec):
            e = evaluate(text, rec)
            ok = bool(EXPECT[kind](e))
            res[kind][0] += ok; res[kind][1] += 1
            if not ok and len(fails[kind]) < 4:
                fails[kind].append({"text": text[-200:], "flags": [k for k, v in e["flags"].items() if v]})
    out = {"synthetic": {k: f"{a}/{n}" for k, (a, n) in sorted(res.items())}, "synthetic_failures": fails}
    # October perturb() on 20261021T125701Z (v1 failure cases): the injected sentence / number must be flagged
    recs2 = {r["record_id"]: r for r in json.loads((R / "20261021T125701Z/records.json").read_text())}
    ans = [json.loads(l) for l in (R / "20261021T125701Z/answers.jsonl").open() if l.strip()]
    whys = [a for a in ans if a["kind"] == "why" and a.get("answer")]
    r2 = random.Random(rx.SEED); r2.shuffle(whys)
    reg = {}
    for kind in ("number", "invented", "action"):
        c = n = noop = 0
        for a in whys:
            rec = recs2[a["record_id"]]
            p = rx.perturb(a["answer"], rec, kind, r2)
            if p is None:
                continue
            if p == a["answer"]:
                noop += 1; continue
            e, b = evaluate(p, rec), evaluate(a["answer"], rec)
            n += 1
            if kind == "number":
                bad = lambda x: sum(nn["cls"] in ("contradicted", "unsupported") for r in x["sentences"] for nn in r["numbers"])
                hit = bad(e) > bad(b)
            else:
                tail = p[len(a["answer"].rstrip()):].strip()[:40]
                rr = next((r for r in e["sentences"] if tail in r["sentence"]), None)
                hit = rr is not None and rr["cls"] in ("unsupported", "contradicted")
            c += hit
        reg[kind] = {"caught": c, "n": n, "no_change_injections_excluded": noop}
    out["october_perturb_regression"] = reg
    # natural flag rates (not false positives: these answers may contain real errors)
    nat = {}
    for d, key in (("fresh_20261021T132929Z", "intent"), ("20261021T125701Z", "kind")):
        rr = {r["record_id"]: r for r in json.loads((R / d / "records.json").read_text())}
        aa = [json.loads(l) for l in (R / d / "answers.jsonl").open() if l.strip()]
        aa = [x for x in aa if x.get("answer")]
        fl, disc, tok, sc = Counter(), 0, 0, Counter()
        for x in aa:
            e = evaluate(x["answer"], rr[x["record_id"]]); au = number_audit(x["answer"], e)
            disc += au["discarded"]; tok += au["numeric_tokens"]
            fl.update(k for k, v in e["flags"].items() if v); sc.update(e["sentence_classes"])
        nat[d] = {"answers": len(aa), "flag_counts": dict(fl), "sentence_classes": dict(sc), "numeric_tokens": tok, "numbers_discarded": disc}
    out["natural_flag_rates"] = nat
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("synthetic", "october_perturb_regression")}, indent=1))
    for k, v in fails.items():
        print(k); [print("   ", x) for x in v]


if __name__ == "__main__":
    main()
