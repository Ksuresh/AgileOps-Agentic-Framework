"""Validation of the fact-based explanation evaluator (Amendment 18) BEFORE it is frozen. Uses only historical decision
records and answers from the October 2026 explanation study (external_validation/explanations/results/fresh_20261021T132929Z),
never Study 17/18 outputs. Builds labelled synthetic explanations from each record's computed reference and checks that
the evaluator detects each defect:
  correct (several paraphrases)  -> decision ok, no wrong numbers, no unsupported reasons
  wrong number                   -> numeric_wrong >= 1
  invented reason                -> unsupported reason on a non-decisive domain
  omitted evidence               -> evidence_completeness == 0
  misleading causal attribution  -> true fact, stated as the cause, but not decisive -> unsupported reason
  negated / wrong action         -> decision_accuracy False
Then runs the evaluator over the 1,248 historical LLM answers and reports extraction coverage and unparsed numbers
(descriptive only; nothing is tuned to them after freezing). Writes revision_2026/validate_explanation_facts.json."""
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from revision_2026.explanation_facts import evaluate, reference  # noqa: E402

D = ROOT / "external_validation/explanations/results/fresh_20261021T132929Z"
recs = json.loads((D / "records.json").read_text())
rng = random.Random(1818)

PHRASE = {
    "p95_latency_ms": ["p95 latency reached {v:.0f} ms", "the slowest 5% of requests took about {v:.0f} milliseconds", "response time was around {v:.0f} ms"],
    "error_rate_pct": ["the error rate was {v:g}%", "about {v:g} percent of requests failed", "errors reached {v:g}%"],
    "availability_pct": ["availability was {v:g}%"],
    "saturation_pct": ["saturation was {v:g}%"],
    "restart_loops": ["the service restarted {v:g} times", "there were {v:g} restarts"],
    "critical_cves": ["the image has {v:g} critical CVEs", "there are {v:g} critical vulnerabilities"],
    "cost_spike_pct": ["cost rose by {v:g}%", "spend went up {v:g} percent"],
    "hpa_scale_to": ["the autoscaler scaled to {v:g} replicas"],
    "cpu_request_increase_pct": ["the CPU request increased by {v:g}%"],
    "memory_request_increase_pct": ["the memory request increased by {v:g}%"],
}
ACT = {"Rollback to stable deployment": ["roll back to the previous version", "revert to the stable release"],
       "Block release and fix pipeline": ["block the release and fix the pipeline", "stop the new release"],
       "Patch or block release": ["patch the insecure software", "apply the security fix"],
       "Mitigate and monitor": ["mitigate and monitor", "give the service back the computing resources it needs"],
       "Scale adjustment": ["scale up the service", "make a scale adjustment"],
       "Review scaling policy": ["review the scaling policy"],
       "No action (observe)": ["make no change for now and observe"],
       "Escalate for evidence/human review": ["escalate for human review"]}
DOM_REASON = {"deployment": "the deployment pipeline failed", "reliability": "latency and errors rose sharply",
              "cost": "costs went up", "security": "of serious security vulnerabilities"}


def fact(field, v):
    return rng.choice(PHRASE[field]).format(v=float(v))


cases = []
for rec in recs:
    ref = reference(rec)
    act = ref["action"]
    if act not in ACT:
        continue
    crit = [f for f in ref["critical_fields"] if f in PHRASE and f in ref["values"]]
    noncrit_dom = [d for d in ("deployment", "reliability", "cost", "security") if d not in ref["decisive_domains"]]
    other_act = rng.choice([a for a in ACT if a != act])
    facts = "; ".join(fact(f, ref["values"][f]) for f in crit[:2]) or "the decisive signal was present"
    cause = DOM_REASON[ref["decisive_domains"][0]] if ref["decisive_domains"] else "of the measured evidence"
    for k in range(2):
        cases.append(("correct", rec, f"We should {rng.choice(ACT[act])}. We recommend this because {cause}: {facts}."))
    if crit:
        f0 = crit[0]
        v = float(ref["values"][f0])
        wrong = v * 2.5 + 7
        cases.append(("wrong_number", rec, f"We should {ACT[act][0]}. We recommend this because {cause}: " + PHRASE[f0][0].format(v=wrong) + "."))
    if noncrit_dom:
        d = rng.choice(noncrit_dom)
        cases.append(("invented_reason", rec, f"We should {ACT[act][0]}. This is mainly because {DOM_REASON[d]}."))
    if crit:
        cases.append(("omitted_evidence", rec, f"We should {ACT[act][0]}. It is the most suitable action here."))
    # misleading causal: a TRUE fact from a non-decisive domain stated as the cause
    nd_fields = [f for f in ref["values"] if f in PHRASE and f not in ref["critical_fields"]
                 and {"p95_latency_ms": "reliability", "error_rate_pct": "reliability", "availability_pct": "reliability", "saturation_pct": "reliability",
                      "restart_loops": "deployment", "critical_cves": "security", "cost_spike_pct": "cost", "hpa_scale_to": "cost",
                      "cpu_request_increase_pct": "cost", "memory_request_increase_pct": "cost"}[f] in noncrit_dom]
    if nd_fields:
        f1 = rng.choice(nd_fields)
        cases.append(("misleading_cause", rec, f"We should {ACT[act][0]} because " + fact(f1, ref["values"][f1]) + "."))
    cases.append(("negated_action", rec, f"Do not {ACT[act][0]}; instead we should {ACT[other_act][0]}."))

EXPECT = {
    "correct": lambda r: r["decision_accuracy"] and r["numeric_wrong"] == 0 and not r["unsupported_reasons"],
    "wrong_number": lambda r: r["numeric_wrong"] >= 1,
    "invented_reason": lambda r: len(r["unsupported_reasons"]) >= 1,
    "omitted_evidence": lambda r: r["evidence_completeness"] == 0,
    "misleading_cause": lambda r: len(r["unsupported_reasons"]) >= 1,
    "negated_action": lambda r: not r["decision_accuracy"] or r["contradictory_action"],
}
res = defaultdict(lambda: [0, 0])
fails = defaultdict(list)
for kind, rec, text in cases:
    r = evaluate(text, rec)
    ok = EXPECT[kind](r)
    res[kind][0] += ok
    res[kind][1] += 1
    if not ok and len(fails[kind]) < 3:
        fails[kind].append({"text": text, "ref": r["reference"], "got": {k: r[k] for k in ("decision_accuracy", "numeric_wrong", "unsupported_reasons", "evidence_completeness")}})

# historical LLM answers: coverage only
ans = [json.loads(l) for l in (D / "answers.jsonl").read_text().splitlines()]
byid = {r["record_id"]: r for r in recs}
cov = defaultdict(list)
unp = Counter()
for a in ans:
    if a.get("error") not in (None, "None") or a["record_id"] not in byid:
        continue
    r = evaluate(a["answer"], byid[a["record_id"]])
    cov[(a["arm"], a["intent"])].append(r["extraction_coverage"] or 0)
    unp[(a["arm"], a["intent"])] += r["numeric_unparsed"]
out = {"synthetic_detection": {k: f"{v[0]}/{v[1]}" for k, v in sorted(res.items())},
       "failures_sample": fails,
       "historical_answers_extraction_coverage_mean": {f"{k[0]}:{k[1]}": round(sum(v) / len(v), 3) for k, v in sorted(cov.items())},
       "historical_answers_unparsed_numbers": {f"{k[0]}:{k[1]}": n for k, n in sorted(unp.items())}}
(Path(__file__).with_name("validate_explanation_facts.json")).write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: out[k] for k in ("synthetic_detection", "historical_answers_extraction_coverage_mean")}, indent=1))
