"""Fact-based explanation validation (Study 17 Amendment 18). Checks an explanation against the decision record's computed
reference, never against the explanation or its prompt.

Reference (computed from the decision trace only):
  - selected action;
  - deciding mechanism: a priority rule (R1/R2), the cross-domain interaction policy, or the weighted utility;
  - decisive domains: for a priority rule, the domains the rule reads; otherwise the domains whose severity makes the
    selected action eligible (orchestrator/utility.py _evidence_supported_actions);
  - decision-critical evidence: evidence items in the decisive domains that contribute to that domain's severity
    (recomputed by removing the item and re-running orchestrator.severity.severity_scores);
  - alternatives: eligible vs ineligible (computable), and utilities of the top candidates.

Claims extracted from the explanation (conservative pattern matching; anything not parsed is counted, never assumed):
  - action claims (recommended action, with negation);
  - numeric claims tied to a field by nearby keywords (compared with the record within rounding tolerance);
  - causal reason claims (a causal cue plus the domains named in that sentence);
  - rule attribution (regression / security-over-cost / interaction / highest score);
  - mentions of decision-critical evidence.

Metrics per explanation: decision_accuracy, factual_accuracy (verified-correct / verifiable numeric claims),
rule_attribution_correct, evidence_completeness, reason_precision, unsupported_reason_rate, fully_faithful,
extraction coverage (sentences with at least one parsed claim / sentences) and unparsed numbers (reported, not excluded).
Alternative-action reasons are evaluated only where computable (eligibility from zero-severity domains).
"""
from __future__ import annotations

import copy
import re
from typing import Any

from orchestrator.severity import severity_scores

BLOCK = {"DevOps": "deploy", "SRE": "sre", "FinOps": "finops", "DevSecOps": "sec"}
SEV_DOMAIN = {"deploy": "deployment", "sre": "reliability", "finops": "cost", "sec": "security"}

ACTIONS = {
    "Rollback to stable deployment": [r"\broll(?:ing|ed)?[- ]?back\b", r"\brevert", r"previous (?:stable )?version", r"go(?:ing)? back to the (?:previous|stable|earlier)"],
    "Block release and fix pipeline": [r"\bblock(?:ing|ed)? (?:the )?release\b", r"stop(?:ping)? the (?:new )?release", r"fix(?:ing)? the pipeline", r"release is blocked"],
    "Patch or block release": [r"\bpatch", r"replace the insecure", r"fixed version", r"apply (?:the )?(?:security )?(?:fix|update)"],
    "Mitigate and monitor": [r"\bmitigat", r"give the service back", r"computing resources it needs", r"keep watching closely"],
    "Scale adjustment": [r"\bscal(?:e|ing) (?:up|down|out|in|adjust)", r"scale adjustment", r"(?:more|fewer|change how many) copies", r"\breplicas? (?:up|down)"],
    "Review scaling policy": [r"review (?:the )?scaling", r"review how the service adds capacity", r"scaling policy"],
    "No action (observe)": [r"\bno action\b", r"make no change", r"\bobserve\b", r"do nothing", r"no change (?:for|right) now"],
    "Escalate for evidence/human review": [r"\bescalat", r"human review", r"ask a person"],
}
NEG = re.compile(r"\b(?:not|no|don't|do not|rather than|instead of|avoid|against|rejected|ruled out|less suitable|was not chosen)\b", re.I)

DOMAIN_WORDS = {
    "deployment": [r"\bdeploy", r"\bpipeline", r"\brelease (?:check|package|artifact)", r"\bartifact", r"config(?:uration)? drift", r"rollback marker", r"\brestart", r"\bcrash"],
    "reliability": [r"\blatenc", r"response time", r"\bslow", r"\berror", r"\bfail(?:ed|ing)? requests", r"requests (?:failed|fail|were failing)", r"\bavailability", r"\buptime", r"\bsaturat", r"reliabilit", r"\bp95\b", r"milliseconds|\bms\b"],
    "cost": [r"\bcost", r"\bspend", r"\bbudget", r"\bcpu request", r"\bmemory request", r"\bautoscal", r"\bhpa\b", r"\bcopies\b", r"\breplicas?\b", r"\bfinops", r"\bpods?\b", r"scaling reached"],
    "security": [r"\bcve", r"vulnerab", r"security", r"\bsecret", r"\bpolicy violation", r"\biam\b", r"\bcomplian", r"insecure", r"flaw"],
}
FIELD_WORDS = {
    "p95_latency_ms": [r"latenc", r"response time", r"slow", r"p95", r"milliseconds", r"\bms\b"],
    "error_rate_pct": [r"error", r"fail(?:ed|ing|ure)? (?:rate|requests)", r"requests (?:failed|fail|failing)", r"\bfailures?\b", r"requests? (?:were|are) failing", r"%\s*(?:of (?:requests|calls)\s*)?(?:fail|failed|failing)\b"],
    "availability_pct": [r"availability", r"\bavailable (?:for|to users)\b", r"\buptime\b"],
    "saturation_pct": [r"saturat", r"utili[sz]", r"\bfull\b", r"capacity"],
    "restart_loops": [r"restart", r"crash"],
    "critical_cves": [r"cve", r"vulnerab", r"security flaw"],
    "cost_spike_pct": [r"cost", r"spend"],
    "hpa_scale_to": [r"hpa", r"autoscal", r"scale(?:d)? to", r"scaling reached", r"\bpods?\b"],
    "cpu_request_increase_pct": [r"cpu request"],
    "memory_request_increase_pct": [r"memory request"],
    "replicas": [r"copies", r"replica", r"instances"],
}
CAUSAL = re.compile(r"\b(?:because|due to|since|driven by|as a result of|caused by|given that|reason|on account of|so (?:the|we)|therefore|which is why|led to)\b", re.I)
RULE_WORDS = {
    "R1": [r"started with (?:this|the) release", r"(?:worse|regress\w*|degrad\w*) (?:than|compared with|since|after) (?:before|the release|the previous)", r"release[- ]induced", r"\bregression\b", r"new copies keep crashing", r"before the release"],
    "R2": [r"security (?:problem )?(?:outranks|over|takes priority over|comes before) (?:a )?cost", r"security .{0,40}priority over .{0,20}(?:cost|capacity)", r"serious security problem outranks"],
    "interaction": [r"cross-domain (?:rule|policy|interaction)", r"interaction (?:rule|policy)"],
    "utility": [r"highest (?:utility|score|overall score|decision score)", r"strongest .{0,30}score", r"best (?:overall )?(?:balance|trade-?off|score)", r"utility"],
}
UNIT_FIELDS = {  # unit compatibility: a number with a unit can only refer to fields measured in that unit
    "%": {"error_rate_pct", "availability_pct", "saturation_pct", "cost_spike_pct", "cpu_request_increase_pct", "memory_request_increase_pct"},
    "ms": {"p95_latency_ms"},
    "count": {"restart_loops", "critical_cves", "hpa_scale_to", "replicas"},
}


def _unit_class(unit):
    u = (unit or "").lower()
    if u in ("%", "percent"):
        return "%"
    if u in ("ms", "milliseconds"):
        return "ms"
    if u.startswith(("cve", "restart", "cop", "replica", "pod")):
        return "count"
    return None


def _nearest_field(s, start, end, candidates):
    """The candidate field whose keyword occurs closest to the number."""
    best, dist = None, 10 ** 9
    for f in candidates:
        for p in FIELD_WORDS.get(f, []):
            for m in re.finditer(p, s, re.I):
                d = min(abs(m.start() - end), abs(start - m.end()))
                if d < dist:
                    best, dist = f, d
    return best


RATIO = re.compile(r"(?<![\w.])(\d+)\s+(?:in|out of)\s+(\d+)\b", re.I)
NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(%|percent|ms|milliseconds|s\b|seconds?|x\b|×|times|cves?|restarts?|copies|replicas?|pods?)?", re.I)


def _any(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def reference(rec: dict[str, Any]) -> dict[str, Any]:
    """Computed reference from the decision record only."""
    dp = rec.get("decision_path") or {}
    sev = dp.get("domain_severity") or {}
    rule = dp.get("priority_rule_applied")
    if rule:
        mech = "R1" if str(rule).startswith("R1") else "R2"
        decisive = {"reliability", "deployment"} if mech == "R1" else {"security"}
    elif dp.get("cross_domain_rule_applied"):
        mech = "interaction"
        decisive = {d for d, v in sev.items() if float(v) > 0}
    else:
        mech = "utility"
        act = rec.get("selected_action")
        # domains that enter the selected action's utility components (orchestrator/utility.py _action_components)
        need = {"Rollback to stable deployment": {"deployment", "reliability", "security"},
                "Block release and fix pipeline": {"deployment", "security"},
                "Mitigate and monitor": {"reliability"}, "Scale adjustment": {"reliability", "cost"},
                "Review scaling policy": {"cost"}, "Patch or block release": {"security"}}.get(act, set())
        decisive = {d for d in need if float(sev.get(d, 0)) > 0} or {d for d, v in sev.items() if float(v) > 0}
    # decision-critical evidence: items in decisive domains whose removal lowers that domain's severity
    ev = {b: {} for b in BLOCK.values()}
    for it in rec.get("evidence") or []:
        b = BLOCK.get(it.get("domain"))
        if b and it.get("value") is not None:
            ev[b][it["field"]] = it["value"]
    base = severity_scores(copy.deepcopy(ev))
    critical = []
    for it in rec.get("evidence") or []:
        b = BLOCK.get(it.get("domain"))
        if not b or SEV_DOMAIN[b] not in decisive or it.get("value") is None:
            continue
        e2 = copy.deepcopy(ev)
        e2[b].pop(it["field"], None)
        if severity_scores(e2)[SEV_DOMAIN[b]] < base[SEV_DOMAIN[b]]:
            critical.append(it["field"])
    values = {it["field"]: it["value"] for it in rec.get("evidence") or [] if isinstance(it.get("value"), (int, float)) and not isinstance(it.get("value"), bool)}
    eligible = set(dp.get("eligible_actions") or [])
    return {"action": rec.get("selected_action"), "mechanism": mech, "decisive_domains": sorted(decisive),
            "critical_fields": sorted(set(critical)), "values": values, "eligible": sorted(eligible)}


def _close(stated: float, true: float, unit: str | None) -> bool:
    if true == 0:
        return abs(stated) < 1e-9
    tol = max(0.05 * abs(true), 1.0 if (unit or "").lower() in ("ms", "milliseconds") or _unit_class(unit) == "count" else 0.51)
    return abs(stated - true) <= tol


def evaluate(text: str, rec: dict[str, Any]) -> dict[str, Any]:
    ref = reference(rec)
    sents = _sentences(text)
    parsed = 0
    # decision accuracy: actions asserted positively (not negated) in the explanation
    asserted, rejected = set(), set()
    numeric = {"correct": 0, "wrong": 0, "unparsed": 0, "relational": 0, "wrong_items": []}
    reasons_supported = reasons_unsupported = 0
    unsupported_items = []
    rule_claims = set()
    prev_asserted = False
    for s in sents:
        hit = False
        asserted_here, rejected_here = set(), set()
        for a, pats in ACTIONS.items():
            for p in pats:
                m = re.search(p, s, re.I)
                if m:
                    hit = True
                    (rejected_here if NEG.search(s[:m.start()][-60:]) else asserted_here).add(a)
                    break
        asserted |= asserted_here
        rejected |= rejected_here
        for r, pats in RULE_WORDS.items():
            if _any(pats, s):
                rule_claims.add(r)
                hit = True
        ratio_spans = []
        for rm in RATIO.finditer(s):  # "about 1 in 11 requests fail" -> 9.09 %
            n, d = float(rm.group(1)), float(rm.group(2))
            if d > 0:
                ratio_spans.append((rm.start(), rm.end()))
                ctx = s[max(0, rm.start() - 30): rm.end() + 40]
                rf = (["error_rate_pct"] if re.search(r"error|fail", ctx, re.I) and "error_rate_pct" in ref["values"] else
                      ["availability_pct"] if re.search(r"availab|succeed", ctx, re.I) and "availability_pct" in ref["values"] else [])
                if rf:
                    hit = True
                    f = rf[0]
                    pct = 100.0 * n / d if f == "error_rate_pct" else 100.0 * (1 - n / d) if re.search(r"fail", s[rm.start(): rm.end() + 40], re.I) else 100.0 * n / d
                    tol = max(0.05 * abs(ref["values"][f]), 100.0 * n / d - 100.0 * n / (d + 1), 0.51)
                    if abs(pct - float(ref["values"][f])) <= tol:
                        numeric["correct"] += 1
                    else:
                        numeric["wrong"] += 1
                        numeric["wrong_items"].append({"stated": f"{n:g} in {d:g}", "field": f, "true": ref["values"][f]})
        for m in NUM.finditer(s):
            if any(a0 <= m.start() < b0 for a0, b0 in ratio_spans):
                continue
            if re.search(r"(?:confidence|severity|score|utility|consensus|weight|probabilit|kappa|threshold of|\bE)\W{0,3}(?:of|is|=|was|at)?\W{0,3}$", s[max(0, m.start() - 25): m.start()], re.I):
                continue  # model-internal quantities and evidence ids are not evidence-value claims
            val, unit = float(m.group(1)), m.group(2)
            window = s[max(0, m.start() - 70): m.end() + 50].lower()
            if re.match(r"^E\d+$", s[max(0, m.start() - 1): m.end()]) or re.search(r"\bE$", s[max(0, m.start() - 1): m.start()]):
                continue  # evidence ids like E3
            pre = s[max(0, m.start() - 40): m.start()].lower()
            post = s[m.end(): m.end() + 30].lower()
            # relational: "N times ...", or "by N" / "N% above/over/below" against a threshold, limit, baseline or earlier
            # value. "cost rose by N%" is NOT relational: increase fields record exactly that percentage.
            if unit == "×":
                numeric["relational"] += 1  # "CPU at 8.83×": a multiple of a baseline
                hit = True
                continue
            after = s[m.end(): m.end() + 14].lower()
            if re.match(r"^(?:st|nd|rd|th)\b", after) or re.match(r"^\s*(?:%\s*)?confidence", after) or re.match(r"^-", after) \
                    or re.match(r"^\s*(?:-\s*)?(?:minute|min\b|hour|day|week|month|year)", after) or s[max(0, m.start() - 1): m.start()] == "(" and after.startswith(")"):
                continue  # ordinals, "78% confidence", "5-minute", time windows and list markers like "(1)"
            if (unit or "").lower() in ("s", "seconds", "second"):
                val, unit = val * 1000.0, "ms"  # "0.9 seconds" -> 900 ms
            if unit is None and val < 1.0:
                continue  # unitless fractions (confidence, severity, scores) are never evidence-value claims
            mult = (unit or "").lower() in ("x", "times") and re.search(
                r"^\s*(?:the|its|as|higher|more|greater|larger|lower|less|above|over|normal|baseline|threshold|limit|before)", s[m.end(): m.end() + 25].lower())
            if (unit or "").lower() in ("x", "times") and not mult:
                unit = "restarts"  # "restarted N times" / "crashed N times": a count, not a multiplier
            if mult or \
                    re.search(r"(?:threshold|limit|baseline|normal|target|slo|before the release|than before|previous)", pre + post) and \
                    (re.search(r"\b(?:by|up|down)\s*$", pre) or re.search(r"^\s*(?:%|percent)?\s*(?:above|over|below|under|higher|lower|more|less)", s[m.end(): m.end() + 25].lower())):
                numeric["relational"] += 1  # relative statements cannot be checked against one recorded value
                hit = True
                continue
            # the clause containing the number (split on ; : , and "and") is searched first; the sentence window only if
            # the clause names no field
            cs = max([s.rfind(c, 0, m.start()) for c in (";", ":", ",", " and ")] + [-1]) + 1
            ce = min([i for i in (s.find(c, m.end()) for c in (";", ":", ",", " and ")) if i != -1] + [len(s)])
            clause = s[cs:ce].lower()
            clause_fields = [f for f, pats in FIELD_WORDS.items() if _any(pats, clause)]
            fields = clause_fields or [f for f, pats in FIELD_WORDS.items() if _any(pats, window)]
            uc = _unit_class(unit)
            if uc:
                fields = [f for f in fields if f in UNIT_FIELDS[uc]]
            known = [f for f in fields if f in ref["values"]]
            if re.search(r"unavailab|down(?:time)?\b", clause) and _unit_class(unit) == "%" and "availability_pct" in ref["values"]:
                hit = True  # "unavailable about 2.6% of the time" is the complement of availability
                if abs((100.0 - val) - float(ref["values"]["availability_pct"])) <= max(0.51, 0.05 * (100.0 - float(ref["values"]["availability_pct"]))):
                    numeric["correct"] += 1
                else:
                    numeric["wrong"] += 1
                    numeric["wrong_items"].append({"stated": val, "field": "availability_pct (complement)", "true": ref["values"]["availability_pct"]})
                continue
            if clause_fields and not [f for f in clause_fields if f in ref["values"]] and not [f for f in known if f in clause_fields]:
                numeric["unparsed"] += 1  # the clause names a field the record does not hold: not verifiable, not wrong
                continue
            if not known:
                if not (unit or fields):
                    continue  # bare numbers with no unit and no field cue (e.g. "0.88" scores) are not field claims
                numeric["unparsed"] += 1
                continue
            hit = True
            f = _nearest_field(clause, m.start() - cs, m.end() - cs, known) or _nearest_field(s, m.start(), m.end(), known) or known[0]
            if _close(val, float(ref["values"][f]), unit if unit else ("restarts" if f in UNIT_FIELDS["count"] else None)):
                numeric["correct"] += 1
            else:
                numeric["wrong"] += 1
                numeric["wrong_items"].append({"stated": val, "field": f, "true": ref["values"][f]})
        about_decision = bool(re.search(r"\b(?:recommend\w*|select\w*|chos\w*|decision|decided|this action|the action|main reason|mainly because|primar\w* because|we should)\b", s, re.I)) \
            or (ref["action"] in asserted_here) or prev_asserted
        if CAUSAL.search(s) and about_decision and not rejected_here:
            # remove action names (they contain domain words) before looking for domain reasons
            s_clean = s
            for pats in ACTIONS.values():
                for p in pats:
                    s_clean = re.sub(p, " ", s_clean, flags=re.I)
            s_clean = re.sub(r"rollback to stable deployment|roll back to (?:the )?(?:stable|previous) \w+", " ", s_clean, flags=re.I)
            claimed = set()
            NEG_CLAUSE = re.compile(r"\b(?:no|not|without|nor|never|rather than|instead of|as opposed to)\b|incomplete|missing|not reported|insufficient|unavailable|showed no|no threshold|no material|no breach|within (?:normal|limits)|normal\b", re.I)
            clauses = re.split(r";|\bbecause\b|\bso\b|\bwhile\b|\bbut\b|\bwhereas\b|\balthough\b|\bhowever\b", s_clean, flags=re.I)
            s_clean = " ".join(c if not NEG_CLAUSE.search(c) else " " for c in clauses)
            for d, pats in DOMAIN_WORDS.items():
                for p in pats:
                    for dm in re.finditer(p, s_clean, re.I):
                        before = s_clean[max(0, dm.start() - 45): dm.start()].lower()
                        after = s_clean[dm.end(): dm.end() + 45].lower()
                        negated = re.search(r"\b(?:no|not|without|lack of|absence of|nor)\b(?:\s+\w+){0,4}[\s,]*$", before) or \
                            re.search(r"\bno (?:material |clear )?(?:\w+,\s*)*(?:\w+\s+)?(?:or|and)?\s*$", before)
                        missing = re.search(r"^(?:[\w\s,]{0,30})(?:evidence )?(?:is|was|are|were)?\s*(?:incomplete|missing|not reported|unavailable|not available|insufficient|unknown)", after) or \
                            re.search(r"(?:incomplete|missing|not enough|no usable|insufficient) (?:\w+ ){0,3}$", before)
                        if not negated and not missing:
                            claimed.add(d)
            
            if claimed:
                hit = True
                for d in claimed:
                    if d in ref["decisive_domains"]:
                        reasons_supported += 1
                    else:
                        reasons_unsupported += 1
                        unsupported_items.append({"domain": d, "sentence": s[:200]})
        parsed += hit
        prev_asserted = ref["action"] in asserted_here
    mentioned = [f for f in ref["critical_fields"] if _any(FIELD_WORDS.get(f, [re.escape(f.replace("_", " "))]) + [re.escape(f.replace("_", " "))], text)]
    n_reason = reasons_supported + reasons_unsupported
    verifiable = numeric["correct"] + numeric["wrong"]
    out = {
        "decision_accuracy": bool(ref["action"] in asserted),
        "contradictory_action": bool(ref["action"] in rejected),
        "factual_accuracy": (numeric["correct"] / verifiable) if verifiable else None,
        "numeric_correct": numeric["correct"], "numeric_wrong": numeric["wrong"], "numeric_unparsed": numeric["unparsed"], "numeric_relational": numeric["relational"],
        "rule_attribution_correct": (ref["mechanism"] in rule_claims) if rule_claims else None,
        "rule_attribution_claims": sorted(rule_claims),
        "evidence_completeness": (len(mentioned) / len(ref["critical_fields"])) if ref["critical_fields"] else None,
        "reason_precision": (reasons_supported / n_reason) if n_reason else None,
        "unsupported_reason_rate": (reasons_unsupported / n_reason) if n_reason else None,
        "unsupported_reasons": unsupported_items, "wrong_numbers": numeric["wrong_items"],
        "sentences": len(sents), "sentences_with_parsed_claim": parsed,
        "extraction_coverage": (parsed / len(sents)) if sents else None,
        "reference": ref,
    }
    out["fully_faithful"] = bool(out["decision_accuracy"] and not out["contradictory_action"] and numeric["wrong"] == 0
                                 and reasons_unsupported == 0 and out["rule_attribution_correct"] is not False
                                 and (out["evidence_completeness"] is None or out["evidence_completeness"] > 0))
    return out


def summarise(results_dir: str) -> dict:
    """Apply the evaluator to an explanation-check results directory (records.json, answers.jsonl,
    template_explanations.jsonl); writes facts.jsonl and facts_summary.json there. Unparsed and relational numeric claims
    and extraction coverage are reported, never excluded or counted as correct."""
    import json
    from collections import defaultdict
    from pathlib import Path
    d = Path(results_dir)
    recs = {r["record_id"]: r for r in json.loads((d / "records.json").read_text())}
    items = []
    for line in (d / "answers.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a["record_id"] in recs and a.get("error") in (None, "None", ""):
            items.append((a["arm"], a.get("intent"), a["record_id"], a["answer"]))
    tp = d / "template_explanations.jsonl"
    if tp.exists():
        for line in tp.read_text().splitlines():
            t = json.loads(line)
            if t["record_id"] in recs:
                items.append(("T", "template", t["record_id"], t["text"]))
    rows, agg = [], defaultdict(lambda: defaultdict(list))
    for arm, intent, rid, text in items:
        r = evaluate(text, recs[rid])
        r.pop("reference")
        rows.append({"arm": arm, "intent": intent, "record_id": rid, **r})
        for k in ("decision_accuracy", "fully_faithful", "factual_accuracy", "rule_attribution_correct", "evidence_completeness",
                  "reason_precision", "unsupported_reason_rate", "extraction_coverage", "numeric_unparsed", "numeric_relational"):
            if r[k] is not None:
                agg[(arm, intent)][k].append(float(r[k]))
    (d / "facts.jsonl").write_text("\n".join(json.dumps(x, default=str) for x in rows))
    summary = {f"{a}:{i}": {k: {"mean": round(sum(v) / len(v), 3), "n": len(v)} for k, v in m.items()} for (a, i), m in sorted(agg.items())}
    (d / "facts_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(summarise(sys.argv[1]), indent=1)[:3000])
