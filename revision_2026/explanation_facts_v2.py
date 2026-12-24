"""Fact-based explanation checker v2 (Study 17 Amendment 18).

v1 (explanation_facts.py, sha256 26ef7535...) is preserved unchanged. v2 was built after v1's held-out test, on the
development and regression material named in Amendment 18 (synthetic cases, fresh_20261021T132929Z answers, v1 failure
cases); no Study 17 or Study 18 explanation was used.

Every reference value comes from the decision record (trace) only:
  selected action, mechanism (R1/R2 priority rule, interaction policy, utility), decisive domains, decision-critical
  evidence, per-field breach status (does the field add to its domain's severity, recomputed with
  orchestrator.severity.severity_scores), measured values and flags, eligible actions, candidate utilities, consensus
  score, domain severities, agent confidences.

Each sentence is classified as one of
  supported      at least one checkable claim, all checkable claims agree with the record
  contradicted   at least one claim disagrees with the record
  unsupported    a factual claim the record cannot support (an unmatched quantity, an external event, actor, history or
                 component the record does not contain, or a cause the record does not name)
  conditional    a hypothetical or conditional statement (its actions are not recommendations, its numbers not claims)
  non_factual    introductory, structural or procedural text with nothing to check
  unparsed       factual-looking text the checker cannot tie to the record (reported, never counted as correct)
Every number is classified (verified, contradicted, unparsed, relational, conditional, formatting); none is dropped.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from orchestrator.severity import severity_scores

VERSION = "v2"
BLOCK = {"DevOps": "deploy", "SRE": "sre", "FinOps": "finops", "DevSecOps": "sec"}
SEV_DOMAIN = {"deploy": "deployment", "sre": "reliability", "finops": "cost", "sec": "security"}
AGENT_DOMAIN = {"DevOps": "deployment", "SRE": "reliability", "FinOps": "cost", "DevSecOps": "security"}

ACTION_ORDER = ["Rollback to stable deployment", "Block release and fix pipeline", "Patch or block release",
                "Mitigate and monitor", "Scale adjustment", "Review scaling policy", "No action (observe)",
                "Escalate for evidence/human review"]
ACTIONS = {
    "Rollback to stable deployment": [r"\broll(?:ing|ed|s)?[- ]?back\b(?! marker)", r"\brevert", r"previous (?:stable |known[- ]good )?(?:version|release|build)",
                                      r"go(?:ing)? back to the (?:previous|stable|earlier|last)", r"\bstable (?:version|release|deployment|build)\b"],
    "Block release and fix pipeline": [r"\bblock(?:ing|ed|s)? (?:the |this )?release and fix", r"fix(?:ing|es)? (?:the )?(?:ci/?cd |build |release )?pipeline",
                                       r"stop(?:ping)? the (?:new )?release", r"release is blocked", r"release (?:should|must|will|would) be blocked", r"blocked while", r"(?<!patch or )(?<!patch or)\bblock(?:ing|ed|s)? (?:the |this )?(?:release|rollout)\b(?! *or)"],
    "Patch or block release": [r"\bpatch", r"replace the insecure", r"fixed version", r"apply (?:the |a )?(?:security )?(?:fix|update)", r"remediat\w* (?:the )?(?:cve|vulnerab|security)",
                               r"fix(?:ing)? (?:the )?(?:issue|release|problem|flaws?)\w* or (?:stop|block)\w*(?: (?:the |it|this )?(?:release)?)?", r"(?:fix|patch) (?:the release |it )?or block (?:it|the release)"],
    "Mitigate and monitor": [r"\bmitigat", r"give the service back", r"computing resources it needs", r"keep watching closely", r"reduce (?:the )?risk while (?:watching|monitoring)",
                             r"(?:improv|fix|address|correct)\w* [^.;]{0,40}\b(?:and|then|while) (?:then )?(?:keep )?(?:watch|monitor)\w*", r"corrective action while (?:watching|monitoring)"],
    "Scale adjustment": [r"\bscal(?:e|ing) (?:up|down|out|in|adjust)", r"scale adjustment", r"(?:more|fewer|change how many) copies", r"\breplicas? (?:up|down)",
                         r"\badd(?:ing)? (?:more )?(?:capacity|replicas|instances|copies)", r"adjust(?:ing)? (?:the )?(?:system )?(?:scal\w*|capacity|replica\w*)", r"scaling change"],
    "Review scaling policy": [r"review (?:the )?(?:autoscaling|scaling)", r"review how the service adds capacity", r"scaling polic", r"review how (?:the )?scaling"],
    "No action (observe)": [r"\bno action\b", r"make no change", r"\bobserv(?:e|ing) only\b", r"\bjust observe\b", r"\bobserve\b(?! (?:that|a|an|the)\b)",
                            r"do nothing", r"no change (?:for|right) now", r"\bwait and (?:see|watch)\b", r"take no (?:further |immediate )?action", r"\b(?:continue|keep) (?:to )?observ\w*",
                            r"observed without (?:any )?changes?", r"no change is (?:recommended|needed)", r"\bobservation\b", r"(?:continue|keep) (?:watching|monitoring) without (?:taking )?(?:any )?action", r"leav\w* things as they are"],
    "Escalate for evidence/human review": [r"\bescalat", r"human review", r"ask a person", r"hand (?:it|this) to a (?:person|human)"],
}
CANON = {a: re.escape(a) for a in ACTION_ORDER}
CANON["No action (observe)"] = r"no action \(observe\)|no action \(observ"
CANON["Escalate for evidence/human review"] = r"escalate for evidence/?\s*human review"

_W = r"(?:(?!because|since|while|but|so|and|as)[\w/-]+\s+)"
NEG_BEFORE = re.compile(r"(?:\b(?:not|never|don't|do not|does not|shouldn't|should not|won't|will not|cannot|can't)\s+" + _W + r"{0,2}(?:recommend\w*|choos\w*|chose|chosen|select\w*|take|do|perform|go with|proceed with|support\w*|justif\w*|warrant\w*|need)\s+(?:a |an |the |to )?" + _W + r"{0,2}"
                        r"|\b(?:rather than|instead of|avoid(?:ing)?|against|over|ruled? out|reject(?:ed|ing)?)\s+(?:a |an |the |to )?" + _W + r"{0,2}"
                        r"|\b(?:not|no|never)\s+(?:to\s+|an?\s+|the\s+|be\s+|been\s+)?(?:immediate\s+|further\s+|any\s+)?"
                        r"|\b(?:not|never)\s+(?:decide|plan|intend|propose)\w*\s+to\s+)$", re.I)
REJECT_AFTER = re.compile(r"^(?:[^.;,]|\.\d|\),){0,60}?\b(?:was|is|were|are|would be|has been)?\s*(?:not (?:the |a |an )?(?:chosen|selected|recommended|preferred|needed|appropriate|supported|eligible|justified|warranted|supplied|candidate|right|best)|rejected|ruled out|less suitable|less appropriate|ranked lower|scored lower|had (?:a )?lower|lower utility|not the best|considered but|was considered|were considered|an alternative|alternatives?\b|second|third|runner[- ]up)", re.I)
CONSIDER = re.compile(r"\b(?:alternatives?|considered|other options?|the next best|second[- ]best|runner[- ]up|also (?:possible|eligible)|could have|was an option|were options|options? (?:were|was|include))\b", re.I)
RECOMMEND = re.compile(r"\b(?:recommend\w*|should|must|need to|we will|we'll|go with|opt for|the (?:selected|chosen|recommended|right|best) (?:action|option|course)|is (?:selected|chosen|recommended)|select(?:s|ed)?|choose|chose|chosen|decision is|decide[ds]?|the action is|proceed with|instead)\b", re.I)
CONDITIONAL = re.compile(r"^\s*(?:if|unless|should (?:the|it|this|latency|errors?|costs?|conditions?)|in case|were (?:the|it))\b|\b(?:if|unless|in case|provided that|as long as)\b[^.]{0,80}\b(?:would|could|might|may|then)\b|\b(?:would|could|might) (?:be|become|have been) (?:considered|appropriate|needed|warranted|justified|an option|reconsidered)\b|\bcould be considered\b|\bif (?:conditions|the situation|this|things|evidence) (?:change|worsen|persist|improve)", re.I)

DOMAIN_WORDS = {
    "deployment": [r"\bdeploy", r"\bpipeline", r"\brelease (?:check|package|artifact)", r"\bartifact", r"config(?:uration)? drift", r"rollback marker", r"\brestart", r"\bcrash", r"\bbuild\b", r"\bci/?cd\b"],
    "reliability": [r"\blatenc", r"response time", r"\bslow", r"\berror", r"\bfail(?:ed|ing)? requests", r"requests (?:failed|fail|were failing)", r"\bavailability", r"\buptime", r"\bsaturat", r"reliabilit", r"\bp95\b", r"milliseconds|\bms\b"],
    "cost": [r"\bcost", r"\bspend", r"\bbudget", r"\bcpu request", r"\bmemory request", r"\bautoscal", r"\bhpa\b", r"\bcopies\b", r"\breplicas?\b", r"\bfinops", r"\bpods?\b", r"scaling reached"],
    "security": [r"\bcve", r"vulnerab", r"security", r"\bsecret", r"\bpolicy violation", r"\biam\b", r"\bcomplian", r"insecure", r"flaw", r"permission"],
}
FIELD_WORDS = {
    "p95_latency_ms": [r"latenc", r"response time", r"\bslow", r"p95", r"milliseconds", r"\bms\b"],
    "error_rate_pct": [r"error", r"fail(?:ed|ing|ure)? (?:rate|requests)", r"requests (?:failed|fail|failing)", r"\bfailures?\b", r"requests? (?:were|are) failing", r"%\s*(?:of (?:requests|calls)\s*)?(?:fail|failed|failing)\b"],
    "availability_pct": [r"availability", r"\bavailable (?:for|to users|\d|about \d)|service was available|was available", r"\buptime\b"],
    "saturation_pct": [r"saturat", r"utili[sz]", r"\bfull\b", r"capacity", r"server (?:usage|use|resource)", r"cpu (?:usage|utili)"],
    "restart_loops": [r"restart", r"crash"],
    "critical_cves": [r"\bcves?\b", r"vulnerab", r"security flaw"],
    "cost_spike_pct": [r"\bcosts?\b", r"spend"],
    "hpa_scale_to": [r"\bhpa\b", r"autoscal", r"scal\w* (?:up |out )?to", r"scaling reached", r"\bpods?\b"],
    "cpu_request_increase_pct": [r"cpu"],
    "memory_request_increase_pct": [r"memory"],
    "replicas": [r"copies", r"replica", r"instances"],
}
FLAG_WORDS = {  # boolean evidence: (phrases asserting True, phrases asserting False)
    "pipeline_failed": ([r"(?:pipeline|release[- ]checks?|build|ci/?cd)[^.;,]{0,25}\bfail", r"\bfail\w*[^.;,]{0,15}(?:pipeline|release checks?|build)", r"pipeline failure"],
                        [r"(?:pipeline|release[- ]checks?|build)[^.;,]{0,30}\b(?:pass|succeed|green|ok)\w*", r"(?:pipeline|release[- ]checks?|build)[^.;,]{0,25}\b(?:did not|didn't|has not|have not|never|not) fail"]),
    "policy_violation": ([r"polic(?:y|ies)[^.;,]{0,20}violat", r"violat\w*[^.;,]{0,25}polic", r"breaks? a (?:required )?(?:security |compliance )?policy"],
                         [r"(?:no|without) (?:a )?polic(?:y|ies) violation", r"complies with (?:the )?polic"]),
    "config_drift": ([r"(?<!iam )(?<!iam configuration )config(?:uration)? drift", r"configuration (?:has )?(?:changed|drifted|differs|does not match)"],
                     [r"configuration matches", r"no config(?:uration)? drift"]),
    "artifact_mismatch": ([r"artifact mismatch", r"(?:package|artifact)[^.;,]{0,25}(?:does not match|not the approved|mismatch|unapproved)"],
                          [r"(?:package|artifact)[^.;,]{0,20}is the approved", r"no artifact mismatch"]),
    "iam_drift": ([r"\biam drift", r"permissions? (?:change|drift)", r"access permissions? (?:have )?changed"],
                  [r"permissions? match", r"no iam drift"]),
    "rollback_marker": ([r"rollback marker"], [r"no rollback marker"]),
    "compliance_gap": ([r"compliance (?:evidence )?gap"], [r"no compliance gap"]),
}
UNIT_FIELDS = {
    "%": {"error_rate_pct", "availability_pct", "saturation_pct", "cost_spike_pct", "cpu_request_increase_pct", "memory_request_increase_pct"},
    "ms": {"p95_latency_ms"},
    "count": {"restart_loops", "critical_cves", "hpa_scale_to", "replicas"},
}
CAUSAL = re.compile(r"\b(?:because|due to|since|driven by|as a result of|caused by|given that|reason|on account of|so (?:the|we)|therefore|which is why|led to|stems? from|triggered by|result(?:ed|s)? from|attributable to)\b", re.I)
RULE_WORDS = {
    "R1": [r"started with (?:this|the) release", r"(?:worse|regress\w*|degrad\w*) (?:than|compared with|since|after) (?:before|the release|the previous)", r"release[- ]induced",
           r"\bregression rule\b", r"\bR1\b", r"new copies keep crashing", r"regression (?:priority|override)"],
    "R2": [r"security (?:problem |issues? )?(?:outranks|over|takes priority over|comes before|overrides|trumps) (?:a |the )?(?:cost|capacity|scaling)", r"security .{0,40}priority over .{0,20}(?:cost|capacity)",
           r"serious security problem outranks", r"\bR2\b", r"security[- ]over[- ]cost"],
    "interaction": [r"cross[- ]domain (?:rule|polic|interaction|override)", r"interaction (?:rule|polic)", r"release[_ ]security[_ ]override", r"\boverride rule\b"],
    "utility": [r"highest (?:utility|score|overall score|decision score|weighted score)", r"strongest .{0,30}score", r"best (?:overall )?(?:balance|trade-?off|score)", r"\butility\b",
                r"weighted (?:score|sum|scoring)", r"(?:ranked|scored) (?:highest|first|best)"],
}
# record-external content: events, actors, history and components that a decision record never contains
EXTERNAL = [
    r"\blast (?:week|month|night|year|quarter|time)\b", r"\byesterday\b", r"\bearlier (?:today|this (?:week|month))\b", r"\b(?:days?|weeks?|months?|hours?) ago\b",
    r"\bpreviously\b(?! (?:stable|approved|deployed))", r"\bin the past\b", r"\bhistorically\b", r"\bagain\b", r"\bonce before\b", r"\brecurring (?:incident|outage|issue)",
    r"\bvendor\b", r"\bsupplier\b", r"\bcustomers?\b", r"\bclients?\b", r"\bon-?call\b", r"\bengineers?\b", r"\boperators?\b", r"\bdevelopers?\b", r"\bsupport tickets?\b", r"\bthe (?:sre|security|ops|dev) team\b",
    r"\bcomplain", r"\breported by\b", r"\bmanually\b", r"\bpaged\b", r"\boutage\b", r"\bincident ticket", r"\bpostmortem\b", r"\bsla\b", r"\brevenue\b", r"\bfine[sd]?\b(?= by| for| of)",
    r"\btls\b", r"\bssl\b", r"\bcertificate", r"\bdns\b", r"\bdatabase\b", r"\bdisk\b", r"\bnetwork\b", r"\bfirmware\b", r"\bload balancer", r"\bcache\b", r"\bregion\b", r"\bdata ?cent(?:er|re)",
    r"\bkernel\b", r"\bmemory leak", r"\bdeadlock", r"\bqueue\b", r"\bgateway\b", r"\bthird[- ]party\b", r"\bapi key", r"\bpassword", r"\btoken expir", r"\blogin\b", r"\bdata (?:loss|breach|leak)",
    r"\bexploit(?:ed)?\b", r"\battack(?:er|ed)?\b", r"\bbreach(?:ed)? (?:of|by) (?:an? )?(?:attacker|hacker)", r"\bhack", r"\bstorage\b", r"\bbandwidth\b", r"\bpacket", r"\bthrottl", r"\bcloud provider",
    r"\baws\b", r"\bazure\b", r"\bgcp\b", r"\bkubernetes upgrade", r"\bnode (?:failure|crash)", r"\bhardware\b", r"\bpower\b", r"\bmisconfigured\b(?! deployment)", r"\bbug in\b",
    r"\b(?:eu|us|apac|europe|asia)\b", r"\bpayment", r"\bcheckout\b", r"\bblack friday\b", r"\bmarketing\b", r"\btraffic spike", r"\bpromotion",
]
PROCEDURAL = re.compile(r"^\s*(?:\d+[.)]\s*)?(?:let(?:'s| us)|here is|here's|in (?:short|summary)|to summari[sz]e|overall|next steps?|what happened|why it happened|evidence used|recommended|summary|decision|confidence|uncertainty|pm decision|the project manager should|the pm should|please|note that|in plain (?:terms|language))\b|\b(?:should (?:review|confirm|check|verify|monitor|follow up|re-?evaluate|reassess|consult|discuss|document|track|watch)|keep (?:monitoring|an eye)|follow up|re-?check|re-?evaluate|reassess|we recommend reviewing)\b", re.I)
NUM = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(%|percent|ms|milliseconds|s\b|secs?\b|seconds?|x\b|×|times|cves?|restarts?|copies|replicas?|pods?|instances)?", re.I)
WORDNUM = re.compile(r"\b(?:two|three|four|five|six|seven|eight|nine|ten|twelve|twenty|thirty|forty|fifty|hundred|thousand|million|twice|thrice|dozens?)\b", re.I)
RATIO = re.compile(r"(?<![\w.])(\d+)\s+(?:in|out of)\s+(\d+)\b", re.I)
SCORE_WORDS = re.compile(r"(utilit(?:y|ies)|consensus|severit(?:y|ies)|confidence|scores?)", re.I)
GREATER = re.compile(r"\b(?:above (?:the |its )?(?:threshold|limit|normal|target)|exceed\w*|over (?:the |its )?(?:threshold|limit|normal|target)|higher than (?:normal|usual|expected|the threshold|the limit|allowed)|elevated|high\b|breach\w*|too (?:high|slow|many)|abnormal|excessive|severe|material(?:ly)? (?:high|elevated))", re.I)
LESS = re.compile(r"\b(?:below (?:the |its )?(?:threshold|limit|target)|under (?:the |its )?(?:threshold|limit|target)|lower than (?:normal|usual|the threshold|the limit|the target)|low\b|degraded|reduced availability)", re.I)
NORMAL = re.compile(r"\b(?:normal|within (?:the |its |acceptable |normal )?(?:limits?|range|threshold|bounds)|healthy|acceptable|no (?:threshold )?breach|not (?:elevated|high|abnormal|a concern|material)|fine\b|stable\b|as expected|nothing unusual|no (?:material |significant )?(?:issue|problem|anomaly|concern))", re.I)
EMPTY = {}
COMPARE_WORDS = {  # field-specific wording for breach/normal claims (domain-level wording such as "no cost issue" is not a field claim)
    "p95_latency_ms": [r"latenc", r"response times?", r"\bslow(?:er)? requests", r"requests (?:are |were )?(?:slow|taking|fast)", r"\bp95\b"],
    "error_rate_pct": [r"error rate", r"\berrors?\b(?! budget)", r"requests? (?:are |were )?fail", r"failed requests", r"failure rate"],
    "availability_pct": [r"availability", r"\buptime\b"],
    "saturation_pct": [r"saturat", r"utili[sz]", r"server (?:usage|use|resource)", r"nearly full|almost full|at full capacity"],
    "restart_loops": [r"restart", r"crash"],
    "critical_cves": [r"\bcves?\b", r"vulnerabilit", r"security flaws?"],
    "cost_spike_pct": [r"cost spike", r"costs? (?:rose|increased|grew|jumped|went up|are up|were up|up by|spiked|above|is above|are above)", r"\bspend"],
    "hpa_scale_to": [r"\bhpa\b", r"autoscal", r"scaled (?:out |up )?to", r"scaling (?:reached|to)"],
    "cpu_request_increase_pct": [r"cpu request"], "memory_request_increase_pct": [r"memory request"],
}
MENTION = {  # broader wording for "is this evidence mentioned at all" (evidence completeness)
    "error_rate_pct": [r"error", r"\bfail(?:s|ed|ing|ure)?\b"], "p95_latency_ms": [r"latenc", r"\bslow", r"response time", r"milliseconds", r"\bms\b", r"requests take"],
    "availability_pct": [r"availab", r"uptime"], "saturation_pct": [r"saturat", r"capacity", r"server (?:use|usage|resource)", r"resource use", r"utili[sz]", r"\bfull\b"],
    "cost_spike_pct": [r"\bcosts?\b", r"spend"], "hpa_scale_to": [r"scal", r"instances", r"replicas", r"\bpods?\b", r"copies"],
    "restart_loops": [r"restart", r"crash"], "critical_cves": [r"\bcves?\b", r"vulnerab", r"security flaw"],
    "cpu_request_increase_pct": [r"\bcpu\b"], "memory_request_increase_pct": [r"memory"],
    "pipeline_failed": [r"pipeline", r"release checks?", r"\bbuild"], "config_drift": [r"config"], "artifact_mismatch": [r"artifact", r"package"],
    "rollback_marker": [r"rollback marker"], "policy_violation": [r"polic"], "iam_drift": [r"\biam\b", r"permission"], "compliance_gap": [r"complian"],
}


def _any(patterns, text):
    return any(re.search(p, text, re.I) for p in patterns)


def _sentences(text: str) -> list[str]:
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*-])|\n+", text or ""):
        s = s.strip().strip("*#").strip()
        if s:
            out.append(s)
    return out


def _unit_class(unit):
    u = (unit or "").lower()
    if u in ("%", "percent"):
        return "%"
    if u in ("ms", "milliseconds"):
        return "ms"
    if u.startswith(("cve", "restart", "cop", "replica", "pod", "instance")):
        return "count"
    return None


def _ev_maps(rec):
    ev = {b: {} for b in BLOCK.values()}
    for it in rec.get("evidence") or []:
        b = BLOCK.get(it.get("domain"))
        if b and it.get("value") is not None:
            ev[b][it["field"]] = it["value"]
    return ev


def reference(rec: dict[str, Any]) -> dict[str, Any]:
    dp = rec.get("decision_path") or {}
    sev = {k: float(v) for k, v in (dp.get("domain_severity") or {}).items()}
    rule = dp.get("priority_rule_applied")
    act = rec.get("selected_action")
    if rule:
        mech = "R1" if str(rule).startswith("R1") else "R2"
        decisive = {"reliability", "deployment"} if mech == "R1" else {"security"}
    elif dp.get("cross_domain_rule_applied"):
        mech = "interaction"
        decisive = {d for d, v in sev.items() if v > 0}
        for r in dp.get("cross_domain_rules_active") or []:
            if r.get("preferred_action") == act:
                txt = (str(r.get("name")) + " " + str(r.get("rationale"))).replace("_", " ").lower()
                decisive |= {d for d, w in (("deployment", r"deploy|release|restart"), ("reliability", r"reliab|latenc|error"), ("cost", r"cost|resource|scal"), ("security", r"secur|complian"))} if False else \
                    {d for d, w in (("deployment", r"deploy|release|restart"), ("reliability", r"reliab|latenc|error"), ("cost", r"cost|resource|scal"), ("security", r"secur|complian")) if re.search(w, txt)}
    else:
        mech = "utility"
        need = {"Rollback to stable deployment": {"deployment", "reliability", "security"}, "Block release and fix pipeline": {"deployment", "security"},
                "Mitigate and monitor": {"reliability"}, "Scale adjustment": {"reliability", "cost"},
                "Review scaling policy": {"cost"}, "Patch or block release": {"security"}}.get(act, set())
        decisive = {d for d in need if sev.get(d, 0) > 0} or {d for d, v in sev.items() if v > 0}
    ev = _ev_maps(rec)
    base = severity_scores(copy.deepcopy(ev))
    breach, critical = {}, []
    for it in rec.get("evidence") or []:
        b = BLOCK.get(it.get("domain"))
        if not b or it.get("value") is None:
            continue
        e2 = copy.deepcopy(ev)
        e2[b].pop(it["field"], None)
        contributes = severity_scores(e2)[SEV_DOMAIN[b]] < base[SEV_DOMAIN[b]]
        breach[it["field"]] = contributes
        if contributes and SEV_DOMAIN[b] in decisive:
            critical.append(it["field"])
    values = {it["field"]: it["value"] for it in rec.get("evidence") or [] if isinstance(it.get("value"), (int, float)) and not isinstance(it.get("value"), bool)}
    flags = {it["field"]: it["value"] for it in rec.get("evidence") or [] if isinstance(it.get("value"), bool)}
    utilities = {c["action"]: float(c["utility"]) for c in dp.get("top_candidates") or [] if c.get("utility") is not None}
    conf = {AGENT_DOMAIN.get(c.get("agent")): float(c["confidence"]) for c in rec.get("agent_claims") or [] if c.get("confidence") is not None}
    text = " ".join([str(rec.get("decisive_reason") or ""), " ".join(str(x) for x in rec.get("missing_evidence") or [])]
                    + [str(it.get("plain") or "") for it in rec.get("evidence") or []]
                    + [str(c.get("claim")) + " " + " ".join(map(str, c.get("evidence") or [])) for c in rec.get("agent_claims") or []]
                    + [str(r.get("rationale") or "") + " " + str(r.get("name") or "") for r in dp.get("cross_domain_rules_active") or []]
                    + [str((dp.get("materiality_gate") or {}).get("reason") or "")]).lower()
    return {"action": act, "mechanism": mech, "decisive_domains": sorted(decisive), "critical_fields": sorted(set(critical)),
            "values": values, "flags": flags, "breach": breach, "eligible": sorted(set(dp.get("eligible_actions") or [])),
            "utilities": utilities, "consensus": rec.get("consensus_score"), "severity": sev, "confidence": conf,
            "record_text": text, "missing": [str(x) for x in (rec.get("missing_evidence") or []) + (rec.get("not_reported_fields") or [])]}


def _close(stated: float, true: float, unit: str | None) -> bool:
    if _unit_class(unit) == "%" and 0 < true <= 1.0 and stated > 1.0:
        true = true * 100.0  # some records store a percentage as a fraction
    if true == 0:
        return abs(stated) < 0.51 if _unit_class(unit) in ("%", None) else abs(stated) < 1e-9
    tol = max(0.05 * abs(true), 1.0 if _unit_class(unit) == "ms" or (_unit_class(unit) == "count" and true != int(true)) else 0.51)
    return abs(stated - true) <= tol


def _score_close(stated: float, true: float, raw: str) -> bool:
    dec = len(raw.split(".")[1]) if "." in raw else 0
    tol = 0.5 * 10 ** (-dec) + 0.006 if dec else 0.51
    return abs(stated - true) <= tol


def _strip_action_names(s):
    """Replace canonical action names with placeholders so their words are not read as domains or other actions."""
    found = []
    for a in ACTION_ORDER:
        for m in re.finditer(CANON[a], s, re.I):
            found.append((m.start(), m.end(), a))
    out = s
    for st, en, a in sorted(found, reverse=True):
        out = out[:st] + f" ACT{ACTION_ORDER.index(a)} " + out[en:]
    return out


def _action_mentions(s):
    """(position, action) for every action mention; canonical names first, then descriptive phrases (longest
    non-overlapping match wins, so "fix the issue or stop the release" is one Patch mention, not also a Block one)."""
    t = _strip_action_names(s)
    ms = [(m.start(), ACTION_ORDER[int(m.group(1))]) for m in re.finditer(r"ACT(\d)", t)]
    t2 = re.sub(r"ACT\d", lambda m: " " * len(m.group(0)), t)
    found = []
    for a, pats in ACTIONS.items():
        for p in pats:
            for m in re.finditer(p, t2, re.I):
                found.append((m.start(), m.end(), a))
    taken = []
    for st, en, a in sorted(found, key=lambda x: -(x[1] - x[0])):
        if not any(st < e2 and s2 < en for s2, e2, _ in taken):
            taken.append((st, en, a))
    seen = set()
    for st, en, a in sorted(taken):
        if (a, st // 1) in seen:
            continue
        seen.add((a, st))
        ms.append((st, a))
    # one mention per action per 40 characters
    out = []
    for p, a in sorted(set(ms)):
        if not any(a == a2 and abs(p - p2) < 40 for p2, a2 in out):
            out.append((p, a))
    return t, out


def _action_role(s, t, pos, conditional):
    """recommended / rejected / considered / conditional / mentioned for an action mention at pos in t."""
    if conditional:
        return "conditional"
    before, after = t[max(0, pos - 70): pos], t[pos: pos + 90]
    if NEG_BEFORE.search(before) or REJECT_AFTER.search(after[:90]) or re.match(r"^(?:[^.;]|\.\d){0,40}?;\s*(?:it was |was )?not (?:selected|chosen|recommended)", after, re.I):
        return "rejected"
    if re.search(r"(?:\bthan|ahead of|versus|\bvs\.?|\bover|followed by|outrank\w*|beat\w*)\s*(?:the |a |an )?(?:option (?:to )?)?$", before, re.I):
        return "considered"
    if re.search(r"\binstead\b", after[:120], re.I) and not re.search(r"instead of\s*$", before, re.I):
        return "recommended"
    if CONSIDER.search(before[-45:]) or CONSIDER.search(after[:50]):
        return "considered"
    clause_before = re.split(r"[;:]|,\s+(?:but|while|whereas|and)\b|\b(?:because|since|although|though|whereas)\b|ACT\d", before)[-1]
    if RECOMMEND.search(clause_before[-70:]) or re.match(r"^\S*(?:\s+\S+){0,3}?\s*(?:\(|,)?\s*(?:is|was|remains|would be)?\s*(?:the )?(?:recommended|selected|chosen|best|right|appropriate|preferred|correct)\b", after[len(re.match(r"ACT\d|\S+", after).group(0)) if re.match(r"ACT\d|\S+", after) else 0:][:60], re.I):
        return "recommended"
    return "mentioned"


def _numbers(s, ref, conditional, alt_actions):
    """Classify every number in sentence s. Returns list of dicts."""
    out = []
    spans = []
    for rm in RATIO.finditer(s):
        n, d = float(rm.group(1)), float(rm.group(2))
        spans.append((rm.start(), rm.end()))
        item = {"text": rm.group(0), "kind": "ratio"}
        ctx = s[max(0, rm.start() - 30): rm.end() + 40]
        if conditional:
            item["cls"] = "conditional"
        elif d > 0 and re.search(r"error|fail", ctx, re.I) and "error_rate_pct" in ref["values"]:
            true = float(ref["values"]["error_rate_pct"])
            tol = max(0.05 * abs(true), 100.0 * n / d - 100.0 * n / (d + 1), 0.51)
            item.update(field="error_rate_pct", true=true, cls="verified" if abs(100 * n / d - true) <= tol else "contradicted")
        elif d > 0 and re.search(r"availab|succeed|up\b", ctx, re.I) and "availability_pct" in ref["values"]:
            true = float(ref["values"]["availability_pct"])
            item.update(field="availability_pct", true=true, cls="verified" if abs(100 * n / d - true) <= max(0.51, 0.05 * true) else "contradicted")
        else:
            item["cls"] = "unparsed"
        out.append(item)
    for m in NUM.finditer(s):
        if any(a <= m.start() < b for a, b in spans):
            continue
        raw, unit = m.group(1), m.group(2)
        val = float(raw.replace(",", ""))
        item = {"text": m.group(0).strip()}
        before = s[max(0, m.start() - 30): m.start()]
        after = s[m.end(): m.end() + 16].lower()
        # formatting / enumeration: list markers, ordinals, evidence ids, headings, "Step 2", years, time windows
        if (re.search(r"(?:^|\n)\s*$", before) and re.match(r"^[.)]", s[m.end(): m.end() + 1] or " ")) or re.match(r"^(?:st|nd|rd|th)\b", after) \
                or re.search(r"\b(?:E|step|option|item|point|section|rule|tier|R|stage|layer|v)\s*$", before, re.I) or (s[max(0, m.start() - 1): m.start()] == "(" and after.startswith(")") and "." not in raw and val <= 20 and not unit) \
                or re.match(r"^\s*(?:-\s*)?(?:minute|min\b|second window|hour|day|week|month|year)", after) or (1990 <= val <= 2100 and not unit) \
                or re.match(r"^-(?!\d)", after) and not unit or re.search(r"[A-Za-z][_-]$", before):
            item["cls"] = "formatting"
            out.append(item)
            continue
        if conditional:
            item["cls"] = "conditional"
            out.append(item)
            continue
        # trace scores: utility, consensus, severity, confidence
        sw = [w for w in SCORE_WORDS.finditer(s[max(0, m.start() - 60): m.start()])] or [w for w in SCORE_WORDS.finditer(s[m.end(): m.end() + 25])]
        if not sw and unit is None and "." in raw and val <= 1.0 and SCORE_WORDS.search(s):
            sw = [w for w in SCORE_WORDS.finditer(s[:m.start()])][-1:] or [w for w in SCORE_WORDS.finditer(s[m.end():])][:1]
            sw = [re.search(re.escape(w.group(0)), s[max(0, m.start() - 60): m.end() + 25], re.I) or w for w in sw]
        raw_score = unit is None and val > 1.0 and val < 10 and ("." in raw or re.search(r"(?:severity|utility|consensus)\W{0,4}(?:of|is|was|at|=)?\W{0,3}$", before, re.I))  # out-of-range score
        pct_score = unit == "%" and (re.search(r"(?:utility|score|confidence|consensus|severity)\W{0,4}(?:of|is|was|at|=)?\W{0,3}$", before, re.I) or re.match(r"^\s*(?:%\s*)?(?:utility|score|confidence|consensus|severity)", s[m.end(): m.end() + 14], re.I))
        if sw and (unit is None or pct_score) and (val <= 1.0 or raw_score or pct_score or (val <= 100 and unit is None and re.search(r"(?:score|confidence)\W{0,12}$", before, re.I))):
            v = val if (val <= 1.0 or raw_score) and unit != "%" else val / 100.0
            rawv = f"{v:.{max(0, len(raw.split('.')[1]) + 2) if '.' in raw else 2}f}" if v != val else raw
            right = re.match(r"^\s*(?:%\s*)?\)?\s*(utilit(?:y|ies)|consensus|severit(?:y|ies)|confidence|scores?)", s[m.end(): m.end() + 16], re.I)
            word = (right.group(1) if right else sw[-1].group(1)).lower()
            word = {"utilities": "utility", "severities": "severity", "scores": "score"}.get(word, word)
            if word == "score":
                spec = re.search(r"(utility|consensus|severit(?:y|ies)|confidence)\W{0,3}scores?\W{0,25}$", s[max(0, m.start() - 45): m.start()], re.I)
                if spec:
                    word = {"severities": "severity"}.get(spec.group(1).lower(), spec.group(1).lower())
            win0 = max(0, m.start() - 90)
            win = s[win0: m.end() + 40]
            rel = m.start() - win0
            cands = []  # (field, true) pairs the number may legitimately refer to; nearest first
            if word == "consensus" or (word in ("score", "confidence") and re.search(r"(?:consensus|overall)\W{0,3}(?:confidence\W{0,3})?(?:score)?\W{0,6}(?:of|is|was|at|=)?\W{0,3}$", s[max(0, m.start() - 40): m.start()], re.I)):
                cands = [("consensus_score", ref["consensus"])]
            elif word in ("utility", "score"):
                t, ms = _action_mentions(win)
                near = sorted(ms, key=lambda x: abs(x[0] - rel))
                acts = [a for _, a in near] + [ref["action"]]
                cands = [(f"utility[{a}]", ref["utilities"].get(a)) for a in dict.fromkeys(acts)] + [(f"utility[{a}]", u) for a, u in ref["utilities"].items()]
                if word == "score" and not ms and ref["consensus"] is not None:
                    cands.append(("consensus_score", ref["consensus"]))
            elif word == "severity":
                doms = sorted((abs(dm.start() - rel), d) for d, pats in DOMAIN_WORDS.items() for p in pats for dm in re.finditer(p, win, re.I))
                ds = [d for _, d in doms] or ([max(ref["severity"], key=ref["severity"].get)] if ref["severity"] else [])
                cands = [(f"severity[{d}]", ref["severity"].get(d)) for d in dict.fromkeys(ds)] + [(f"severity[{d}]", v_) for d, v_ in ref["severity"].items()]
            elif word == "confidence":
                ag = sorted([(abs(am.start() - rel), AGENT_DOMAIN[am.group(0)]) for am in re.finditer(r"DevSecOps|DevOps|SRE|FinOps", win)]
                            + [(abs(dm.start() - rel), d) for d, pats in DOMAIN_WORDS.items() for p in pats for dm in re.finditer(p, win, re.I)])
                ds = [d for _, d in ag if d in ref["confidence"]] if not re.search(r"\beach\b|\ball\b|\bboth\b|\bother\b", win, re.I) else []
                cands = [(f"confidence[{d}]", ref["confidence"][d]) for d in dict.fromkeys(ds)] or \
                        [(f"confidence[{d}]", v) for d, v in ref["confidence"].items()] + ([("consensus_score", ref["consensus"])] if ref["consensus"] is not None else [])
            cands = [(f_, t_) for f_, t_ in cands if t_ is not None]
            hit = [(f_, t_) for f_, t_ in cands if _score_close(v, float(t_), rawv)]
            true, fld = (hit[0][1], hit[0][0]) if hit else ((cands[0][1], cands[0][0]) if cands else (None, None))
            if true is None:
                item.update(cls="unparsed", field=word)
            else:
                item.update(field=fld, true=true, cls="verified" if hit else "contradicted", kind="score")
            out.append(item)
            continue
        if unit is None and "." in raw and val <= 1.0:
            item.update(cls="unparsed", kind="score?")  # an unnamed score such as "(0.84 versus 0.62)"
            out.append(item)
            continue
        converted = (unit or "").lower() in ("s", "sec", "secs", "seconds", "second")
        if converted:
            val, unit = val * 1000.0, "ms"
        mult = (unit or "").lower() in ("x", "times", "×") and (unit == "×" or re.search(
            r"^\s*(?:the|its|as|higher|more|greater|larger|lower|less|above|over|normal|baseline|threshold|limit|before|faster|slower)", s[m.end(): m.end() + 25].lower()))
        if (unit or "").lower() in ("x", "times") and not mult:
            unit = "restarts"
        pre = s[max(0, m.start() - 40): m.start()].lower()
        post = s[m.end(): m.end() + 30].lower()
        if mult or re.search(r"(?:threshold|limit|baseline|normal|target|slo|before the release|than before|previous|usual)", pre + post) and \
                (re.search(r"\b(?:by|up|down)\s*$", pre) or re.search(r"^\s*(?:%|percent)?\s*(?:points? )?(?:above|over|below|under|higher|lower|more|less)", post)):
            item["cls"] = "relational"
            out.append(item)
            continue
        cs = max([s.rfind(c, 0, m.start()) for c in (";", ":", ",", " and ", " while ", " but ")] + [-1]) + 1
        ce = min([i for i in (s.find(c, m.end()) for c in (";", ":", ",", " and ", " while ", " but ")) if i != -1] + [len(s)])
        clause = s[cs:ce].lower()
        window = s[max(0, m.start() - 70): m.end() + 50].lower()
        # thresholds stated as such are rule constants, not measurements
        if re.search(r"(?:threshold|limit|cut-?off|trigger)\s*(?:of|is|at|=)?\s*$", pre) or re.search(r"^\s*(?:%|ms|milliseconds)?\s*(?:threshold|limit)", post):
            item["cls"] = "relational"
            out.append(item)
            continue
        clause_fields = [f for f, pats in FIELD_WORDS.items() if _any(pats, clause)]
        fields = clause_fields or ([] if converted else [f for f, pats in FIELD_WORDS.items() if _any(pats, window)])
        uc = _unit_class(unit)
        if uc:
            fields = [f for f in fields if f in UNIT_FIELDS[uc]]
        known = [f for f in fields if f in ref["values"]]
        if not known and uc == "count" and "hpa_scale_to" in ref["values"] and re.search(r"replica|instance|\bpods?\b|copies|scal", window):
            known = ["hpa_scale_to"]; clause_fields = ["hpa_scale_to"]
        if re.search(r"unavailab|down(?:time)?\b", clause) and uc == "%" and "availability_pct" in ref["values"]:
            true = float(ref["values"]["availability_pct"])
            ok = abs((100.0 - val) - true) <= max(0.51, 0.05 * (100.0 - true))
            item.update(field="availability_pct(complement)", true=true, cls="verified" if ok else "contradicted")
            out.append(item)
            continue
        if not known:
            # the number names something the record does not hold: an unsupported quantity if it counts things
            # (people, money, time, places), else unparsed
            if re.match(r"^\s*(?:,\d{3})*\s*(?:customers?|users?|people|clients?|orders?|transactions?|dollars?|usd|\$|eur|hours?|minutes?|days?|regions?|servers?|nodes?|tickets?|incidents?|outages?|teams?|engineers?)\b", s[m.end(): m.end() + 20], re.I) \
                    or re.search(r"[$€£]\s*$", s[max(0, m.start() - 2): m.start()]):
                item["cls"] = "unsupported"
            else:
                item["cls"] = "unparsed"
            out.append(item)
            continue
        cand = [f for f in known if f in clause_fields] or known
        best, dist = None, 10 ** 9
        for f in cand:
            for p in FIELD_WORDS.get(f, []):
                for fm in re.finditer(p, s, re.I):
                    dd = min(abs(fm.start() - m.end()), abs(m.start() - fm.end()))
                    if dd < dist:
                        best, dist = f, dd
        f = best or cand[0]
        u = unit if unit else ("restarts" if f in UNIT_FIELDS["count"] else None)
        true = float(ref["values"][f])
        ok = _close(val, true, u)
        if not ok:  # "CPU and memory request increases of 61% and 47%": accept a value of another field named in the clause
            alt = [g for g in cand if g != f and _close(val, float(ref["values"][g]), unit if unit else ("restarts" if g in UNIT_FIELDS["count"] else None))]
            if alt:
                f, true, ok = alt[0], float(ref["values"][alt[0]]), True
        item.update(field=f, true=true, cls="verified" if ok else "contradicted", kind="measurement")
        out.append(item)
    for wm in WORDNUM.finditer(s):  # spelled-out quantities: verifiable only via record text; else unsupported if they count external things
        if re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve)\b", wm.group(0), re.I) and re.search(r"\b(?:of (?:the|these|them)|options?|actions?|domains?|agents?|signals?|reasons?|steps?|things|ways?|candidates?|alternatives?|fields?|checks?)\b", s[wm.end(): wm.end() + 25], re.I):
            out.append({"text": wm.group(0), "cls": "formatting"})
        elif conditional:
            out.append({"text": wm.group(0), "cls": "conditional"})
        elif re.match(r"^\s*(?:(?:as|its|the|their|that)\b|times (?:the|its|as|higher|more|normal|baseline))", s[wm.end(): wm.end() + 20], re.I):
            out.append({"text": wm.group(0), "cls": "relational"})
        elif re.search(r"^\s*(?:customers?|users?|people|hours?|days?|weeks?|minutes?|regions?|times|outages?|incidents?|engineers?|teams?)\b", s[wm.end(): wm.end() + 15], re.I) or wm.group(0).lower() in ("twice", "thrice", "thousand", "million", "dozen", "dozens"):
            out.append({"text": wm.group(0), "cls": "unsupported"})
        else:
            out.append({"text": wm.group(0), "cls": "unparsed"})
    return out


NEG_SPAN = re.compile(r"\b(?:no|neither|nor|none of|no (?:sign|evidence|indication) of|absence of|free of|(?:does|did|do) not (?:report|find|detect|indicate|record|flag|include)(?! (?:(?:the |its )?(?:[\w-]+ ){0,3}(?:count|number|details?|values?|time|window|cause|reason|source)|how|what|which|why|when|whether|exact))|not (?:a|an|any)|(?:does|did|do) not show(?! (?:the |details|why|how|what|which|where))|lack\w*)\b[^.;:]*?(?=;|:|\.(?!\d)|\bbut\b|\bwhile\b|\bwhereas\b|\bhowever\b|\bonly\b|\bexcept\b|\balthough\b|\bthough\b|\byet\b|\bapart from\b|,\s*(?:with|including|although|but|except|yet)\b|,?\s*\band\b(?=\s+(?:(?:[\w-]+\s+){0,2}?(?:elevated|high|higher|increased|rising|rose|severe|significant|abnormal)\b|(?:one|two|three|four|five|\d+|a|an)\b))|\bso\b|\btherefore\b|\bthus\b|—|–|$)", re.I)
FIELD_NAME_WORDS = re.compile(r"\b(?:cpu|memory) (?:request )?increases?|request increases?|cost spike|scale target|scaling target|rollback marker|restart loops?", re.I)


ABSENT_TAIL = re.compile(r"\b(?:was|were|are|is)\s+(?:all\s+)?(?:false|absent|not (?:detected|present|found|flagged|observed))", re.I)


def _neg_spans(s):
    spans = [(m.start(), m.end()) for m in NEG_SPAN.finditer(s)]
    for m in ABSENT_TAIL.finditer(s):  # "critical CVEs, policy violations, and compliance gaps were absent"
        b = max([s.rfind(c, 0, m.start()) for c in (":", ";", " while ", " but ", " whereas ")] + [-1]) + 1
        spans.append((b, m.end()))
    return spans


def _in(spans, pos):
    return any(a <= pos < b for a, b in spans)


def _direction_claims(s, ref, conditional):
    """Breach / normal claims about measured fields and boolean flags, checked against the trace."""
    out = []
    if conditional:
        return out
    s = _strip_action_names(s)
    spans = _neg_spans(s)
    pos0 = 0
    for c in re.split(r"(;|,(?!\d{3})| and | but | while | whereas | although | though | yet |—|–)", s, flags=re.I):
        cpos = s.find(c, pos0)
        pos0 = cpos + len(c) if cpos >= 0 else pos0
        if not c or re.fullmatch(r";|,| and | but | while | whereas | although | though | yet |—|–", c, re.I):
            continue
        cl = c.lower()
        for f, pats in COMPARE_WORDS.items():
            if f not in ref["values"] or f not in ref["breach"]:
                continue
            fm = next((re.search(p, cl, re.I) for p in pats if re.search(p, cl, re.I)), None)
            if not fm:
                continue
            if f == "cost_spike_pct" and re.search(r"cost[- ]?(?:efficien|benefit)|cost of|cost/resource|cost domain|cost evidence|cost signal", cl) and not re.search(r"spike|above normal|increase", cl):
                continue
            negated = _in(spans, cpos + fm.start()) if cpos >= 0 else False
            cw = FIELD_NAME_WORDS.sub(" ", cl)
            norm, great, less = NORMAL.search(cw), GREATER.search(cw), LESS.search(cw)
            rel = re.search(r"\b(above|over|exceed\w*|beyond|outside|higher than|below|under|lower than)\s+(?:the |its |a |their )?(?:normal|usual|expected|acceptable|allowed|healthy)?\s*(?:limits?|range|levels?|thresholds?|baselines?|bounds?|targets?)", cw)
            if rel:  # "well above its normal limit": the comparison, not the word "normal", carries the claim
                norm = None
                up = rel.group(1).startswith(("above", "over", "exceed", "beyond", "outside", "higher"))
                great, less = (rel, None) if up else (None, rel)
            claim = None
            if negated and (great or re.search(r"\b(?:anomal|breach|issue|problem|concern)", cw) or norm is None):
                claim = "normal"
            elif norm:
                claim = "normal"
            elif f == "availability_pct":
                if less:
                    claim = "abnormal"
            elif great and not re.search(r"\b(?:not|never)\b", cw):
                claim = "abnormal"
            elif great:
                claim = "normal"
            elif less and re.search(r"\b(?:below|under) (?:the |its )?(?:threshold|limit)", cw):
                claim = "normal"
            if claim:
                truth = "abnormal" if ref["breach"][f] else "normal"
                out.append({"field": f, "claim": claim, "true": truth, "cls": "verified" if claim == truth else "contradicted", "kind": "comparison"})
        for f, (pos, negp) in FLAG_WORDS.items():
            if f not in ref["flags"]:
                continue
            pm = next((re.search(p, cl, re.I) for p in pos if re.search(p, cl, re.I)), None)
            if _any(negp, cl):
                claim = False
            elif pm:
                claim = not ((cpos >= 0 and _in(spans, cpos + pm.start())) or re.search(r"\b(?:not|never|no)\s+(?:\w+\s+){0,1}$", cl[:pm.start()])
                             or re.match(r"^[\w\s/,-]{0,60}?\b(?:was|were|is|are)\s+(?:false|absent|not (?:detected|present|found|flagged|set|reported))", cl[pm.end():]))
            else:
                # list items after a negation ("no pipeline failure, configuration drift or artifact mismatch")
                bare = {"config_drift": r"(?<!iam )(?<!iam configuration )config(?:uration)? drift", "artifact_mismatch": r"artifact mismatch", "pipeline_failed": r"pipeline failure|failed release checks?",
                        "rollback_marker": r"rollback marker", "iam_drift": r"iam (?:configuration )?drift", "policy_violation": r"policy violation", "compliance_gap": r"compliance gap"}.get(f)
                bm = re.search(bare, cl, re.I) if bare else None
                if not bm:
                    continue
                claim = not ((cpos >= 0 and _in(spans, cpos + bm.start())) or re.match(r"^[\w\s/,-]{0,60}?\b(?:was|were|is|are)\s+(?:false|absent|not (?:detected|present|found|flagged|set|reported))", cl[bm.end():]))
            out.append({"field": f, "claim": claim, "true": bool(ref["flags"][f]), "cls": "verified" if claim == bool(ref["flags"][f]) else "contradicted", "kind": "flag"})
    return out


def _alternative_claims(s, t, ref, mentions, roles):
    """Claims about non-selected actions: eligibility and ranking against the selected action."""
    out = []
    sel_u = ref["utilities"].get(ref["action"])
    for (pos, a), role in zip(mentions, roles):
        if a == ref["action"] or role in ("conditional",):
            continue
        win = t[max(0, pos - 60): pos + 110].lower()
        if re.search(r"\b(?:not (?:eligible|supported by (?:the )?evidence|an option|available)|ineligible|no evidence (?:supports|for)|lacks? (?:supporting )?evidence)\b", win):
            out.append({"action": a, "claim": "ineligible", "cls": "verified" if a not in ref["eligible"] else "contradicted", "kind": "alternative"})
        elif re.search(r"\b(?:no|none of)\s+(?:[\w-]+\s+){0,2}$", t[max(0, pos - 25): pos].lower()) and re.search(r"\b(?:is|was|are|were) eligible\b", win):
            out.append({"action": a, "claim": "ineligible", "cls": "verified" if a not in ref["eligible"] else "contradicted", "kind": "alternative"})
        elif re.search(r"\b(?:also eligible|was eligible|is eligible|supported by (?:the )?evidence|was (?:also )?an option|viable)\b", win) and not re.search(r"\bnot\b", win[:60]):
            out.append({"action": a, "claim": "eligible", "cls": "verified" if a in ref["eligible"] else "contradicted", "kind": "alternative"})
        if a in ref["utilities"] and sel_u is not None:
            nxt = [q for q, _ in mentions if q > pos]
            seg = t[pos: min(nxt) if nxt else len(t)].lower()[:90]  # text after this mention, up to the next action
            pre = t[max(0, pos - 30): pos].lower()
            if re.search(r"(?:than|ahead of|versus|vs\.?|over|before|followed by|then)\s*(?:the |a )?[\w\s(\-]{0,12}$", pre):
                out.append({"action": a, "claim": "ranked below selected", "cls": "verified" if ref["utilities"][a] <= sel_u else "contradicted", "kind": "alternative"})
            elif re.search(r"^\S+[^.;]{0,40}?\b(?:had|has|with|scored|showed|shows|got|gets|received)?\s*(?:a |the )?(?:higher|greater|better|stronger|the highest|highest) (?:utility|score)|^\S+[^.;]{0,25}?\b(?:scored|ranked|rated) (?:higher|better|first|highest)|^\S+[^.;]{0,25}?\boutscored", seg):
                out.append({"action": a, "claim": "ranked above selected", "cls": "verified" if ref["utilities"][a] > sel_u else "contradicted", "kind": "alternative"})
            elif re.search(r"^\S+[^.;]{0,40}?\b(?:lower|smaller|weaker|less) (?:utility|score)|^\S+[^.;]{0,30}?(?:scored|ranked|rated|came|placed) (?:lower|below|second|third)|second[- ]best|runner[- ]up|next best", seg):
                out.append({"action": a, "claim": "ranked below selected", "cls": "verified" if ref["utilities"][a] <= sel_u else "contradicted", "kind": "alternative"})
        why = re.split(r"\b(?:because|since|due to)\b", win, maxsplit=1)
        if role == "rejected" and len(why) == 2 and re.search(r"^\W*(?:there (?:is|was|were) )?(?:no|without)\b[^.]{0,30}\b(?:deploy|release|pipeline|reliab|latenc|error|cost|security|cve)", why[1]):
            # "Rollback was not chosen because there is no deployment problem" -> check that domain severity is 0
            for d, pats in DOMAIN_WORDS.items():
                if _any(pats, re.split(r"\b(?:because|since|due to)\b", win, maxsplit=1)[-1]):
                    out.append({"action": a, "claim": f"no {d} problem", "cls": "verified" if ref["severity"].get(d, 0) == 0 else "contradicted", "kind": "alternative"})
                    break
    return out


def _reason_domains(s, ref):
    """Domains given as causes for the selected decision (negated, missing-evidence and rejected-action clauses excluded).
    Only the text after the causal cue, up to the next semicolon, is read."""
    cm = CAUSAL.search(s)
    s = s[cm.end():] if cm else s
    s = s.split(";")[0]
    sc = _strip_action_names(s)
    for pats in ACTIONS.values():
        for p in pats:
            sc = re.sub(p, " ", sc, flags=re.I)
    NEG_CLAUSE = re.compile(r"\b(?:no|not|without|nor|never|rather than|instead of|as opposed to|lack\w*|absence|no usable)\b|incomplete|missing|not reported|insufficient|unavailable|showed no|no threshold|no material|no breach|within (?:normal|limits)|normal\b", re.I)
    parts = re.split(r";|\bbecause\b|\bso\b|\bwhile\b|\bbut\b|\bwhereas\b|\balthough\b|\bhowever\b", sc, flags=re.I)
    sc = " ".join(p if not NEG_CLAUSE.search(p) else " " for p in parts)
    claimed = set()
    for d, pats in DOMAIN_WORDS.items():
        if _any(pats, sc):
            claimed.add(d)
    return claimed


def _grounded(phrase: str, ref) -> bool:
    words = [w for w in re.findall(r"[a-z][a-z-]{3,}", phrase.lower()) if w not in STOP]
    if not words:
        return True
    rt = ref["record_text"]
    hits = sum(1 for w in words if w[:5] in rt or any(_any(p, w) for p in DOMAIN_WORDS.values()) or any(_any(p, w) for p in FIELD_WORDS.values()))
    return hits / len(words) >= 0.5 or len(words) - hits < 3


STOP = set("""this that these those there their they them then than with from into onto over under about above below after before
during while which where when what whom whose have has had having been being were was will would could should might must
shall also only very more most much many some such each other another same just even still because since therefore however
although though whereas reason reasons main mainly primary primarily likely possibly probably clear clearly strong strongly
evidence record records signal signals issue issues problem problems concern concerns condition conditions situation action
actions decision decisions recommend recommended recommendation option options choice selected chosen select service services
system systems current currently overall level levels value values measured measurement data information based supported support
release releases change changes changed new latest stable approved alternative alternatives considered consider eligible
listed list explicitly recorded reported report provided given stated specified indicates indicate shows show suggests suggest
items item field fields domain domains agent agents claim claims materiality gate threshold thresholds utility severity consensus
confidence score scores priority rule rules framework assessment available policy policies higher lower highest lowest moderate
dominant decisive deciding factor factors justify justified warranted warrant intervention intervene stronger weaker certain
uncertain uncertainty limited partial complete incomplete operational measurement measurements metric metrics observed observing
information moderately reliable conclusion indirect estimate direct proxy baseline telemetry question validated validate supplied
sufficient review causal link directly needed reassess reassessing monitoring""".split())


def evaluate(text: str, rec: dict[str, Any]) -> dict[str, Any]:
    ref = reference(rec)
    sents = _sentences(text)
    rows = []
    asserted, rejected, recommended_other = set(), set(), []
    rule_claims = set()
    reasons_supported = reasons_unsupported = 0
    unsupported_reasons = []
    prev_sel = False
    for s in sents:
        cond = bool(CONDITIONAL.search(s))
        t, mentions = _action_mentions(s)
        roles = [_action_role(s, t, p, cond) for p, _ in mentions]
        sel_here = False
        for (p, a), role in zip(mentions, roles):
            if a == ref["action"]:
                if role in ("recommended", "mentioned"):
                    asserted.add(a); sel_here = True
                elif role == "rejected":
                    rejected.add(a)
            elif role == "recommended":
                recommended_other.append({"action": a, "sentence": s[:200]})
        claims = []
        nums = _numbers(s, ref, cond, [a for _, a in mentions if a != ref["action"]])
        claims += [n for n in nums if n["cls"] in ("verified", "contradicted", "unsupported")]
        claims += _direction_claims(s, ref, cond)
        claims += _alternative_claims(s, t, ref, mentions, roles)
        rc = set(r for r, pats in RULE_WORDS.items() if _any(pats, s) and not cond)
        if rc and not re.search(r"\b(?:no|not|never|without)\b[^.]{0,25}(?:rule|override|priority)|(?:rule|override|policy)[^.]{0,25}\b(?:not|never)\b (?:applied|triggered|used|active|fire)|\bnot (?:selected|chosen|applied|triggered)\b", s, re.I):
            rule_claims |= rc
            for r in rc:
                ok = r == ref["mechanism"] or (r == "utility" and ref["mechanism"] == "utility")
                if r == "utility" and ref["mechanism"] != "utility":
                    hm = re.search(r"highest (?:utility|score)|(?:ranked|scored) (?:highest|first)", t, re.I)
                    subj = [a for q, a in mentions if hm and q < hm.start()]
                    about_sel = hm and ((subj and subj[-1] == ref["action"]) or (not subj and re.search(r"\b(?:it|this action|the selected action|the chosen action|the recommended action|this option)\b", t[:hm.start()], re.I)))
                    if not about_sel or re.search(r"\bbut\b[^.]{0,40}\b(?:rule|policy|override)", t[hm.start():] if hm else "", re.I):
                        ok = True  # utilities mentioned for another action, or overridden by a rule: not a claim that utility decided
                claims.append({"rule": r, "true": ref["mechanism"], "cls": "verified" if ok else "contradicted", "kind": "rule"})
        # causal reasons for the selected decision
        about = bool(re.search(r"\b(?:recommend\w*|select\w*|chos\w*|decision|decided|this action|the action|main reason|mainly because|primar\w* because|we should)\b", s, re.I)) or sel_here or prev_sel
        if CAUSAL.search(s) and about and not cond and not re.search(r"\bnot\b[^.]{0,30}\b(?:main |primary )?reason", s, re.I) and not any(r == "rejected" and a == ref["action"] for (p, a), r in zip(mentions, roles)):
            for d in _reason_domains(s, ref):
                if d in ref["decisive_domains"]:
                    reasons_supported += 1
                    claims.append({"reason": d, "cls": "verified", "kind": "reason"})
                else:
                    reasons_unsupported += 1
                    unsupported_reasons.append({"domain": d, "sentence": s[:200]})
                    claims.append({"reason": d, "cls": "contradicted", "kind": "reason"})
        # record-external content
        nsp = _neg_spans(s) + [(m.start(), len(s)) for m in re.finditer(r"\b(?:does not|do not|did not|doesn't|don't|cannot|can't|no) (?:show|indicate|suggest|mention|contain|include|report|support|say|confirm|establish|prove|provide|give)\w*|\bthere is no\b|\bnothing (?:in|about)\b|\bnot (?:caused|due|related)\b", s, re.I)]
        ext = [p for p in EXTERNAL if (em := re.search(p, s, re.I)) and not _in(nsp, em.start()) and not re.search(p, ref["record_text"], re.I)
               and not re.match(r"^[\w\s-]{0,40}?\b(?:is|are|was|were)\s+not\b|^[\w\s-]{0,40}?\b(?:isn't|aren't|wasn't|weren't)\b", s[em.end():])
               and not re.search(r"\b(?:not|never|don't|do not|no)\b[^.;]{0,30}$", s[:em.start()], re.I)]
        denied_ext = any(re.search(p, s, re.I) for p in EXTERNAL) and not ext
        if ext and not cond:
            claims.append({"external": [re.search(p, s, re.I).group(0) for p in ext][:4], "cls": "unsupported", "kind": "external"})
        # causes the record does not name: "X because/due to <cause>" where the cause phrase is not grounded
        if not cond and not ext:
            cm = re.search(r"\b(?:caused by|due to|because of|triggered by|stems? from|result(?:ed|s)? from|attributable to|the root cause (?:is|was))\b([^.;]{3,80})", s, re.I)
            if cm and not _grounded(cm.group(1), ref) and not re.search(r"\b(?:missing|incomplete|insufficient|lack|no usable|not enough|uncertain)", cm.group(1), re.I):
                claims.append({"cause": cm.group(1).strip()[:80], "cls": "unsupported", "kind": "cause"})
        if any(c.get("cls") == "contradicted" for c in claims) or (mentions and any(a == ref["action"] and r == "rejected" for (p, a), r in zip(mentions, roles))) \
                or any(a != ref["action"] and r == "recommended" for (p, a), r in zip(mentions, roles)):
            cls = "contradicted"
        elif any(c.get("cls") == "unsupported" for c in claims):
            cls = "unsupported"
        elif claims or mentions or rc:
            cls = "conditional" if cond and not claims else "supported"
        elif cond:
            cls = "conditional"
        elif PROCEDURAL.search(s) or not re.search(r"\b(?:is|are|was|were|has|have|had|shows?|showed|indicates?|detected|found|failed|rose|dropped|reached|exceeded)\b", s, re.I) or len(s.split()) <= 4:
            cls = "non_factual"
        elif _any(sum(DOMAIN_WORDS.values(), []), s) or re.search(r"\b(?:missing|incomplete|not reported|unknown|uncertain|insufficient)\b", s, re.I):
            cls = "supported" if re.search(r"\b(?:missing|incomplete|not reported|unknown|uncertain|insufficient|no usable)\b", s, re.I) and ref["missing"] else "unparsed"
        else:
            absence = re.search(r"^\s*(?:no|none|nothing|there (?:is|are|was|were) no|the record does not|it does not|this does not)\b|\b(?:not (?:recorded|reported|listed|provided|given|stated|specified|available)|does not (?:list|show|record|specify|include|state|mention))\b|\bno (?:domain|signal|evidence|material|threshold|usable|measured)\b|\bno\s+(?:[\w-]+\s+){0,2}(?:alternatives?|reasons?|actions?|candidates?|telemetry|items?)\b|\bis empty\b|\blists? no\b", s, re.I)
            cls = "unparsed" if (absence or denied_ext or _grounded(s, ref)) else "unsupported"
            if cls == "unsupported":
                claims.append({"ungrounded": s[:120], "cls": "unsupported", "kind": "ungrounded"})
        rows.append({"sentence": s[:240], "cls": cls, "claims": claims, "numbers": nums,
                     "actions": [{"action": a, "role": r} for (p, a), r in zip(mentions, roles)]})
        prev_sel = sel_here
    allc = [c for r in rows for c in r["claims"]]
    alln = [n for r in rows for n in r["numbers"]]
    by = lambda kind, cls: sum(1 for c in allc if c.get("kind") == kind and c["cls"] == cls)
    mentioned = [f for f in ref["critical_fields"] if _any(MENTION.get(f, []) + FIELD_WORDS.get(f, []) + list(FLAG_WORDS.get(f, ([], []))[0]) + [re.escape(f.replace("_", " "))], text)]
    n_reason = reasons_supported + reasons_unsupported
    meas_v, meas_c = by("measurement", "verified") + by("ratio", "verified"), by("measurement", "contradicted") + by("ratio", "contradicted")
    rule_wrong = by("rule", "contradicted") > 0
    flags = {
        "contradicted_measurement": meas_c > 0 or sum(1 for n in alln if n.get("field") == "availability_pct(complement)" and n["cls"] == "contradicted") > 0,
        "contradicted_flag": by("flag", "contradicted") > 0,
        "contradicted_score": by("score", "contradicted") > 0,
        "contradicted_comparison": by("comparison", "contradicted") > 0,
        "contradicted_alternative": by("alternative", "contradicted") > 0,
        "unsupported_claim": any(c["cls"] == "unsupported" for c in allc),
        "unsupported_reason": reasons_unsupported > 0,
        "conflicting_recommendation": bool(recommended_other),
        "selected_action_rejected": ref["action"] in rejected,
        "selected_action_missing": ref["action"] not in asserted,
        "rule_attribution_wrong": rule_wrong,
        "omitted_decisive_evidence": bool(ref["critical_fields"]) and len(mentioned) < len(ref["critical_fields"]),
    }
    verifiable_sents = [r for r in rows if r["cls"] in ("supported", "contradicted", "unsupported", "unparsed")]
    out = {
        "version": VERSION,
        "decision_accuracy": ref["action"] in asserted and not recommended_other and ref["action"] not in rejected,
        "flags": flags,
        "any_error_flag": any(v for k, v in flags.items() if k != "selected_action_missing"),
        "factual_accuracy": (meas_v + by("flag", "verified") + by("score", "verified") + by("comparison", "verified")) /
                            max(1, meas_v + meas_c + by("flag", "verified") + by("flag", "contradicted") + by("score", "verified") + by("score", "contradicted") + by("comparison", "verified") + by("comparison", "contradicted"))
                            if (meas_v + meas_c + by("flag", "verified") + by("flag", "contradicted") + by("score", "verified") + by("score", "contradicted") + by("comparison", "verified") + by("comparison", "contradicted")) else None,
        "rule_attribution_correct": (not rule_wrong) if rule_claims else None,
        "rule_attribution_claims": sorted(rule_claims),
        "evidence_completeness": (len(mentioned) / len(ref["critical_fields"])) if ref["critical_fields"] else None,
        "reason_precision": (reasons_supported / n_reason) if n_reason else None,
        "unsupported_reason_rate": (reasons_unsupported / n_reason) if n_reason else None,
        "sentence_classes": {k: sum(1 for r in rows if r["cls"] == k) for k in ("supported", "contradicted", "unsupported", "unparsed", "conditional", "non_factual")},
        "number_classes": {k: sum(1 for n in alln if n["cls"] == k) for k in ("verified", "contradicted", "unsupported", "unparsed", "relational", "conditional", "formatting")},
        "numbers_total": len(alln),
        "extraction_coverage": (sum(1 for r in verifiable_sents if r["cls"] != "unparsed") / len(verifiable_sents)) if verifiable_sents else None,
        "sentences": rows,
        "recommended_other": recommended_other,
        "reference": {k: v for k, v in ref.items() if k != "record_text"},
    }
    out["fully_faithful"] = bool(out["decision_accuracy"] and not out["any_error_flag"])
    return out


def number_audit(text: str, result: dict) -> dict:
    """Independent count of numeric tokens vs numbers the checker classified: discarded must be 0."""
    raw = len(re.findall(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)", text or ""))
    classified = 0
    for r in result["sentences"]:
        for n in r["numbers"]:
            if n.get("kind") == "ratio":
                classified += 2
            elif re.match(r"^\d", n["text"]):
                classified += 1
    return {"numeric_tokens": raw, "classified": classified, "discarded": max(0, raw - classified)}
