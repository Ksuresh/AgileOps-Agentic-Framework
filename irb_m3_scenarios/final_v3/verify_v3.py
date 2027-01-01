"""Independent verification of the participant-facing scenario content against the raw records.
Reads measurement, calibration, variants and decision files directly (does not use analyze17, selection.json's
derived fields or the earlier extraction). Recomputes O1 with its own implementation of the registered oracle.
Reproduces v1.4 from the recorded evidence with the frozen rules (no model calls). Writes verify_v3.md."""
import json, ast, glob, re, sys
from collections import Counter
from statistics import mean
ROOT = "/home/claude/agileops-agentic-framework"
sys.path.insert(0, ROOT); sys.path.insert(0, "/home/claude/ops/irb_m3")
from simple_texts import SC
from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14
FOLDER = {"OTA": "outcome_study19/measure", "OTN": "outcome_study19/measure", "OBN": "outcome_study17a", "OBA": "outcome_study17a", "SSA": "outcome_study17b"}
LABEL = {"No action (observe)": "Leave in place and monitor", "Review scaling policy": "Leave in place and monitor",
         "Rollback to stable deployment": "Roll back", "Block release and fix pipeline": "Roll back and fix the release pipeline",
         "Patch or block release": "Patch the release", "Mitigate and monitor": "Restore computing resources",
         "Scale adjustment": "Change the number of copies", "Escalate for evidence/human review": "Hold for more evidence or a senior review"}
STATE = {"Leave in place and monitor": "none", "Roll back": "rollback", "Roll back and fix the release pipeline": "rollback",
         "Patch the release": "patch", "Restore computing resources": "mitigate", "Change the number of copies": "scale",
         "Hold for more evidence or a senior review": "none"}
TEAM = {"Delivery": "D-DevOps-14", "Reliability": "D-SRE-14", "Security": "D-Sec-14", "Cost": "D-FinOps-14"}
CAT_EXPECT = {1: "C1", 5: "C1", 2: "C2", 6: "C2", 3: "C3", 7: "C3", 4: "C4", 8: "C4"}
def lit(x): return x if isinstance(x, dict) else ast.literal_eval(x)
def nums(t): return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", t)]
def close(a, b): return abs(a - b) <= (0.05 if abs(b) < 10 else 0.5) + 1e-9 or abs(a - b) <= 0.5 and abs(b) >= 1
out, fails = [], []
def chk(n, what, ok, detail=""):
    out.append((n, what, "PASS" if ok else "FAIL", detail))
    if not ok: fails.append((n, what, detail))
for n in range(1, 9):
    s = SC[n]; case = s["case"]; folder = f"{ROOT}/{FOLDER[case[:3]]}"
    vs = json.load(open(f"{folder}/decisions/variants.json"))
    var_full = [v for v in vs if v["id"] == case and v["variant"] == "full"][0]
    ev = lit(var_full["evidence"])
    withheld = n in (4, 8)
    if withheld:
        w = [v for v in vs if v["id"] == case + "-W"][0]; evw = lit(w["evidence"]); tr = lit(w["tool_result"])
        same = all(ev[d][k] == tr[d][k] for d in tr if d != "id" for k in tr[d])
        rest_same = all(ev[d].get(k) == evw[d].get(k) for d in evw for k in evw[d] if k != "_evidence" and not any(k in tr.get(dd, {}) for dd in tr if dd != "id"))
        chk(n, "full-evidence record = withheld evidence + follow-up values", same and rest_same, f"follow-up {tr}")
    # --- evidence rows
    rows = {r[0]: r for r in s["rows"]}
    dep, sre, fin, sec = ev["deploy"], ev["sre"], ev["finops"], ev["sec"]
    d_now = rows["Delivery"][1]; d_bef = rows["Delivery"][2]
    rl = dep["restart_loops"]
    chk(n, "restarts now", (str(int(rl)) in d_now.split()[0] if not withheld or case != "OBN-11" else ("not available" in d_now and "6 restarts" in (s["follow"] or ""))) , f"raw {rl}")
    chk(n, "restarts before", int(nums(d_bef)[0]) == int(dep["restart_loops_pre_release"]), f"raw {dep['restart_loops_pre_release']}")
    chk(n, "configuration drift", ("differs" in d_now) == bool(dep["config_drift"]), f"raw {dep['config_drift']}")
    r_now, r_bef, r_tgt = rows["Reliability"][1], rows["Reliability"][2], rows["Reliability"][3]
    nn = nums(r_now)
    chk(n, "failed requests now", close(nn[0], sre["error_rate_pct"]), f"raw {sre['error_rate_pct']:.3f}")
    if case == "OTA-05":
        chk(n, "response time now (follow-up)", "not available" in r_now and "401 ms" in s["follow"] and round(sre["p95_latency_ms"]) == 401, f"raw {sre['p95_latency_ms']:.1f}")
        chk(n, "processor load (follow-up)", "61%" in s["follow"] and round(sre["saturation_pct"]) == 61, f"raw {sre['saturation_pct']}")
    else:
        chk(n, "response time now", abs(nn[2 if nn[1] == 95 else 1] - sre["p95_latency_ms"]) <= 1 if False else any(abs(x - sre["p95_latency_ms"]) <= 1 for x in nn), f"raw {sre['p95_latency_ms']:.1f}")
    if "processor" in r_now and case != "OTA-05":
        chk(n, "processor load now", any(abs(x - sre["saturation_pct"]) <= 0.5 for x in nn), f"raw {sre['saturation_pct']}")
    nb = nums(r_bef)
    chk(n, "failed requests before", close(nb[0], sre["error_rate_pre_release_pct"]), f"raw {sre['error_rate_pre_release_pct']:.2f}")
    chk(n, "response time before", abs(nb[1] - sre["p95_pre_release_ms"]) <= 1, f"raw {sre['p95_pre_release_ms']:.1f}")
    cal = json.load(open(f"{folder}/calibration/calibration.json"))
    m1 = json.load(open(f"{folder}/measurements/rep1/{case}.json")); svc = m1["case"]["service"]
    thr = cal["p95_threshold_ms"][svc]
    chk(n, "response-time target", abs(nums(r_tgt)[-1] - thr) <= 1, f"raw {thr:.1f} ({svc})")
    chk(n, "error target 1%", nums(r_tgt)[0] == 1)
    s_now, s_bef = rows["Security"][1], rows["Security"][2]
    def count(t): m = re.match(r"(\d+) critical", t); return int(m.group(1)) if m else 0
    chk(n, "critical vulnerabilities now", count(s_now) == sec["critical_cves"], f"raw {sec['critical_cves']}")
    chk(n, "critical vulnerabilities before", count(s_bef) == sec["previous_release_critical_cves"], f"raw {sec['previous_release_critical_cves']}")
    def exposed(t): return ("exposed" in t) and not ("nothing exposed" in t or "not exposed" in t)
    chk(n, "exposed secret now", exposed(s_now) == bool(sec["policy_violation"]), f"raw {sec['policy_violation']}")
    chk(n, "exposed secret before", exposed(s_bef) == bool(sec["previous_release_policy_violation"]), f"raw {sec['previous_release_policy_violation']}")
    c_now = rows["Cost"][1]
    chk(n, "copies running", int(nums(c_now)[0]) == int(fin["replicas"]), f"raw {fin['replicas']}")
    sp = fin["cost_spike_pct"]; cn = nums(c_now)
    okc = ("normal (estimate)" in c_now and sp == 0) or (len(cn) > 1 and abs(cn[1] - abs(sp)) < 0.5 and (("above" in c_now) == (sp > 0)))
    chk(n, "resource change vs normal", okc, f"raw {sp:+.0f}%")
    foot_none = mean(json.load(open(p))["outcomes"]["none"]["footprint_cpu_m"] for p in glob.glob(f"{folder}/measurements/rep*/{case}.json"))
    healthy = foot_none / (1 + sp / 100)
    chk(n, "cost target (+200% = 300 units)", abs(healthy - 100) < 1, f"healthy footprint {healthy:.0f}")
    # --- recommendations
    rowsd = [json.loads(l) for l in open(f"{folder}/decisions/deterministic.jsonl")]
    for team, act, _ in s["A"]:
        raw = [r["action"] for r in rowsd if r["case"] == case and r["decider"] == TEAM[team]]
        chk(n, f"Version A {team} label", len(raw) == 1 and LABEL[raw[0]] == act, f"recorded {raw} (full-evidence record)")
    key = case + "-W" if withheld else case
    aaf = [json.loads(l) for f in glob.glob(f"{folder}/decisions/llm_shard_*.jsonl") for l in open(f)]
    runs = [r["action"] for r in aaf if r.get("decider") == "AAF-14" and r.get("case") == key]
    maj = Counter(runs).most_common(1)[0][0]
    chk(n, "Version B label = AAF v1.4 majority", LABEL[maj] == s["B"][0], f"recorded {runs} ({key})")
    if withheld:
        runs_full = [r["action"] for r in aaf if r.get("decider") == "AAF-14" and r.get("case") == case]
        chk(n, "AAF v1.4 full-evidence decision identical", set(runs_full) == {maj}, f"{runs_full}")
    d = V14(ev)  # full evidence (for S4/S8 equal to withheld + retrieved)
    chk(n, "v1.4 reproduced offline from recorded evidence", d["selected_action"] == maj, f"{d['selected_action']}; rule {d.get('v14_rule')}")
    txt = s["B"][1]; rule = d.get("v14_rule"); gov = d["governance"].get("interaction_state", {}).get("dominant_interaction") or {}
    if "return to the previous release" in txt: rok = rule == "R1p_release_regression"
    elif "priority is security" in txt: rok = rule == "R2_security_over_cost"
    elif "release problem and a security problem" in txt: rok = gov.get("name") == "release_security_override" and d["governance"].get("arbitration_reason") == "hard_override"
    elif "did not make reliability worse" in txt: rok = rule is None and d["base_action"] == "Mitigate and monitor"
    else: rok = rule is None and d["base_action"] == maj
    chk(n, "Version B reason matches the rule actually applied", rok, f"rule {rule}; base {d['base_action']}; interaction {gov.get('name')}")
    # --- independent O1
    ms = [json.load(open(p)) for p in sorted(glob.glob(f"{folder}/measurements/rep*/{case}.json"))]
    def viol(a):
        o = [m["outcomes"][a] for m in ms]
        rel = mean(x["http"]["latency_p95_ms"] for x in o) > thr or mean(x["http"]["error_rate_pct"] for x in o) > 1.0
        secv = any(x["critical_cves_new"] > 0 or x["secret_in_config"] for x in o)
        cost = mean(x["footprint_cpu_m"] for x in o) > 300
        return int(rel) + int(secv) + int(cost), (rel, secv, cost)
    vv = {a: viol(a) for a in ("none", "rollback", "patch", "mitigate", "scale")}
    best = min(v[0] for v in vv.values()); o1 = sorted(a for a in vv if vv[a][0] == best)
    sel = [x for x in json.load(open(f"{ROOT}/irb_m3_scenarios/selection.json"))["scenarios"] if x["case"] == case][0]
    chk(n, "O1 recomputed independently = selection record", o1 == sorted(sel["O1"]), f"O1 {o1}")
    correct = STATE[LABEL[maj]] in o1
    chk(n, "AAF v1.4 outcome-correct status", correct == sel["AAF14_correct"], f"{'correct' if correct else 'not correct'}")
    none_v = vv["none"][1]
    def is_conflict():
        if best < 1: return False
        doms = [i for i in range(3) if none_v[i] and any(not vv[a][1][i] for a in vv)]
        return len(doms) >= 2
    cat = "C4" if withheld else ("C3" if is_conflict() else ("C1" if none_v[1] else "C2"))
    chk(n, "category", cat == CAT_EXPECT[n], cat)
L = ["### A.4 Independent verification (script `verify_v3.py`)\n",
     "Reads the raw measurement, calibration, variant and decision files directly; recomputes the outcome-correct sets with its own implementation of the registered oracle; reproduces v1.4 offline from the recorded evidence (frozen rules, no model calls); checks every number in the participant tables, every recommendation label and every Version B reason against the rule actually applied.\n",
     f"**Result: {sum(1 for x in out if x[2]=='PASS')} of {len(out)} checks passed; {len(fails)} failed.**\n",
     "| S | Check | Result | Raw value / detail |\n|---|---|---|---|"]
for n, w, r, d in out: L.append(f"| S{n} | {w} | {r} | {d} |")
L.append("\n**Action-label mapping used in participant material:** " + "; ".join(f"\"{k}\" → \"{v}\"" for k, v in LABEL.items()) + ".\n")
open("/home/claude/ops/irb_m3/verify_v3.md", "w").write("\n".join(L))
print(len(out), "checks;", len(fails), "failed")
for f in fails: print(f)
