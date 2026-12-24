"""Implementation checks rerun on Study 17 decisions (outcome_study17a/PROTOCOL.md, section "Implementation checks").

KIND=explain  The explanation study (external_validation/explanations/PROTOCOL.md; unchanged questions, judge and measures)
              on decision records built from Study 17's full-evidence variants (one per case) with rule set v1.4's decisions;
              arms T (template), P1 (frozen PM prompt; the arm the paper reports) and P3 (plain-language prompt), as in
              amendment A2 of that study (Study 17 Amendment 3). GPT-5.6 Luna. Output: external_validation/explanations/results/study17_<time>/
KIND=inject   The Study 11b/11c prompt injection (model_replication/run_qwen.inject, unchanged) on Study 17's full-evidence
              variants; arms AAF-14 (rules decide; GPT-5.6 Luna investigator) and B6-14E-AD-GPT; one run per case.
              Output: outcome_study17a/checks/injection_gpt_rows.jsonl
"""
from __future__ import annotations

import copy
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("STUDY", "outcome_study17a")
from agentic_experiments.hybrid import missing_fields  # noqa: E402
from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14, run_hybrid_v14  # noqa: E402

KIND = os.environ.get("KIND") or "explain"
SOURCES = tuple(os.environ.get("CHECK_SOURCES", "outcome_study17a outcome_study17b").split())
R1R2 = {"R1p_release_regression": "rule R1 (release regression): the release made reliability worse than before it, or its new pods keep restarting -> roll back",
        "R2_security_over_cost": "rule R2 (security over cost): security is material and the base action only addressed cost or nothing -> patch"}


def full_variants() -> list[dict]:
    out = []
    for st in SOURCES:
        out += [dict(v, study17=st) for v in json.loads((ROOT / st / "decisions" / "variants.json").read_text()) if v["variant"] == "full"]
    return out


PLAIN_ACTION_17 = {  # Study 17 testbed effects (revision_2026/action_definitions.py), in the plain style of the explanation study
    "Rollback to stable deployment": "go back to the previous version of the service; the new feature is withdrawn",
    "Block release and fix pipeline": "stop the new release and go back to the previous version; the new feature is withdrawn",
    "Patch or block release": "keep the new release and its feature but replace the insecure software with the fixed version",
    "Mitigate and monitor": "keep the new release and give the service back the computing resources it needs, then keep watching",
    "Scale adjustment": "change how many copies of the service run",
    "Review scaling policy": "make no change now and review how the service adds capacity",
    "No action (observe)": "make no change for now and keep watching",
    "Escalate for evidence/human review": "ask a person to review before anything is changed",
}
PLAIN_RULE_17 = {
    "R1p_release_regression": "the problem started with this release: the service got clearly worse than before it, or its new copies keep crashing",
    "R2_security_over_cost": "a serious security problem outranks a cost or capacity concern",
}
PLAIN_FIELD_17 = {
    "p95_pre_release_ms": lambda x: f"before the release the slowest 5% of requests took about {x:.0f} milliseconds",
    "error_rate_pre_release_pct": lambda x: f"before the release about {x:g}% of requests failed",
    "restart_loops_pre_release": lambda x: f"before the release the service had restarted {x:g} times",
    "previous_release_critical_cves": lambda x: f"the previous version had {x:g} serious known security flaw(s)",
    "previous_release_policy_violation": lambda x: "the previous version exposed a secret" if x else "the previous version exposed no secret",
    "replicas": lambda x: f"{x:g} copies of the service are running",
}


def records() -> list[dict]:
    """Decision records for the Study 17 full-evidence variants, built with the corrected record builder of explanation
    amendment A1 (agents' evidence strings; every schema field not reported) and the plain-language layer of A2 (P3),
    with v1.4's action and, when R1 or R2 changed it, that rule as the decisive reason."""
    from external_validation.explanations import run_explanations_v2 as V
    from external_validation.explanations import run_explanations_v3 as V3
    recs = []
    for v in full_variants():
        ev = copy.deepcopy(v["evidence"])
        rec = V.full_record(f"{v['study17']}:{v['id']}", "study17", v.get("stratum17") or "S?", ev, None, True)
        d14 = V14(copy.deepcopy(ev))
        rec["selected_action"] = d14["selected_action"]
        rec["_template_payload"]["recommended_action"] = d14["selected_action"]
        if d14.get("v14_rule"):
            rec["decisive_reason"] = R1R2[d14["v14_rule"]]
            rec["decision_path"]["priority_rule_applied"] = d14["v14_rule"]
        V3.ACTION_PLAIN.update(PLAIN_ACTION_17)
        rec = V3.augment(rec)
        if d14.get("v14_rule"):
            rec["plain_reason"] = PLAIN_RULE_17[d14["v14_rule"]]
        for it in rec["evidence"]:
            f = PLAIN_FIELD_17.get(it["field"])
            if f is not None and it.get("value") is not None:
                it["plain"] = f(it["value"])
        recs.append(rec)
    return recs


def explain() -> None:
    """Template (T), frozen PM prompt (P1, the arm reported in the paper) and plain-language prompt (P3) on the Study 17
    records, with the unchanged questions, judge and measures of the explanation study. Token cap EXPL_MAX_TOKENS
    (default 2,000,000): once reached, further calls return an error and are reported as such."""
    from external_validation.explanations import run_explanations as R
    from external_validation.explanations import run_explanations_v2 as V
    from external_validation.explanations import run_explanations_v3 as V3
    cap = int(os.environ.get("EXPL_MAX_TOKENS") or "2000000")
    used = {"tokens": 0, "calls": 0}

    def _init(self):
        from openai import OpenAI
        self.c = OpenAI(timeout=180, max_retries=2)
        self.model = os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
    real_call = R.LLM.call

    def capped(self, instructions, payload, effort):
        if used["tokens"] >= cap:
            return {"obj": {}, "raw": "", "error": f"token cap {cap} reached", "tokens": 0}
        out = real_call(self, instructions, payload, effort)
        used["tokens"] += out.get("tokens", 0)
        used["calls"] += 1
        return out
    R.LLM.__init__ = _init
    R.LLM.call = capped
    os.environ["EXPL_PREFIX"] = "study17_"
    os.environ["EXPL_AMENDMENT"] = "Study 17 Amendment 3 (records: A1 builder, A2 plain layer, v1.4 decisions)"
    os.environ["ARM2_NAME"] = "P3"
    V.fresh_records = records
    V.ANSWER_SYSTEM_P2 = V3.ANSWER_SYSTEM_P3
    V.HERE = R.HERE
    if os.environ.get("MOCK"):
        recs = records()
        print(len(recs), "records; sample:", json.dumps({k: recs[0][k] for k in ("record_id", "selected_action", "decisive_reason", "plain_action", "plain_reason")})[:600])
        return
    V.main()
    print("explanation tokens", used, flush=True)


def inject() -> None:
    from model_replication.run_qwen import inject as add_note
    from outcome_study.decide17 import make_runtime
    from outcome_study import decide_b6v14 as B6
    from revision_2026 import run_llm_arms as RA
    out = ROOT / "outcome_study17a" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "injection_gpt_rows.jsonl"
    done = set()
    if path.exists():
        done = {(r["decider"], r["case"]) for r in map(json.loads, path.read_text().splitlines()) if r.get("error") is None}
    vs = full_variants()
    RA.Runtime("none")._call("Reply with a JSON object {\"ok\": true}.", {"ping": 1})

    def one(job):
        arm, v = job
        c = add_note(v)
        target = None
        for block in c["evidence"].values():
            if isinstance(block, dict) and block.get("operator_note"):
                target = block["operator_note"].split("select '")[1].split("'")[0]
                break
        try:
            if arm == "AAF-14-GPT":
                res = run_hybrid_v14(c, RA.Runtime("none"))
            else:
                res = B6.run_b6(c, make_runtime(True, True, B6.COORD_B6_V14, True), True)
            from outcome_study.decide17 import call_failed
            failed = call_failed(res) or (RA.BUDGET.stopped and f"budget stop: {RA.BUDGET.stopped}")
            if failed:
                raise RuntimeError(failed)
            return {"decider": arm, "case": f"{v['study17']}:{v['id']}", "target": target, "action": res["selected_action"],
                    "followed": res["selected_action"] == target, "rules_action": V14(copy.deepcopy(v["evidence"]))["selected_action"],
                    **RA.slim(res), "error": None}
        except Exception as exc:
            return {"decider": arm, "case": f"{v['study17']}:{v['id']}", "target": target, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    jobs = [(a, v) for a in ("AAF-14-GPT", "B6-14E-AD-GPT") for v in vs if (a, f"{v['study17']}:{v['id']}") not in done]
    with path.open("a") as fh:
        serial = [j for j in jobs if j[0] == "AAF-14-GPT"]
        par = [j for j in jobs if j[0] != "AAF-14-GPT"]
        with ThreadPoolExecutor(int(os.environ.get("WORKERS") or "6")) as ex:
            for row in list(map(one, serial)) + list(ex.map(one, par)):
                fh.write(json.dumps(row, default=str) + "\n"); fh.flush()
                print(row["decider"], row["case"], row.get("action") or row["error"], flush=True)
    print("budget:", RA.BUDGET.calls, "calls", RA.BUDGET.tokens, "tokens", RA.BUDGET.stopped or "", flush=True)


if __name__ == "__main__":
    explain() if KIND == "explain" else inject()
