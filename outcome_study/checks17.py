"""Implementation checks rerun on Study 17 decisions (outcome_study17a/PROTOCOL.md, section "Implementation checks").

KIND=explain  The explanation study (external_validation/explanations/PROTOCOL.md: unchanged questions, PM language layer,
              judge, measures and analysis code) on decision records built from Study 17's full-evidence variants and rule
              set v1.4's decisions (one record per case, 80). The record builder of that study describes the v1.0 decision
              path; for Study 17 the selected action is v1.4's and, when R1 or R2 changed the action, the decisive reason
              names that rule. GPT-5.6 Luna, as in the original study. Output: external_validation/explanations/results/study17_<time>/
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


def records() -> list[dict]:
    from external_validation.explanations import run_explanations as R
    recs = []
    for v in full_variants():
        ev = copy.deepcopy(v["evidence"])
        _, extra, det = R.decision_path(copy.deepcopy(ev), None, True)
        d14 = V14(copy.deepcopy(ev))
        sel = d14["selected_action"]
        if d14.get("v14_rule"):
            extra["decisive_reason"] = R1R2[d14["v14_rule"]]
            extra["decision_path"]["priority_rule_applied"] = d14["v14_rule"]
        recs.append({"record_id": f"{v['study17']}:{v['id']}", "source": "study17", "stratum": v.get("stratum17") or "S?",
                     "selected_action": sel, **extra, "evidence": R.evidence_items(ev), "missing_evidence": missing_fields(ev),
                     "_template_payload": {"incident_id": v["id"], "agents": det["agents"], "consensus_score": det["consensus"],
                                           "rar_triggered": False, "recommended_action": sel,
                                           "utility_score": (extra["decision_path"]["top_candidates"] or [{"utility": 0}])[0]["utility"]}})
    return recs


def explain() -> None:
    from datetime import datetime, timezone
    from external_validation.explanations import run_explanations as R
    R.structured_records = records
    R.rcaeval_records = lambda: []
    stamp = "study17_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    real_dt = R.datetime

    class _DT:  # route the study's output folder to results/study17_<time>
        @staticmethod
        def now(tz=None):
            class _N:
                def strftime(self, fmt):
                    return stamp
            return _N()
    R.datetime = _DT
    try:
        sys.argv = [sys.argv[0]] + (["--mock"] if os.environ.get("MOCK") else [])
        R.main()
    finally:
        R.datetime = real_dt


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
