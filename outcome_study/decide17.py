"""Study 17 deciders (outcome_study17a/b; PROTOCOL.md). Reads only replicate-1 incident snapshots; never reads outcomes.

Variants per case: full evidence; withheld evidence (Studies 9-16 rule: the first applicable decisive field group is
withheld and returned by its mapped tool); no-baseline (S3: the pre-release p95 and error rate removed; deterministic
deciders only). Study 17 evidence adds the previous release's state (deploy.restart_loops_pre_release,
sec.previous_release_critical_cves, sec.previous_release_policy_violation), measured before the release.

Deterministic deciders (shard 0, run 0): B1-14, B2-14 (v1.4 rules; + fetch rule), B1-15, B2-15 (v1.5), PL-B, PL (frozen
priority lists), Dominant, AlwaysRollback, AlwaysNone, BlockAnyCVE, single-domain experts with v1.4 domain rules.
LLM arms, KIND=qwen (Qwen3-8B, three runs, sharded): AAF-14, AAF-15 (rules decide, selective investigation);
B5-AD, B6-AD (LLM decides; B6 with the v1.0 policy and thinking); B6-14E-AD (full v1.4 policy + raw evidence).
LLM arms, KIND=gpt (GPT-5.6 Luna, one run): B5-AD-GPT, B6-AD-GPT, B6-14E-AD-GPT.
"-AD": the standard action definitions (revision_2026/action_definitions.py) are appended to the agent and coordinator
prompts. Resumable: completed rows are not rerun.
Usage: OUTCOME_DIR=outcome_study17a KIND=qwen|gpt|det [ARMS=...] [SHARD NSHARDS] python outcome_study/decide17.py"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("STUDY", os.environ.get("OUTCOME_DIR", "outcome_study17a"))
from agentic_experiments import agentic_runtime as AR  # noqa: E402
from agentic_experiments.hybrid import run_agentic_only  # noqa: E402
from agentic_experiments.rules_v14 import deterministic_assessment_v14 as V14, run_hybrid_v14  # noqa: E402
from agentic_experiments.rules_v15 import deterministic_assessment_v15 as V15, run_hybrid_v15  # noqa: E402
from orchestrator.decision_baselines import choose_dominant_domain_action  # noqa: E402
from outcome_study import decide as D  # noqa: E402
from outcome_study import decide_b6v14 as B6  # noqa: E402
from revision_2026 import run_llm_arms as RA  # noqa: E402
from revision_2026 import priority_list as PL  # noqa: E402
from revision_2026.action_definitions import ACTION_DEFINITIONS  # noqa: E402

HERE = ROOT / (os.environ.get("OUTCOME_DIR") or "outcome_study17a")
assert HERE.is_dir(), f"OUTCOME_DIR {HERE} does not exist"
OUT = HERE / "decisions"
KIND = os.environ.get("KIND") or "det"
LIMIT = int(os.environ.get("LIMIT") or "0")  # > 0: smoke test, written to a separate *_smoke file
PRE_FIELDS = ("p95_pre_release_ms", "error_rate_pre_release_pct")


def m(status: str, src: str) -> dict:
    return {"status": status, "source": src}


def call_failed(res: dict) -> str | None:
    """A model call inside an arm failed (the runtime then substitutes Escalate or a placeholder claim): treat the whole
    decision as an error so that it is rerun on resume, never scored (Amendment 1, item 1)."""
    outs = list(res.get("agent_outputs") or []) + [res.get("coordinator") or {}]
    bad = [o.get("_error") for o in outs if isinstance(o, dict) and o.get("_error")]
    return f"model call failed: {bad}" if bad else None


def add_previous_state(ev: dict, snap: dict) -> dict:
    pre = snap.get("pre_release") or {}
    if "restarts" not in pre:
        return ev
    ev["finops"]["replicas"] = snap["replicas"]  # Amendment 1, item 12: lets a decider foresee the cost of mitigate/scale
    ev["finops"]["_evidence"]["replicas"] = m("measured", "deployment spec")
    ev["deploy"]["restart_loops_pre_release"] = pre["restarts"]
    ev["deploy"]["_evidence"]["restart_loops_pre_release"] = m("measured", "container restart count before the release")
    ev["sec"]["previous_release_critical_cves"] = pre["critical_cves_new"]
    ev["sec"]["previous_release_policy_violation"] = bool(pre["secret_in_config"])
    ev["sec"]["_evidence"]["previous_release_critical_cves"] = m("measured", "trivy scan of the previous release's image")
    ev["sec"]["_evidence"]["previous_release_policy_violation"] = m("measured", "previous release's configuration policy check")
    return ev


def build_variants() -> list[dict]:
    out = []
    for p in sorted((HERE / "measurements" / "rep1").glob("*.json")):
        d = json.loads(p.read_text())
        case, snap = d["case"], d["snapshot"]  # resolved case (service, images) as measured
        vs = D.variants(case, snap)
        for v in vs:
            v["evidence"] = add_previous_state(v["evidence"], snap)
            v["stratum17"] = case.get("stratum")
            v["service"] = case.get("service")
        for v in vs:  # Amendment 1, item 14: opaque tool-result ids (case ids encode the stratum)
            if isinstance(v.get("tool_result"), dict):
                v["tool_result"]["id"] = "TOOL-" + opaque(v["id"])
        nb = copy.deepcopy(vs[0])
        if any(f in nb["evidence"]["sre"] for f in PRE_FIELDS):
            for f in PRE_FIELDS:
                nb["evidence"]["sre"].pop(f, None)
                nb["evidence"]["sre"]["_evidence"].pop(f, None)
            nb.update(id=case["id"] + "-NB", variant="nobaseline")
            vs.append(nb)
        out += vs
    return out


def opaque(x: str) -> str:
    import hashlib
    return hashlib.sha256(("aaf-s17:" + x).encode()).hexdigest()[:10]


def wsm_only(ev: dict, with_bonus: bool = False) -> str:
    """Amendment 15: supplementary weighted-sum comparator. Uses AAF's frozen domain severities, action components and
    weights (0.4 performance, 0.3 cost-efficiency, 0.3 risk reduction; orchestrator/utility.py, agentic_experiments/hybrid.py)
    on the same evidence. RETAINED: the eligibility filter (an action is a candidate only if its domain has a non-zero
    severity; with no active domain the only candidate is No action) - a feasibility constraint, not a priority between
    domains. REMOVED: the action-fit bonus (dominant-domain and security >= 0.20 terms encode governance priorities), the
    materiality gate's escalate branch (AAF's missing-evidence rule), the interaction policy (v1.1) and R1/R2 (v1.4). No
    investigator, retrieval or LLM. Ties: highest utility, then the fixed action order of _action_components.
    with_bonus=True adds the action-fit bonus back (diagnostic arm WSM-bonus = AAF's layer 2 alone). Weights are not
    tuned on Study 17 data."""
    from orchestrator.severity import severity_scores
    from orchestrator.utility import _action_components, _action_fit_bonus, _evidence_supported_actions, utility_score
    e = copy.deepcopy(ev)
    sev = severity_scores(e)
    comps = _action_components(e)
    order = list(comps)
    allowed = _evidence_supported_actions(sev)
    scored = []
    for a, (perf, ce, rr) in comps.items():
        if a in allowed:
            u = utility_score(perf, ce, rr, (0.4, 0.3, 0.3)) + (_action_fit_bonus(a, sev) if with_bonus else 0.0)
            scored.append((-round(u, 10), order.index(a), a))
    return min(scored)[2]


def industry_and_ablation(ev: dict) -> dict:
    """Amendment 2. Industry-default deciders: Canary (Flagger's documented builtin checks: request success rate >= 99%
    and request duration <= 500 ms, else roll back; p95 stands in for the p99 we do not measure), SecGate (admission
    policy: block a release with a critical CVE or an exposed secret; blocking restores the previous release) and
    Pipeline (SecGate, then Canary). Ablations of v1.4 on Study 17: base rules (v1.1, no R1/R2), v1.4 without R1,
    v1.4 without R2."""
    from orchestrator.severity import severity_scores
    rr = bool((ev.get("deploy") or {}).get("recent_release"))
    sre, sec = ev.get("sre") or {}, ev.get("sec") or {}
    bad_canary = rr and ((sre.get("error_rate_pct") or 0) > 1.0 or (sre.get("p95_latency_ms") or 0) > 500
                         or (sre.get("availability_pct") is not None and sre["availability_pct"] < 99))
    bad_sec = rr and ((sec.get("critical_cves") or 0) > 0 or bool(sec.get("policy_violation")))
    out = {"Canary": "Rollback to stable deployment" if bad_canary else "No action (observe)",
           "SecGate": "Block release and fix pipeline" if bad_sec else "No action (observe)"}
    out["Pipeline"] = out["SecGate"] if bad_sec else out["Canary"]
    d = V14(copy.deepcopy(ev))
    base = d.get("v11_action", d["selected_action"])
    rule = d.get("v14_rule") or ""
    out["Abl-base"] = base
    sec_material = severity_scores(copy.deepcopy(ev))["security"] > 0
    cost_only = {"Scale adjustment", "Review scaling policy", "No action (observe)"}
    out["Abl-noR1"] = ("Patch or block release" if sec_material and base in cost_only else base) if rule.startswith("R1") else d["selected_action"]
    out["Abl-noR2"] = base if rule.startswith("R2") else d["selected_action"]
    out["WSM"] = wsm_only(ev)  # Amendment 15 (supplementary)
    out["WSM-bonus"] = wsm_only(ev, with_bonus=True)
    return out


def deterministic_rows(v: dict) -> list[dict]:
    ev = v["evidence"]
    rows = {"B1-14": V14(copy.deepcopy(ev))["selected_action"], "B2-14": D.b2(v, V14),
            "B1-15": V15(copy.deepcopy(ev))["selected_action"], "B2-15": D.b2(v, V15),
            "PL-B": PL.decide(ev, True), "PL": PL.decide(ev, False),
            "Dominant": choose_dominant_domain_action(copy.deepcopy(ev))[0],
            "AlwaysRollback": "Rollback to stable deployment", "AlwaysNone": "No action (observe)"}
    anysec = (ev["sec"].get("critical_cves") or 0) > 0 or (ev["sec"].get("noncritical_cves") or 0) > 0 or bool(ev["sec"].get("policy_violation"))
    rows["BlockAnyCVE"] = "Patch or block release" if anysec else "No action (observe)"
    for name, block in D.BLOCK_OF.items():
        rows[name + "-14"] = V14({block: copy.deepcopy(ev[block])})["selected_action"]
    rows.update(industry_and_ablation(ev))
    # Amendment 4: sensitivity of v1.5's C2 to its pre-release restart threshold (frozen value 3; also 2 and 5). The frozen
    # rule is applied to evidence whose pre-release restart count is recoded to 3 if it reaches threshold t, else 0.
    pre = (ev.get("deploy") or {}).get("restart_loops_pre_release")
    for t in (2, 5):
        e2 = copy.deepcopy(ev)
        if pre is not None:
            e2["deploy"]["restart_loops_pre_release"] = 3 if pre >= t else 0
        rows[f"B1-15-C2t{t}"] = V15(e2)["selected_action"]
    # Amendment 3 (item 1): leave-one-domain-out - the v1.4 rules with one domain's evidence removed, mechanism unchanged
    for name, block in D.BLOCK_OF.items():
        rows["LODO-" + name.split("-")[1]] = V14({k: copy.deepcopy(b) for k, b in ev.items() if k != block})["selected_action"]
    return [{"decider": k, "case": v["id"], "variant": v["variant"], "run": 0, "action": str(a), "error": None} for k, a in rows.items()]


def make_runtime(gpt: bool, think: bool, coord_system: str, with_evidence: bool = False):
    """Unchanged bounded runtime; the action definitions are appended to the agent and coordinator prompts."""
    if gpt:
        base, args = RA.Runtime, ("medium" if think else "none", coord_system + ACTION_DEFINITIONS)
    else:
        from model_replication.run_qwen import QwenRuntime
        base, args = QwenRuntime, (think, coord_system + ACTION_DEFINITIONS)

    class Runtime(base):
        coord_evidence = None

        def _call(self, instructions, payload):
            if instructions == AR.AGENT_SYSTEM:
                instructions = AR.AGENT_SYSTEM + ACTION_DEFINITIONS
            elif instructions == AR.COORDINATOR_SYSTEM and with_evidence and self.coord_evidence is not None:
                payload = dict(payload, incident_evidence=self.coord_evidence)
            return super()._call(instructions, payload)
    return Runtime(*args)


def arm_fn(arm: str, gpt: bool):
    if arm.startswith("AAF") and gpt:
        raise ValueError("AAF arms run with the pre-specified Qwen3-8B investigator only")
    if arm == "AAF-14":
        from model_replication.run_qwen import QwenRuntime
        return lambda c: run_hybrid_v14(c, QwenRuntime(False))
    if arm == "AAF-15":
        from model_replication.run_qwen import QwenRuntime
        return lambda c: run_hybrid_v15(c, QwenRuntime(False))
    if arm == "B5-AD":
        return lambda c: run_agentic_only(c, make_runtime(gpt, False, AR.COORDINATOR_SYSTEM))
    if arm == "B5-ADR":  # Amendment 3 (item 3): B5-AD with reasoning on, to separate policy from reasoning budget
        return lambda c: run_agentic_only(c, make_runtime(gpt, True, AR.COORDINATOR_SYSTEM))
    if arm == "B6-AD":
        return lambda c: run_agentic_only(c, make_runtime(gpt, True, RA.COORD_B6))
    if arm == "B6-14E-AD":
        return lambda c: B6.run_b6(c, make_runtime(gpt, True, B6.COORD_B6_V14, True), True)
    raise ValueError(arm)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    shard, nshards = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARDS", "1"))
    vpath = OUT / "variants.json"
    if KIND == "det" or not vpath.exists():
        allv = build_variants()
        vpath.write_text(json.dumps(allv, indent=1, default=str))
        rows = [r for v in allv for r in deterministic_rows(v)]
        (OUT / "deterministic.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        print(f"{len(allv)} variants, {len(rows)} deterministic rows", flush=True)
        if KIND == "det":
            return
    allv = [v for v in json.loads(vpath.read_text()) if v["variant"] in ("full", "withheld")]
    gpt = KIND == "gpt"
    arms = (os.environ.get("ARMS") or ("B5-AD B5-ADR B6-AD B6-14E-AD" if gpt else "AAF-14 AAF-15 B5-AD B5-ADR B6-AD B6-14E-AD")).split()
    runs = (1,) if gpt else (1, 2, 3)
    suffix = "-GPT" if gpt else ""
    path = OUT / (("gpt_rows" if gpt else f"llm_shard_{shard:02d}") + ("_smoke" if LIMIT else "") + ".jsonl")
    done = set()
    if path.exists():
        done = {(r["decider"], r["case"], r["run"]) for r in map(json.loads, path.read_text().splitlines()) if r.get("error") is None}
    jobs = [(arm, v, run) for v in allv for arm in arms for run in runs]
    random.Random(17).shuffle(jobs)
    jobs = [j for j in (jobs if gpt else jobs[shard::nshards]) if (j[0] + suffix, j[1]["id"], j[2]) not in done]
    if LIMIT:
        jobs = jobs[:LIMIT]
    print(f"{HERE.name} {KIND}: {len(jobs)} jobs", flush=True)
    fns = {a: arm_fn(a, gpt) for a in arms}

    def one(job):
        arm, v, run = job
        name = arm + suffix
        try:
            if gpt and RA.BUDGET.stopped:
                raise RuntimeError(f"budget stop: {RA.BUDGET.stopped}")
            res = fns[arm](v)
            if gpt and RA.BUDGET.stopped:
                raise RuntimeError(f"budget stop during case: {RA.BUDGET.stopped}")
            failed = call_failed(res)
            if failed:
                raise RuntimeError(failed)
            return {"decider": name, "case": v["id"], "variant": v["variant"], "run": run, "action": res["selected_action"],
                    **RA.slim(res), "trigger": (res.get("trigger") or {}).get("reasons"),
                    "model": RA.MODEL if gpt else os.environ.get("QWEN_MODEL", "qwen3:8b"), "error": None}
        except Exception as exc:
            return {"decider": name, "case": v["id"], "variant": v["variant"], "run": run, "action": None,
                    "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    with path.open("a") as fh:
        if gpt:
            RA.Runtime("none")._call("Reply with a JSON object {\"ok\": true}.", {"ping": 1})
            serial = [j for j in jobs if j[0].startswith("AAF")]
            par = [j for j in jobs if not j[0].startswith("AAF")]
            with ThreadPoolExecutor(int(os.environ.get("WORKERS") or "6")) as ex:
                for row in list(map(one, serial)) + list(ex.map(one, par)):
                    fh.write(json.dumps(row, default=str) + "\n"); fh.flush()
                    print(row["decider"], row["case"], row["action"] or row["error"], flush=True)
            (OUT / f"gpt_budget_{os.environ.get('GITHUB_RUN_ID', 'local')}.json").write_text(json.dumps(
                {"calls": RA.BUDGET.calls, "tokens": RA.BUDGET.tokens, "stopped": RA.BUDGET.stopped, "model": RA.MODEL}, indent=1))
        else:
            for job in jobs:
                row = one(job)
                fh.write(json.dumps(row, default=str) + "\n"); fh.flush()
                print(row["decider"], row["case"], row["run"], row["action"] or row["error"], flush=True)


if __name__ == "__main__":
    main()
