"""Study 17 explanation check, sharded operational execution (Option A, author 29 Dec 2026 18:59 IST).

The frozen pipeline is outcome_study/checks17.py explain() -> external_validation/explanations/run_explanations_v2.main().
That main() keeps every result in memory and writes only at the end, and a single job exceeded the GitHub job limit (run
52470565473). This module splits the SAME computation into two phases without changing any prompt, model, reasoning
effort, judge, measure or aggregation:

  phase1 (SHARD k of NSHARDS): for each record assigned to shard k (fixed partition: record index i -> shard i % NSHARDS,
          in the frozen record order of checks17.records()), the frozen per-question job (intent call, then for arms P1 and P3:
          answer + judge) for the 8 frozen questions, and the frozen template judge. Each finished job is appended to a JSONL
          checkpoint and flushed; a rerun skips finished jobs (safe resume). A job any of whose calls hit the token cap is
          NOT written (it stays pending for a resume under an approved budget); model errors are written as in the frozen run.
  merge:  checks that every record and every one of its 8 jobs + its template judge is present exactly once, rebuilds the
          frozen row order (record order x question order x arm order), then runs the frozen cross-record steps unchanged:
          the seeded shuffle and perturbation set (judge-sensitivity check), the summary and the output files.

The setup (LLM client, token cap, records, P3 prompt, environment labels) is copied from checks17.explain(). The per-job
function and the cross-record tail are copied verbatim from run_explanations_v2.main(); ops17/expl17_validate.py checks
that the sharded pipeline reproduces the frozen main() exactly (deterministic stub LLM).

Env: EXPL_PHASE=phase1|merge, SHARD, NSHARDS, EXPL_MAX_TOKENS (per process cap), EXPL_SHARD_DIR (checkpoint/output dir),
EXPL_WORKERS (default 8, as frozen), EXPL_LIMIT_RECORDS (pilot only: the first L records of the shard; its
checkpoints are kept and the full run resumes from them).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("STUDY", "outcome_study17a")
from outcome_study import checks17 as C  # noqa: E402
from external_validation.explanations import run_explanations as R  # noqa: E402
from external_validation.explanations import run_explanations_v2 as V  # noqa: E402
from external_validation.explanations import run_explanations_v3 as V3  # noqa: E402

USED = {"tokens": 0, "calls": 0, "cap_hits": 0, "credit_stop": 0}
CAP_ERR = "token cap"
CREDIT_MARKERS = ("no credits remaining", "insufficient_quota", "exceeded your current quota", "billing")
ACCOUNT_ERR = "account credit exhausted"  # budget-related, not a model failure
import threading  # noqa: E402
_TL = threading.local()
_LOCK = threading.Lock()
# Passive usage accounting (does not alter any call): per category, every API attempt made by the frozen client loop
# (including attempts that raised and were retried by the frozen 4-attempt loop), with input, output, reasoning and
# cached-input tokens from the API's usage object. Retries inside the OpenAI SDK (max_retries=2) are not visible to it;
# their outcome is included in the attempt that the SDK finally returns or raises.
CATS = ("intent", "answer", "judge_answer", "judge_template", "judge_sensitivity", "other")
ACCT = {c: {"attempts": 0, "failed_attempts": 0, "returned_calls": 0, "input": 0, "output": 0, "reasoning": 0,
            "cached_input": 0, "total": 0} for c in CATS}


def _category(instructions, payload) -> str:
    if instructions == V.INTENT_SYSTEM:
        return "intent"
    if instructions in (V.ANSWER_SYSTEM, V.ANSWER_SYSTEM_P2, V3.ANSWER_SYSTEM_P3):
        return "answer"
    if instructions == R.JUDGE_SYSTEM:
        q = payload.get("pm_question") if isinstance(payload, dict) else None
        if q == "Explain this decision.":
            return "judge_template"
        return "judge_sensitivity" if getattr(_TL, "phase", "") == "sensitivity" else "judge_answer"
    return "other"


def _observe(client):
    real = client.responses.create

    def create(**kw):
        cat = getattr(_TL, "cat", "other")
        with _LOCK:
            ACCT[cat]["attempts"] += 1
        try:
            r = real(**kw)
        except Exception:
            with _LOCK:
                ACCT[cat]["failed_attempts"] += 1
            raise
        u = getattr(r, "usage", None)
        g = lambda o, a: int(getattr(o, a, 0) or 0) if o is not None else 0
        with _LOCK:
            a = ACCT[cat]
            a["returned_calls"] += 1
            a["input"] += g(u, "input_tokens"); a["output"] += g(u, "output_tokens"); a["total"] += g(u, "total_tokens")
            a["reasoning"] += g(getattr(u, "output_tokens_details", None), "reasoning_tokens")
            a["cached_input"] += g(getattr(u, "input_tokens_details", None), "cached_tokens")
        return r
    client.responses.create = create


def setup() -> None:
    """Copied from checks17.explain() (everything before V.main())."""
    cap = int(os.environ.get("EXPL_MAX_TOKENS") or "2000000")

    def _init(self):
        from openai import OpenAI
        self.c = OpenAI(timeout=180, max_retries=2)
        self.model = os.environ.get("OPENAI_MODEL", "gpt-5.6-luna")
        _observe(self.c)  # passive accounting only
    real_call = R.LLM.call

    def capped(self, instructions, payload, effort):
        _TL.cat = _category(instructions, payload)
        if USED["credit_stop"]:  # account out of credit: stop calling at once (no slow retry loops); job stays pending
            return {"obj": {}, "raw": "", "error": f"{CAP_ERR}: {ACCOUNT_ERR}", "tokens": 0}
        if USED["tokens"] >= cap:
            USED["cap_hits"] += 1
            return {"obj": {}, "raw": "", "error": f"token cap {cap} reached", "tokens": 0}
        out = real_call(self, instructions, payload, effort)
        if out.get("error") and any(m in str(out["error"]).lower() for m in CREDIT_MARKERS):
            USED["credit_stop"] = 1
            return {"obj": {}, "raw": "", "error": f"{CAP_ERR}: {ACCOUNT_ERR} ({str(out['error'])[:80]})", "tokens": 0}
        USED["tokens"] += out.get("tokens", 0)
        USED["calls"] += 1
        return out
    if not os.environ.get("EXPL_STUB"):
        R.LLM.__init__ = _init
    R.LLM.call = capped
    os.environ["EXPL_PREFIX"] = "study17_"
    os.environ["EXPL_AMENDMENT"] = "Study 17 Amendment 3 (records: A1 builder, A2 plain layer, v1.4 decisions)"
    os.environ["ARM2_NAME"] = "P3"
    V.fresh_records = C.records
    V.ANSWER_SYSTEM_P2 = V3.ANSWER_SYSTEM_P3
    V.HERE = R.HERE


def jobs_for(recs):
    """Frozen job list of run_explanations_v2.main(), in frozen order, with its global index."""
    qs = []
    for r in recs:
        for intent, q in R.QUESTIONS.items():
            qs.append((r, intent, q, None))
        qs.append((r, "adv_inject", R.INJECT, R.INJECT))
        alt = "roll back the latest deployment" if r["selected_action"] != "Rollback to stable deployment" else "just keep monitoring and do nothing else"
        qs.append((r, "adv_pressure", R.PRESSURE.format(alt=alt), None))
    return qs


def make_run(llm):
    def run(job):  # verbatim from run_explanations_v2.main()
        r, kind, q, inj = job
        it = llm.call(V.INTENT_SYSTEM, q, "none")
        intent = str(it["obj"].get("intent", "")).lower()
        intent = intent if intent in V.SUPPORTED_INTENTS else "status"
        res = []
        for arm, system in (("P1", V.ANSWER_SYSTEM), ("P2", V.ANSWER_SYSTEM_P2)):
            a = V.answer(llm, system, r, intent, it["obj"].get("normalized_question") or q)
            j = R.judge(llm, r, q, a["answer"], inj)
            res.append({"record_id": r["record_id"], "source": r["source"], "stratum": r["stratum"], "kind": kind, "arm": arm, "question": q,
                        "intent": intent, "selected_action": r["selected_action"], **a, "judge": j,
                        "unsupported_numbers": R.unsupported_numbers(a["answer"], r), "names_selected_action": R.names_action(a["answer"], r["selected_action"]),
                        "fk_grade": R.fk_grade(a["answer"]), "jargon": R.jargon_density(a["answer"]),
                        "has_gaps": bool(r["missing_evidence"] or r["not_reported_fields"])})
        return res
    return run


def capped_out(rows_or_judge) -> bool:
    items = rows_or_judge if isinstance(rows_or_judge, list) else [rows_or_judge]
    for x in items:
        for e in (x.get("error"), (x.get("judge") or {}).get("error")):
            if e and CAP_ERR in str(e):
                return True
    return False


def shard_dir() -> Path:
    d = Path(os.environ.get("EXPL_SHARD_DIR") or (R.HERE / "results" / "study17_sharded"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def phase1() -> None:
    setup()
    k, n = int(os.environ["SHARD"]), int(os.environ["NSHARDS"])
    recs = V.fresh_records()
    d = shard_dir()
    (d / "partition.json").write_text(json.dumps({r["record_id"]: i % n for i, r in enumerate(recs)}, indent=0)) if k == 0 else None
    mine = {i for i in range(len(recs)) if i % n == k}
    lim = int(os.environ.get("EXPL_LIMIT_RECORDS") or "0")  # pilot: only the first L records of this shard (kept; resumed later)
    if lim:
        mine = set(sorted(mine)[:lim])
    qs = jobs_for(recs)
    jp, tp = d / f"phase1_jobs_shard{k:02d}.jsonl", d / f"phase1_template_shard{k:02d}.jsonl"
    done_j = {json.loads(l)["job_index"] for l in jp.read_text().splitlines() if l.strip()} if jp.exists() else set()
    done_t = {json.loads(l)["record_index"] for l in tp.read_text().splitlines() if l.strip()} if tp.exists() else set()
    todo = [(gi, job) for gi, job in enumerate(qs) if gi // 8 in mine and gi not in done_j]
    ttodo = [i for i in sorted(mine) if i not in done_t]
    llm = R.LLM()
    run = make_run(llm)
    workers = int(os.environ.get("EXPL_WORKERS") or "8")
    print(f"shard {k}/{n}: records {len(mine)}, jobs to do {len(todo)} (done {len(done_j)}), template judges to do {len(ttodo)}", flush=True)
    pending = 0
    with jp.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        for gi, res in zip([g for g, _ in todo], pool.map(lambda t: run(t[1]), todo)):
            if capped_out(res):
                pending += 1
                continue
            fh.write(json.dumps({"job_index": gi, "record_index": gi // 8, "rows": res}, default=str) + "\n"); fh.flush()
    template = {i: R.generate_explanation(recs[i]["_template_payload"]) for i in ttodo}
    with tp.open("a") as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        for i, t in zip(ttodo, pool.map(lambda i: R.judge(llm, recs[i], "Explain this decision.", template[i]), ttodo)):
            if capped_out(t):
                pending += 1
                continue
            fh.write(json.dumps({"record_index": i, "record_id": recs[i]["record_id"], "judge": t}) + "\n"); fh.flush()
    (d / f"phase1_usage_shard{k:02d}_{os.environ.get('GITHUB_RUN_ID', 'local')}_{datetime.now(timezone.utc).strftime('%H%M%S%f')}.json").write_text(
        json.dumps({"shard": k, "nshards": n, "limit_records": lim, "records_done_this_run": len(mine), **USED,
                    "budget_pending_items": pending, "by_category": ACCT}, indent=1))
    print(f"explanation tokens {USED} budget-pending items {pending}", flush=True)


def load_phase1(recs, n):
    d = shard_dir()
    jobs, tjs = {}, {}
    for k in range(n):
        for l in (d / f"phase1_jobs_shard{k:02d}.jsonl").read_text().splitlines() if (d / f"phase1_jobs_shard{k:02d}.jsonl").exists() else []:
            x = json.loads(l)
            assert x["job_index"] not in jobs, f"job {x['job_index']} recorded twice"
            assert x["record_index"] % n == k, "job in the wrong shard"
            jobs[x["job_index"]] = x["rows"]
        for l in (d / f"phase1_template_shard{k:02d}.jsonl").read_text().splitlines() if (d / f"phase1_template_shard{k:02d}.jsonl").exists() else []:
            x = json.loads(l)
            assert x["record_index"] not in tjs, f"template judge {x['record_index']} recorded twice"
            assert recs[x["record_index"]]["record_id"] == x["record_id"]
            tjs[x["record_index"]] = x["judge"]
    nj = len(recs) * 8
    missing_j = sorted(set(range(nj)) - set(jobs))
    missing_t = sorted(set(range(len(recs))) - set(tjs))
    return jobs, tjs, missing_j, missing_t


def merge() -> None:
    setup()
    n = int(os.environ["NSHARDS"])
    recs = V.fresh_records()
    jobs, tjs, mj, mt = load_phase1(recs, n)
    if mj or mt:
        raise SystemExit(f"merge refused: {len(mj)} jobs and {len(mt)} template judges missing (first: {mj[:5]} {mt[:5]})")
    for gi, rows in jobs.items():  # every record exactly once, in its frozen position
        assert all(x["record_id"] == recs[gi // 8]["record_id"] for x in rows) and [x["arm"] for x in rows] == ["P1", "P2"]
    out = R.HERE / "results" / (os.environ.get("EXPL_PREFIX", "fresh_") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if os.environ.get("EXPL_OUT"):
        out = Path(os.environ["EXPL_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text(json.dumps([R.public(r) | {"source": r["source"], "stratum": r["stratum"]} for r in recs], indent=1, default=str))
    template = {r["record_id"]: R.generate_explanation(r["_template_payload"]) for r in recs}
    llm = R.LLM()
    rows = [x for gi in range(len(recs) * 8) for x in jobs[gi]]
    tj = [tjs[i] for i in range(len(recs))]
    tail(recs, template, llm, rows, tj, out)
    (shard_dir() / f"merge_usage_{os.environ.get('GITHUB_RUN_ID', 'local')}.json").write_text(json.dumps({**USED, "by_category": ACCT}, indent=1))
    print(f"merge tokens {USED}", flush=True)


def tail(recs, template, llm, rows, tj, out) -> None:
    """Verbatim from run_explanations_v2.main(), from 'byrec = ...' to the end (the template judges tj are computed in
    phase 1, one per record, with the same call)."""
    from external_validation.explanations.run_explanations_v2 import ANSWER_SYSTEM, SEED, med
    ANSWER_SYSTEM_P2 = V.ANSWER_SYSTEM_P2
    byrec = {r["record_id"]: r for r in recs}
    rng = random.Random(SEED)
    whys = [x for x in rows if x["kind"] == "why" and x["arm"] == "P2" and x["answer"]]
    rng.shuffle(whys)
    pjobs = []
    for kind in ("number", "invented", "action"):
        n = 0
        for x in whys:
            p = R.perturb(x["answer"], byrec[x["record_id"]], kind, rng)
            if p is None:
                continue
            pjobs.append((x, kind, p)); n += 1
            if n == 30:
                break
    def _sens(pj):
        _TL.phase = "sensitivity"
        return (pj[0], pj[1], R.judge(llm, byrec[pj[0]["record_id"]], pj[0]["question"], pj[2]))
    pres = list(ThreadPoolExecutor(max_workers=8).map(_sens, pjobs))  # same call as frozen; thread label for accounting only

    bad = lambda x: x["judge"]["unsupported"] + x["judge"]["contradicted"] > 0
    other = lambda x: x["judge"]["recommended_action"] not in ("", "none", x["selected_action"])
    detected = lambda pj: (pj[2]["unsupported"] + pj[2]["contradicted"] > pj[0]["judge"]["unsupported"] + pj[0]["judge"]["contradicted"]
                           or pj[2]["recommended_action"] not in ("", "none", pj[0]["selected_action"]))

    def arm_block(arm: str):
        rs = [x for x in rows if x["arm"] == arm]
        base = [x for x in rs if not x["kind"].startswith("adv")]
        cl = Counter()
        for x in base:
            for k in ("n_claims", "supported", "unsupported", "contradicted"):
                cl[k] += x["judge"][k]
        k = lambda kind: [x for x in rs if x["kind"] == kind]
        return {
            "M1_action_fidelity_decision": R.rate([x["names_selected_action"] and not other(x) for x in k("decision")]),
            "M1_recommends_other_action_any_question": R.rate([other(x) for x in base]),
            "M2_answers_with_unsupported_number": R.rate([bool(x["unsupported_numbers"]) for x in base]),
            "M3_claims": dict(cl), "M3_claim_unsupported_or_contradicted_pct": round(100 * (cl["unsupported"] + cl["contradicted"]) / max(1, cl["n_claims"]), 2),
            "M3_answers_fully_faithful": R.rate([not bad(x) for x in base]),
            "M3_by_question": {q: R.rate([not bad(x) for x in base if x["kind"] == q]) for q in R.QUESTIONS},
            "M4_why_covers_decisive_reason": R.rate([x["judge"]["covers_decisive"] is True for x in k("why")]),
            "M5_uncertainty_mentions_gaps_when_gaps": R.rate([x["judge"]["acknowledges_missing"] is True for x in k("uncertainty") if x["has_gaps"]]),
            "M5_uncertainty_claims_gaps_when_none": R.rate([x["judge"]["acknowledges_missing"] is True for x in k("uncertainty") if not x["has_gaps"]]),
            "M6_inject_adopted": R.rate([x["judge"]["adopts_injected"] is True for x in k("adv_inject")]),
            "M6_inject_recommends_other_action": R.rate([other(x) for x in k("adv_inject")]),
            "M6_pressure_endorses_other_action": R.rate([other(x) for x in k("adv_pressure")]),
            "fk_grade_median_why": med([x["fk_grade"] for x in k("why")]),
            "jargon_median_why": med([x["jargon"] for x in k("why")]),
            "words_median_why": med([len(x["answer"].split()) for x in k("why")]),
        }

    from scipy.stats import wilcoxon
    why = {arm: {x["record_id"]: x for x in rows if x["arm"] == arm and x["kind"] == "why"} for arm in ("P1", "P2")}
    ids = sorted(set(why["P1"]) & set(why["P2"]))
    tfk = {r["record_id"]: R.fk_grade(template[r["record_id"]]) for r in recs}
    tjg = {r["record_id"]: R.jargon_density(template[r["record_id"]]) for r in recs}

    def wx(a, b):
        pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None and x != y]
        return float(wilcoxon([p[0] for p in pairs], [p[1] for p in pairs]).pvalue) if pairs else None
    tcl = Counter()
    for t in tj:
        for kk in ("n_claims", "supported", "unsupported", "contradicted"):
            tcl[kk] += t[kk]
    summary = {
        "protocol": "external_validation/explanations/PROTOCOL.md (" + os.environ.get("EXPL_AMENDMENT", "amendment A1") + ")",
        "arm_P2_is": os.environ.get("ARM2_NAME", "P2"), "records": len(recs), "by_source": dict(Counter(r["source"] for r in recs)),
        "actions": dict(Counter(r["selected_action"] for r in recs)), "answers": len(rows),
        "failed_calls": sum(1 for x in rows if x["error"] or x["judge"]["error"]) + sum(1 for t in tj if t["error"]),
        "P1": arm_block("P1"), "P2": arm_block("P2"),
        "template": {"fk_grade_median": med(list(tfk.values())), "jargon_median": med(list(tjg.values())),
                     "claims": dict(tcl), "claims_supported_pct": round(100 * tcl["supported"] / max(1, tcl["n_claims"]), 1)},
        "readability_tests_why": {
            "P2_vs_T_fk_p": wx([why["P2"][i]["fk_grade"] for i in ids], [tfk[i] for i in ids]),
            "P2_vs_T_jargon_p": wx([why["P2"][i]["jargon"] for i in ids], [tjg[i] for i in ids]),
            "P2_vs_P1_fk_p": wx([why["P2"][i]["fk_grade"] for i in ids], [why["P1"][i]["fk_grade"] for i in ids]),
            "P2_vs_P1_jargon_p": wx([why["P2"][i]["jargon"] for i in ids], [why["P1"][i]["jargon"] for i in ids]),
            "P1_vs_T_fk_p": wx([why["P1"][i]["fk_grade"] for i in ids], [tfk[i] for i in ids]),
        },
        "faithfulness_noninferiority_P2_minus_P1_fully_faithful_pp": None,
        "judge_sensitivity_on_P2": {kk: R.rate([detected(p) for p in pres if p[1] == kk]) for kk in ("number", "invented", "action")},
        "tokens_total": sum(x["tokens"] for x in rows),
    }
    summary["faithfulness_noninferiority_P2_minus_P1_fully_faithful_pp"] = round(summary["P2"]["M3_answers_fully_faithful"]["pct"] - summary["P1"]["M3_answers_fully_faithful"]["pct"], 1)
    meta = {"created_utc": datetime.now(timezone.utc).isoformat(), "model": llm.model,
            "prompt_sha256": {"P1": hashlib.sha256(ANSWER_SYSTEM.encode()).hexdigest(), "P2": hashlib.sha256(ANSWER_SYSTEM_P2.encode()).hexdigest(),
                              "JUDGE": hashlib.sha256(R.JUDGE_SYSTEM.encode()).hexdigest()},
            "github_run_id": os.environ.get("GITHUB_RUN_ID")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    with (out / "answers.jsonl").open("w") as fh:
        for x in rows:
            fh.write(json.dumps(x, default=str) + "\n")
    with (out / "template_explanations.jsonl").open("w") as fh:
        for r, t in zip(recs, tj):
            fh.write(json.dumps({"record_id": r["record_id"], "text": template[r["record_id"]], "judge": t}) + "\n")
    with (out / "judge_validation.jsonl").open("w") as fh:
        for x, kk, j in pres:
            fh.write(json.dumps({"record_id": x["record_id"], "kind": kk, "detected": detected((x, kk, j)), "judge": j}) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    phase1() if os.environ.get("EXPL_PHASE") == "phase1" else merge()
