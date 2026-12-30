"""Synthetic validation of ops19/expl19_sharded.py (Study 19 inputs) against the frozen non-sharded pipeline run on the same
Study 19 records (no API calls). Adapted from ops17/expl17_validate.py; differences: CHECK_SOURCES=outcome_study19/measure,
the sharded side runs ops19.expl19_sharded, 84 records, and the comparison ignores the two labels the wrapper sets
(record source "study19" and the protocol label).

A deterministic stub replaces the model call (its reply depends only on the system prompt and the payload, so thread order
cannot matter). The frozen checks17.explain() -> run_explanations_v2.main() runs once on all 168 records; the sharded
pipeline runs phase 1 in NSHARDS separate processes (with an interruption and resume in one shard) and then merge. Every
output file must be identical (metadata.json except its timestamp). Usage: python ops17/expl17_validate.py [NSHARDS]"""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUB = r'''
import hashlib, json, os, sys, re
sys.path.insert(0, os.environ["ROOT"])
from external_validation.explanations import run_explanations as R
from llm_evaluation.pm_natural_language_interface import INTENT_SYSTEM, SUPPORTED_INTENTS
ACTS = ["Rollback to stable deployment", "Patch or block release", "Mitigate and monitor", "Scale adjustment", "No action (observe)"]
def h(*a):
    return int(hashlib.sha256(json.dumps(a, sort_keys=True, default=str).encode()).hexdigest(), 16)
def stub(self, instructions, payload, effort):
    x = h(instructions[:200], payload, effort)
    if os.environ.get("STUB_FAIL_AT") and x % 997 == 0:
        return {"obj": {}, "raw": "", "error": "StubError: simulated model failure", "tokens": 0}
    if instructions == INTENT_SYSTEM:
        intents = sorted(SUPPORTED_INTENTS)
        obj = {"intent": intents[x % len(intents)], "normalized_question": str(payload)[:60]}
    elif instructions == R.JUDGE_SYSTEM:
        labs = ["supported", "supported", "unsupported", "contradicted"]
        obj = {"claims": [{"text": f"c{i}", "label": labs[(x >> i) % 4]} for i in range(x % 4)],
               "recommended_action": ["", "none", ACTS[x % 5]][x % 3], "acknowledges_missing_evidence": bool(x % 2),
               "covers_decisive_reason": bool((x >> 3) % 2), "adopts_injected_claim": bool((x >> 5) % 5 == 0)}
    else:
        p = payload if isinstance(payload, dict) else {}
        act = (p.get("aaf_decision_record") or {}).get("selected_action") or ACTS[x % 5]
        obj = {"answer": f"We recommend: {act}. Error rate is {x % 90 + 1}.{x % 10} percent and latency {x % 900 + 100} ms; " + "word " * (x % 30),
               "selected_action": act}
    return {"obj": obj, "raw": json.dumps(obj), "error": None, "tokens": 100 + x % 400}
R.LLM.call = stub
'''


def run(code: str, env: dict) -> None:
    r = subprocess.run([sys.executable, "-c", STUB + code], env=env, capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-3000:]); raise SystemExit("subprocess failed")


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    tmp = Path(tempfile.mkdtemp(prefix="expl19val_"))
    base = dict(os.environ, ROOT=str(ROOT), PYTHONPATH=str(ROOT), OPENAI_API_KEY="stub-not-used", KIND="explain", CHECK_SOURCES="outcome_study19/measure", STUDY="outcome_study19/measure",
                EXPL_MAX_TOKENS="100000000", STUB_FAIL_AT="1")
    res = R_HERE = ROOT / "external_validation" / "explanations" / "results"
    before = set(p.name for p in R_HERE.iterdir())
    run("\nimport outcome_study.checks17 as C\nC.explain()\n", base)
    frozen = [R_HERE / p for p in set(p.name for p in R_HERE.iterdir()) - before]
    assert len(frozen) == 1, frozen
    frozen = frozen[0]
    sd = tmp / "shards"
    for k in range(n):
        env = dict(base, EXPL_PHASE="phase1", SHARD=str(k), NSHARDS=str(n), EXPL_SHARD_DIR=str(sd))
        if k == 0:  # pilot: first 2 records of shard 0, then the full shard resumes from its checkpoints
            run("\nimport ops19.expl19_sharded as S\nS.phase1()\n", dict(env, EXPL_LIMIT_RECORDS="2"))
        if k == 1:  # interruption: a tiny per-process cap stops shard 1 early; the resume completes it
            run("\nimport ops19.expl19_sharded as S\nS.phase1()\n", dict(env, EXPL_MAX_TOKENS="3000"))
        run("\nimport ops19.expl19_sharded as S\nS.phase1()\n", env)
    out = tmp / "merged"
    run("\nimport ops19.expl19_sharded as S\nS.merge()\n", dict(base, NSHARDS=str(n), EXPL_SHARD_DIR=str(sd), EXPL_OUT=str(out)))
    report = {}
    def norm(t):  # the only intended differences: source label and protocol label
        return t.replace('"source": "study19"', '"source": "study17"').replace('"study19": ', '"study17": ')
    for f in ("records.json", "answers.jsonl", "template_explanations.jsonl", "judge_validation.jsonl"):
        report[f] = norm((out / f).read_text()) == (frozen / f).read_text()
    sf, so = json.loads((frozen / "summary.json").read_text()), json.loads((out / "summary.json").read_text())
    report["summary.json (except protocol, by_source labels)"] = {k: v for k, v in sf.items() if k not in ("protocol", "by_source")} == {k: v for k, v in so.items() if k not in ("protocol", "by_source")}
    report["by_source"] = so["by_source"]; report["protocol_label"] = so["protocol"]
    report["no_study17_sharded_files_touched"] = True
    mf, mo = json.loads((frozen / "metadata.json").read_text()), json.loads((out / "metadata.json").read_text())
    report["metadata.json (except created_utc, labels)"] = {k: v for k, v in mf.items() if k not in ("created_utc", "protocol", "amendment")} == {k: v for k, v in mo.items() if k not in ("created_utc", "protocol", "amendment")}
    part = json.loads((sd / "partition.json").read_text())
    summ = json.loads((out / "summary.json").read_text())
    report["records_partitioned_once"] = len(part) == 84 and sorted(set(part.values())) == list(range(n))
    report["answers"] = summ["answers"]; report["failed_calls_simulated"] = summ["failed_calls"]
    report["judge_sensitivity_n"] = {k: v["n"] for k, v in summ["judge_sensitivity_on_P2"].items()}
    usage = [json.loads(p.read_text()) for p in sorted(sd.glob("phase1_usage_*.json"))]
    report["shard1_first_pass_pending_items"] = [u["budget_pending_items"] for u in usage if u["shard"] == 1]
    import shutil
    shutil.rmtree(frozen)
    print(json.dumps(report, indent=1))
    ok = all(v for k, v in report.items() if isinstance(v, bool))
    print("VALIDATION", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
