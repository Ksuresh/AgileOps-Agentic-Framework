"""Study 17 GPT JSONDecodeError diagnostic (author-approved 29 Dec 2026, 10:11 IST). OPERATIONAL DIAGNOSTIC, not an
experiment.

Re-issues the frozen GPT arms' calls for a few previously failed decisions and records the RAW model replies around the
frozen parser, so the cause of unparsable replies can be seen. Nothing experimental is modified: prompts, model,
reasoning settings, runtime and parser (agentic_runtime._json_obj) are the frozen ones. The parser is wrapped only to
copy the raw text before calling it unchanged; its result or exception is passed through as before.

Decisions produced here are DISCARDED: never written to gpt_rows.jsonl, never scored, never compared with the oracle.
Output: ops17/diagnostics/json_diag_<run>.jsonl (raw replies of every call with parse status) and a summary file.
Budget: MAX_CALLS / MAX_TOKENS read by revision_2026/run_llm_arms (set explicitly by the workflow).
DIAG_MOCK=1 replaces the OpenAI client with a stub for validation (no API)."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STUDY = os.environ.get("STUDY") or "outcome_study17a"
os.environ["OUTCOME_DIR"] = STUDY
os.environ.setdefault("KIND", "gpt")
N = int(os.environ.get("N_DECISIONS") or "8")
ARMS = (os.environ.get("DIAG_ARMS") or "B6-AD B5-ADR").split()
RUN = os.environ.get("GITHUB_RUN_ID", "local")
OUT = ROOT / "ops17" / "diagnostics"

if os.environ.get("DIAG_MOCK"):
    import openai

    class _R:
        def __init__(self, t):
            self.output_text = t
            self.usage = type("U", (), {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100})()

    class _Client:
        n = 0

        def __init__(self, *a, **k):
            self.responses = self

        def create(self, **kw):
            _Client.n += 1
            if _Client.n % 4 == 0:
                return _R('{"agent_type": "SRE", "claim": "x"} {"note": "second object"}')
            return _R('{"agent_type": "SRE", "claim": "x", "confidence": 0.5, "evidence_ids": [], "proposed_action": "No action (observe)", '
                      '"uncertainty": 0.5, "needs_more_evidence": false, "requested_tools": [], "rationale_summary": "x", '
                      '"selected_action": "No action (observe)", "supporting_agents": []}')
    openai.OpenAI = _Client

from agentic_experiments import agentic_runtime as AR  # noqa: E402
from outcome_study import decide17 as D  # noqa: E402
from revision_2026 import run_llm_arms as RA  # noqa: E402

LOG: list[dict] = []
CUR = {"arm": None, "case": None}
_orig = AR._json_obj


def _wrapped(text):
    rec = {"arm": CUR["arm"], "case": CUR["case"], "raw": (text or "")[:6000], "raw_len": len(text or "")}
    try:
        out = _orig(text)
        rec["parse"] = "ok"
        return out
    except Exception as exc:
        rec["parse"], rec["exception"] = "failed", f"{type(exc).__name__}: {str(exc)[:160]}"
        raise
    finally:
        LOG.append(rec)


AR._json_obj = _wrapped  # the frozen parser is still the one that decides; only a copy of its input is kept


def failed_keys() -> list[tuple[str, str]]:
    rows = [json.loads(l) for l in (ROOT / STUDY / "decisions" / "gpt_rows.jsonl").read_text().splitlines() if l.strip()]
    done = {(r["decider"], r["case"]) for r in rows if r.get("error") is None}
    failed = sorted({(r["decider"], r["case"]) for r in rows if r.get("error") and (r["decider"], r["case"]) not in done})
    picks = []
    per = max(1, N // len(ARMS))
    for arm in ARMS:
        picks += [k for k in failed if k[0] == f"{arm}-GPT"][:per]
    return picks


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variants = {v["id"]: v for v in json.loads((ROOT / STUDY / "decisions" / "variants.json").read_text())}
    picks = failed_keys()
    print("diagnostic decisions:", picks, flush=True)
    for name, case in picks:
        arm = name[:-4]
        CUR.update(arm=name, case=case)
        try:
            D.arm_fn(arm, True)(variants[case])  # result discarded
        except Exception as exc:
            LOG.append({"arm": name, "case": case, "decision_exception": f"{type(exc).__name__}: {str(exc)[:160]}"})
        if RA.BUDGET.stopped:
            break
    calls = [r for r in LOG if "parse" in r]
    summ = {"run": RUN, "study": STUDY, "decisions": picks, "calls_logged": len(calls),
            "parse_failed": sum(r["parse"] == "failed" for r in calls),
            "exceptions": dict(Counter(r.get("exception", "").split(":")[0] for r in calls if r["parse"] == "failed")),
            "budget": {"calls": RA.BUDGET.calls, "tokens": RA.BUDGET.tokens, "stopped": RA.BUDGET.stopped},
            "note": "operational diagnostic; decisions discarded, never scored"}
    (OUT / f"json_diag_{RUN}.jsonl").write_text("\n".join(json.dumps(r) for r in LOG))
    (OUT / f"json_diag_{RUN}_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
