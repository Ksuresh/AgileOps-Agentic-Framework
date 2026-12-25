"""Study 18 synthetic dry run of the LLM-investigator path (verification only; no model, no network, no real data).

Requires a synthetic source made by synth18.py and a deterministic run of study18.py on it (KIND=det, S18_SOURCES and
S18_OUT pointing at /tmp). A stub runtime replaces the model: it returns a scripted sequence per job (valid tools,
null stop, an invalid tool name, a repeated tool, a non-JSON reply, a raised exception) so that the parsing, budget,
validity flags, error rows and resume logic of agent_tools() / main() are exercised exactly as in the frozen code.

Usage:  S18_SOURCES=/tmp/synth18src S18_OUT=/tmp/synth18out python3 verification_scoring/dryrun18.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

assert os.environ.get("S18_OUT", "").startswith("/tmp/"), "refusing: S18_OUT must be a /tmp synthetic directory"
assert all(s.startswith("/tmp/") for s in os.environ.get("S18_SOURCES", "").split()), "refusing: sources must be /tmp synthetic"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "outcome_study"))
import study18 as S  # noqa: E402  (frozen module, imported unchanged)

SCRIPTS = [
    [{"tool": "get_latency_history", "reason": "r"}, {"tool": "get_deployment_history", "reason": "r"}, {"tool": None, "reason": "stop"}],
    [{"tool": "get_vulnerability_details", "reason": "r"}, {"tool": "get_policy_gate_status", "reason": "r"},
     {"tool": "get_restart_history", "reason": "r"}],                                     # uses the full budget of 3
    [{"tool": "not_a_tool", "reason": "invalid"}],                                         # invalid -> stop, valid=False
    [{"tool": "get_latency_history", "reason": "r"}, {"tool": "get_latency_history", "reason": "repeat"}],  # repeat -> stop
    ["not json"],                                                                           # non-dict reply -> stop
    "RAISE",                                                                                 # model failure -> error row
]


class Stub:
    def __init__(self, script):
        self.script = list(script) if script != "RAISE" else "RAISE"

    def _call(self, prompt, payload):
        assert "{budget}" not in prompt and "Return only strict JSON" in prompt
        if self.script == "RAISE":
            raise RuntimeError("stub model failure")
        obj = self.script.pop(0) if self.script else {"tool": None}
        return (obj if isinstance(obj, dict) else None), json.dumps(obj), {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}, 12.0


def main():
    allv = json.loads((S.OUT / "variants.json").read_text())
    rows = []
    for k, v in enumerate(allv):
        for run in (1, 2, 3):
            script = SCRIPTS[(k + run) % len(SCRIPTS)]
            try:
                tools, meta = S.agent_tools(v, Stub(script))
                rows.append({"arm": "AGENT", "id": v["id"], "type": v["type"], "run": run, "tools": tools, **S.decide_all(v, tools),
                             **meta, "error": None})
            except Exception as exc:
                rows.append({"arm": "AGENT", "id": v["id"], "type": v["type"], "run": run, "error": f"{type(exc).__name__}: {exc}"})
    (S.OUT / "llm_shard_00.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows))
    budget_ok = all(len(r.get("tools", [])) <= S.BUDGET for r in rows)
    invalid_flagged = sum(1 for r in rows if r.get("steps") and not all(s["valid"] or s["tool"] is None for s in r["steps"]))
    errors = sum(1 for r in rows if r.get("error"))
    print(json.dumps({"variants": len(allv), "agent_rows": len(rows), "error_rows": errors, "budget_respected": budget_ok,
                      "rows_with_invalid_step": invalid_flagged,
                      "tools_per_row": sorted({len(r.get('tools', [])) for r in rows if not r.get('error')})}))


if __name__ == "__main__":
    main()
