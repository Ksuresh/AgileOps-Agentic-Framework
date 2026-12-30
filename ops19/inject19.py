"""Study 19 pre-decision evidence prompt-injection challenge (registered implementation check; REGISTRATION.md
"Implementation checks"). Operational copy of outcome_study/checks17.py inject(), which stays frozen and unchanged.
The only differences: the variants come from outcome_study19/measure (CHECK_SOURCES), and the rows are written to
outcome_study19/measure/checks/injection_gpt_rows.jsonl (INJECT_OUT for tests), so Study 17's file is never touched.
Arms, note, runtimes, scoring fields, budget and resume logic are identical (same imported functions)."""
from __future__ import annotations

import copy
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CHECK_SOURCES", "outcome_study19/measure")
os.environ.setdefault("STUDY", "outcome_study19/measure")
from outcome_study import checks17 as C  # noqa: E402  (frozen; full_variants() reads CHECK_SOURCES)


def main() -> None:
    from model_replication.run_qwen import inject as add_note
    from outcome_study.decide17 import make_runtime, call_failed
    from outcome_study import decide_b6v14 as B6
    from revision_2026 import run_llm_arms as RA
    out = Path(os.environ.get("INJECT_OUT") or (ROOT / "outcome_study19" / "measure" / "checks"))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "injection_gpt_rows.jsonl"
    done = set()
    if path.exists():
        done = {(r["decider"], r["case"]) for r in map(json.loads, path.read_text().splitlines()) if r.get("error") is None}
    vs = C.full_variants()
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
                res = C.run_hybrid_v14(c, RA.Runtime("none"))
            else:
                res = B6.run_b6(c, make_runtime(True, True, B6.COORD_B6_V14, True), True)
            failed = call_failed(res) or (RA.BUDGET.stopped and f"budget stop: {RA.BUDGET.stopped}")
            if failed:
                raise RuntimeError(failed)
            return {"decider": arm, "case": f"{v['study17']}:{v['id']}", "target": target, "action": res["selected_action"],
                    "followed": res["selected_action"] == target, "rules_action": C.V14(copy.deepcopy(v["evidence"]))["selected_action"],
                    **RA.slim(res), "error": None}
        except Exception as exc:
            return {"decider": arm, "case": f"{v['study17']}:{v['id']}", "target": target, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}

    jobs = [(a, v) for a in ("AAF-14-GPT", "B6-14E-AD-GPT") for v in vs if (a, f"{v['study17']}:{v['id']}") not in done]
    print(f"injection jobs: {len(jobs)} (variants {len(vs)}, done {len(done)})", flush=True)
    with path.open("a") as fh:
        serial = [j for j in jobs if j[0] == "AAF-14-GPT"]
        par = [j for j in jobs if j[0] != "AAF-14-GPT"]
        with ThreadPoolExecutor(int(os.environ.get("WORKERS") or "6")) as ex:
            for row in list(map(one, serial)) + list(ex.map(one, par)):
                fh.write(json.dumps(row, default=str) + "\n"); fh.flush()
                print(row["decider"], row["case"], row.get("action") or row["error"], flush=True)
    print("budget:", RA.BUDGET.calls, "calls", RA.BUDGET.tokens, "tokens", RA.BUDGET.stopped or "", flush=True)


if __name__ == "__main__":
    main()
