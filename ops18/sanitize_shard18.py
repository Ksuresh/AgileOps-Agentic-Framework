"""Study 18 operational helper (not experimental code): validate a shard's files before they are saved.

Run by .github/workflows/outcome-study18g.yml after the shard stops and before the Commit step. It never changes a
row. It prints counts only (never tools, actions or labels).

Rules for a valid Study 18 investigator row (one JSON object per line, as written by outcome_study/study18.py):
  * arm "AGENT" (Qwen shards), id (str), type (H, S, C, A1-A4), run (1, 2 or 3) and error present;
  * a successful row (error null) carries tools (list of at most 3 tool names), v14, v15 and PL-B (non-empty
    strings), usage (with an integer total_tokens), steps (list) and latency_ms (number);
  * an error row (error is a non-empty string) is valid and preserved as written; study18.py's resume reruns it.

Three parts are checked differently:
  * PREVIOUSLY COMMITTED rows = the shard file in the checked-out commit (git show HEAD:<path>). The current file must
    start with exactly these bytes and every committed line must be valid; otherwise CORRUPTION: nothing is changed,
    the step fails (exit 2) and the Commit step saves no result files.
  * SHARED FILES variants.json and deterministic.jsonl: if they are in the checked-out commit they must be
    byte-identical now (otherwise CORRUPTION, exit 2); if this is the first round they must parse (variants: a
    non-empty list with unique ids; deterministic rows: valid JSON with a known deterministic arm).
  * NEW rows appended during this job: a malformed new line is moved to ci_logs/quarantine_shardNN_<run id>.jsonl; it
    is not in the resume's done set, so that job is rerun at identical settings.
A smoke file (llm_shard_NN_smoke.jsonl, written when LIMIT > 0) in the experiment folder is refused (exit 3): smoke
runs are not allowed in outcome_study18 (analyze18.py would read them).
REQUIRED FILES (exit 4 if absent): study18.py always writes variants.json and deterministic.jsonl before its job loop
(or they come from the checked-out commit), and always opens the shard file for appending, even with zero jobs. So
after a shard has run, all three must exist. A legitimately empty shard (all its jobs already done) is a shard file
that exists with no new rows. A newly created deterministic.jsonl must hold exactly 5 rows per variant.
UNTERMINATED LAST LINE: study18.py writes each row and its newline in one write. A final new line without a newline is
therefore treated as incomplete and quarantined (that job is rerun), so the saved file always ends with a newline and
the next resume's appends cannot merge into it.

On success it writes $RUNNER_TEMP/sanitize_ok (the Commit step saves result files only if this marker exists).
Usage: OUTCOME_DIR=outcome_study18 SHARD=N [GITHUB_RUN_ID=...] [RUNNER_TEMP=...] python ops18/sanitize_shard18.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TYPES = {"H", "S", "C", "A1", "A2", "A3", "A4"}
DET_ARMS = {"NONE", "ALL", "PLAY-S", "PLAY-G", "AAF-GATE"}


def valid(line: str) -> bool:
    try:
        r = json.loads(line)
    except ValueError:
        return False
    if not (isinstance(r, dict) and all(k in r for k in ("arm", "id", "type", "run", "error"))):
        return False
    if not (r["arm"] == "AGENT" and isinstance(r["id"], str) and r["type"] in TYPES
            and isinstance(r["run"], int) and not isinstance(r["run"], bool) and r["run"] in (1, 2, 3)):
        return False
    if r["error"] is not None:
        return isinstance(r["error"], str) and r["error"].strip() != ""
    tools = r.get("tools")
    usage = r.get("usage")
    return (isinstance(tools, list) and len(tools) <= 3 and all(isinstance(t, str) for t in tools)
            and all(isinstance(r.get(k), str) and r[k].strip() for k in ("v14", "v15", "PL-B"))
            and isinstance(usage, dict) and isinstance(usage.get("total_tokens"), int)
            and isinstance(r.get("steps"), list) and isinstance(r.get("latency_ms"), (int, float)))


def committed(rel: str, root: Path) -> str | None:
    p = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else None


def main() -> int:
    root = Path(os.environ.get("GITHUB_WORKSPACE") or ".")
    od = os.environ["OUTCOME_DIR"]
    shard = int(os.environ["SHARD"])
    marker = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "sanitize_ok"
    marker.unlink(missing_ok=True)
    tag = f"sanitize18: shard {shard:02d}:"
    here = root / od
    smoke = sorted(here.glob("llm_shard_*_smoke.jsonl"))
    if smoke:
        print(f"{tag} REFUSED: {len(smoke)} smoke file(s) in the experiment folder; nothing saved")
        return 3
    # shared files (required)
    nvar = None
    for name in ("variants.json", "deterministic.jsonl"):
        p = here / name
        base = committed(f"{od}/{name}", root)
        if base is None and not p.exists():
            print(f"{tag} MISSING required file {name} (the run did not reach the job loop); nothing saved")
            return 4
        if base is not None:
            if not p.exists() or p.read_text() != base:
                print(f"{tag} CORRUPTION: shared file {name} differs from its committed version; nothing saved")
                return 2
        elif p.exists():
            try:
                if name == "variants.json":
                    v = json.loads(p.read_text())
                    ok = isinstance(v, list) and bool(v) and len({x["id"] for x in v}) == len(v)
                    nvar = len(v) if ok else None
                else:
                    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
                    if nvar is None:
                        nvar = len(json.loads((here / "variants.json").read_text()))
                    ok = (len(rows) == 5 * nvar and all(r.get("arm") in DET_ARMS and "id" in r for r in rows))
            except (ValueError, KeyError, TypeError):
                ok = False
            if not ok:
                print(f"{tag} CORRUPTION: new shared file {name} is malformed; nothing saved")
                return 2
    rel = f"{od}/llm_shard_{shard:02d}.jsonl"
    path = root / rel
    base_c = committed(rel, root)
    if not path.exists():
        if base_c is not None:
            print(f"{tag} CORRUPTION: the committed shard file is missing; nothing saved")
            return 2
        print(f"{tag} MISSING shard file (study18.py always creates it, even with zero jobs); nothing saved")
        return 4
    cur, base = path.read_text(), base_c or ""
    if not cur.startswith(base):
        print(f"{tag} CORRUPTION: the shard file no longer starts with its previously committed content; nothing saved")
        return 2
    base_lines = [x for x in base.splitlines() if x.strip()]
    if any(not valid(x) for x in base_lines) or (base and not base.endswith("\n")):
        print(f"{tag} CORRUPTION in previously committed rows; nothing saved")
        return 2
    tail = cur[len(base):]
    new = [x for x in tail.splitlines() if x.strip()]
    unterminated = bool(tail) and not tail.endswith("\n") and bool(new)
    good = [x for x in new if valid(x)]
    bad = [x for x in new if not valid(x)]
    if unterminated and good and good[-1] == new[-1]:
        bad.append(good.pop())  # complete-looking but unterminated final line: incomplete write, rerun the job
    if bad:
        q = here / "ci_logs" / f"quarantine_shard{shard:02d}_{os.environ.get('GITHUB_RUN_ID', 'local')}.jsonl"
        q.parent.mkdir(parents=True, exist_ok=True)
        with q.open("a") as fh:
            fh.write("".join(x + "\n" for x in bad))
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(base + "".join(x + "\n" for x in good))
        tmp.replace(path)
    final = path.read_text()
    if final and not final.endswith("\n"):  # defensive: should be impossible after the rewrite above
        print(f"{tag} CORRUPTION: shard file would be saved without a final newline; nothing saved")
        return 2
    print(f"{tag} committed rows {len(base_lines)} (unchanged), new rows kept {len(good)}, new rows quarantined {len(bad)}"
          f"{' (none: legitimately empty shard)' if not new else ''}")
    marker.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
