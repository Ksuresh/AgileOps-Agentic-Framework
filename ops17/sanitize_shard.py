"""Study 17 operational helper (not experimental code): validate a shard's decision file before it is saved.

Run by .github/workflows/outcome-decisions17g.yml after the shard stops and before the Commit step. It never changes
a decision. Prints counts only (never actions or labels).

Rules for a valid row (one JSON object per line):
  * decider (str), case (str), run (int) and error present;
  * a successful decision (error is null) must carry a non-empty string action;
  * an error row (error is a non-empty string) is valid and is preserved as written; decide17.py's resume reruns it.

Two parts of the file are treated differently:
  * PREVIOUSLY COMMITTED part = the file as it is in the checked-out commit (git show HEAD:<path>; no commit has
    been made in the job yet). The current file must start with exactly these bytes, and every committed line must
    be valid. Otherwise this is corruption of previously committed data: nothing is changed, nothing is quarantined,
    the step fails (exit 2) and the Commit step does not save decision files. The author is informed.
  * NEW part = lines appended during this job. A malformed new line (for example one truncated by a forced kill) is
    moved to <OUTCOME_DIR>/ci_logs/quarantine_shardNN_<run id>.jsonl, so it is never parsed as a result. It is not in
    the resume's done set, so that decision is rerun at identical settings.

On success it writes $RUNNER_TEMP/sanitize_ok (the Commit step saves decision files only if this marker exists).
Usage: OUTCOME_DIR=... SHARD=N [GITHUB_RUN_ID=...] [RUNNER_TEMP=...] python ops17/sanitize_shard.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def valid(line: str) -> bool:
    try:
        r = json.loads(line)
    except ValueError:
        return False
    if not (isinstance(r, dict) and all(k in r for k in ("decider", "case", "run", "error"))):
        return False
    if not (isinstance(r["decider"], str) and isinstance(r["case"], str) and isinstance(r["run"], int)
            and not isinstance(r["run"], bool)):
        return False
    if r["error"] is None:
        return isinstance(r.get("action"), str) and r["action"].strip() != ""
    return isinstance(r["error"], str) and r["error"].strip() != ""


def committed_text(rel: str, root: Path) -> str:
    p = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True, text=True)
    return p.stdout if p.returncode == 0 else ""  # not in the commit yet: a new shard file


def main() -> int:
    root = Path(os.environ.get("GITHUB_WORKSPACE") or ".")
    shard = int(os.environ["SHARD"])
    rel = f"{os.environ['OUTCOME_DIR']}/decisions/llm_shard_{shard:02d}.jsonl"
    path = root / rel
    marker = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "sanitize_ok"
    marker.unlink(missing_ok=True)
    tag = f"sanitize: shard {shard:02d}:"
    if not path.exists():
        print(f"{tag} no decision file")
        marker.write_text("ok\n")
        return 0
    cur, base = path.read_text(), committed_text(rel, root)
    if not cur.startswith(base):
        print(f"{tag} CORRUPTION: the file no longer starts with its previously committed content; nothing saved")
        return 2
    base_lines = [ln for ln in base.splitlines() if ln.strip()]
    bad_base = [i + 1 for i, ln in enumerate(base_lines) if not valid(ln)]
    if bad_base or (base and not base.endswith("\n")):
        print(f"{tag} CORRUPTION in previously committed data: {len(bad_base)} invalid committed line(s)"
              f"{' and no final newline' if base and not base.endswith(chr(10)) else ''}; nothing saved")
        return 2
    new_lines = [ln for ln in cur[len(base):].splitlines() if ln.strip()]
    good = [ln for ln in new_lines if valid(ln)]
    bad = [ln for ln in new_lines if not valid(ln)]
    if bad:
        q = root / os.environ["OUTCOME_DIR"] / "ci_logs" / f"quarantine_shard{shard:02d}_{os.environ.get('GITHUB_RUN_ID', 'local')}.jsonl"
        q.parent.mkdir(parents=True, exist_ok=True)
        with q.open("a") as fh:
            fh.write("".join(ln + "\n" for ln in bad))
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(base + "".join(ln + "\n" for ln in good))
        tmp.replace(path)
    print(f"{tag} committed rows {len(base_lines)} (unchanged), new rows kept {len(good)}, new rows quarantined {len(bad)}")
    marker.write_text("ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
