"""Study 19 shard save check (operational). Before a shard commits, every measurement file it wrote for this replicate
must parse and contain the registered structure (case id of this shard, snapshot, all five action outcomes). Malformed
files are moved to ci_logs/quarantine (kept, never deleted); previously committed files must be unchanged.
Writes $RUNNER_TEMP/validate_ok only if nothing committed was altered."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outcome_study19" / "measure"
ACTIONS = {"none", "rollback", "patch", "mitigate", "scale"}


def main() -> int:
    rep, ids = os.environ["REP"], set(os.environ.get("CASES", "").split())
    mdir = D / "measurements" / f"rep{rep}"
    q = D / "ci_logs" / "quarantine"
    changed = subprocess.run(["git", "diff", "--name-only", "HEAD", "--", str(D)], capture_output=True, text=True, cwd=ROOT).stdout.split()
    altered = [p for p in changed if "/measurements/" in p or p.endswith(("cases.yaml", "calibration.json"))]
    ok_files, bad = [], []
    for f in sorted(mdir.glob("*.json")) if mdir.exists() else []:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(f)], capture_output=True, cwd=ROOT).returncode == 0
        if tracked:
            continue
        try:
            d = json.loads(f.read_text())
            assert d["case"]["id"] == f.stem and f.stem in ids, "case id not in this shard"
            assert set(d["outcomes"]) == ACTIONS and "snapshot" in d and str(d["rep"]) == rep
            ok_files.append(f.stem)
        except Exception as exc:
            q.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), q / f"rep{rep}_{f.name}")
            bad.append(f"{f.name}: {str(exc)[:120]}")
    print(f"validate: {len(ok_files)} new valid case files {ok_files}; quarantined {bad}; committed files altered {altered}")
    if altered:
        print("::error::committed Study 19 files were altered - nothing will be saved"); return 1
    Path(os.environ.get("RUNNER_TEMP", "/tmp"), "validate_ok").write_text("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
