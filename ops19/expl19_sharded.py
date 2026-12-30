"""Study 19 explanation check (registered implementation check; REGISTRATION.md "Implementation checks"), run with the
validated Study 17 sharded pipeline ops17/expl17_sharded.py, imported unchanged. Only the Study 19 inputs and labels differ:
  - records come from outcome_study19/measure full-evidence variants (CHECK_SOURCES), built by the frozen checks17.records();
  - the record 'source' label is 'study19' (not sent to the model: run_explanations.public() drops it);
  - output prefix study19_ and the protocol label name Study 19.
Questions, prompts (T, P1, P3), judge, measures, partition, checkpoints, caps and credit stop are unchanged."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CHECK_SOURCES", "outcome_study19/measure")
os.environ.setdefault("STUDY", "outcome_study19/measure")
import ops17.expl17_sharded as S  # noqa: E402

_records17 = S.C.records


def records19():
    recs = _records17()
    for r in recs:
        r["source"] = "study19"
    return recs


S.C.records = records19
_setup17 = S.setup


def setup19() -> None:
    _setup17()
    os.environ["EXPL_PREFIX"] = "study19_"
    os.environ["EXPL_AMENDMENT"] = "Study 19 registration; explanation measures as Study 17 Amendments 3, 18, 19 (records: A1 builder, A2 plain layer, v1.4 decisions)"


S.setup = setup19

phase1 = S.phase1  # names used by callers (and the offline validation)
merge = S.merge

if __name__ == "__main__":
    S.phase1() if os.environ.get("EXPL_PHASE") == "phase1" else S.merge()
