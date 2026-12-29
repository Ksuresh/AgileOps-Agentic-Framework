"""Study 19 S19-A5: the same ten-measurement healthy-state stability check (stability19.py, unchanged, with the same
pre-committed criteria in outcome_study19/STABILITY_CHECK_CRITERIA.md), on the ANCHOR path and threshold produced by the
S19-A5 recalibration (outcome_study19/calibration/calibration_s19a5.json). Diagnostic; no action outcomes, no deciders."""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outcome_study import stability19 as S  # noqa: E402

rec = json.loads((ROOT / "outcome_study19" / "calibration" / "calibration_s19a5.json").read_text())
if rec.get("result") != "PASS":
    raise SystemExit(f"S19-A5 recalibration did not pass ({rec.get('result')}); stability check not run (stop rule)")
PATH = rec["anchor_path"]
S.P95_THR = float(rec["calibration"]["p95_threshold_ms"])
S.OUT = ROOT / "outcome_study19" / "stability_s19a5"


def tb():
    os.environ.update({"TARGET_SERVICE": "frontend", "SERVICE_URLS": json.dumps({"frontend": S.BASE + PATH}),
                       "FRONT_DEPLOY": "frontend", "LABEL_KEY": "opentelemetry.io/name"})
    from outcome_study import testbed as T
    importlib.reload(T)
    T._mem = lambda res: ((res.get("requests") or {}).get("memory") or (res.get("limits") or {}).get("memory", "64Mi"),
                          (res.get("limits") or {}).get("memory", "128Mi"))  # adaptation A1
    return T


S.tb = tb
print("S19-A5 stability check: path", PATH, "threshold", S.P95_THR, flush=True)
S.main()
