"""Study 19 Amendment S19-A5: deployment-only recalibration of the ANCHOR (frontend) on a storefront API route.

Rule fixed in outcome_study19/PROTOCOL.md (S19-A5) before any new measurement. The frozen calibrate17 functions (on_path,
calibrate) are used unchanged through calibrate19's configuration (A1, image naming). Only the ANCHOR is recalibrated; the
cart (NEW) calibration from run 52474356250 is kept as is. The original calibration.json is not modified.

Outputs (outcome_study19/calibration/):
  calibration_s19a5.json      ANCHOR candidate checks V1-V2, recalibration, V3-V5 verification
  calibration_effective.json  the original file with only the ANCHOR entries replaced (for later measurement, if approved)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from outcome_study import calibrate19 as C19  # noqa: E402
from outcome_study import calibrate17 as C17  # noqa: E402  (frozen; not edited)

CANDIDATES = ["/api/currency", "/api/products?currencyCode=USD"]  # S19-A5 order; cart route excluded (NEW)
DEPS = {"/api/currency": ["currency"], "/api/products?currencyCode=USD": ["product-catalog", "currency"]}
CAL = ROOT / "outcome_study19" / "calibration"


def headers(path: str) -> dict:
    try:
        with urllib.request.urlopen(C19.BASE + path, timeout=5) as r:
            return {k: r.headers.get(k) for k in ("Cache-Control", "Age", "X-Cache", "ETag", "Content-Type", "Server")} | {"status": r.status}
    except Exception as exc:
        return {"error": str(exc)[:200]}


def dep_health(deps: list[str]) -> dict:
    out = {}
    for d in deps:
        cp = subprocess.run(["kubectl", "get", "pods", "-l", f"{C19.LABEL_KEY}={d}", "-o", "json"], capture_output=True, text=True)
        try:
            items = json.loads(cp.stdout)["items"]
            out[d] = [{"pod": p["metadata"]["name"],
                       "ready": all(c.get("ready") for c in p["status"].get("containerStatuses", [])),
                       "restarts": sum(c.get("restartCount", 0) for c in p["status"].get("containerStatuses", []))} for p in items]
        except Exception as exc:
            out[d] = {"error": str(exc)[:200], "raw": cp.stderr[:200]}
    return out


def main() -> None:
    if not os.environ.get("S19_MEMREQ_FROM_LIMIT"):
        raise SystemExit("adaptation A1 is part of the approved Study 19 registration: set S19_MEMREQ_FROM_LIMIT=1")
    C17.CFG = C19.config()
    C17.tb, C17.scan = C19.tb, C19.scan
    rec: dict = {"amendment": "S19-A5", "candidates_order": CANDIDATES, "candidate_checks": []}
    chosen = None
    for path in CANDIDATES:
        c = C17.on_path("frontend", path)  # V1 (stable serves, error <= 1%) and V2 (frontend crash -> error > 1%)
        c["V1_pass"] = bool(c["stable_rollout_ok"] and c["stable_serves"] and c["stable_error_pct"] <= 1.0)
        c["V2_pass"] = bool(c["crash_error_pct"] > 1.0)
        c["headers_stable"] = headers(path)
        rec["candidate_checks"].append(c)
        print("A5 candidate", json.dumps(c), flush=True)
        if c["qualifies"]:
            chosen = path
            break
    if chosen is None:
        rec["result"] = "STOP: no candidate passed V1-V2; report and await decision"
        CAL.mkdir(parents=True, exist_ok=True)
        (CAL / "calibration_s19a5.json").write_text(json.dumps(rec, indent=2))
        print(rec["result"], flush=True)
        return
    rec["anchor_path"] = chosen
    rec["V5_dependencies_before"] = dep_health(DEPS[chosen])
    r = C17.calibrate("frontend", chosen)  # frozen procedure: healthy x3, threshold, V1/N images, perf search, crash check
    rec["V5_dependencies_after"] = dep_health(DEPS[chosen])
    rec["calibration"] = r
    rec["V3_pass"] = any(p.get("violates") for p in r.get("perf_scans", []))
    rec["V4_headers"] = headers(chosen)
    b = rec["V5_dependencies_before"]; a = rec["V5_dependencies_after"]
    rec["V5_pass"] = all(isinstance(b.get(d), list) and isinstance(a.get(d), list) and b[d] and a[d]
                         and all(x["ready"] for x in a[d]) and sum(x["restarts"] for x in a[d]) == sum(x["restarts"] for x in b[d])
                         for d in DEPS[chosen])
    rec["result"] = "PASS" if rec["V3_pass"] and rec["V5_pass"] else "VERIFICATION FAILURE: report and await decision"
    CAL.mkdir(parents=True, exist_ok=True)
    (CAL / "calibration_s19a5.json").write_text(json.dumps(rec, indent=2))
    orig = json.loads((CAL / "calibration.json").read_text())
    eff = json.loads(json.dumps(orig))
    eff["urls"]["frontend"] = C19.BASE + chosen
    eff["p95_threshold_ms"]["frontend"] = r["p95_threshold_ms"]
    eff["perf_cpu"]["frontend"] = r["perf_cpu"]
    for k, v in r["images"].items():
        eff["vuln_images"][f"{k}@frontend"] = v
    eff["study17_calibration"]["frontend"] = r
    eff["amendments"] = ["S19-A5: ANCHOR path and ANCHOR calibration from calibration_s19a5.json; NEW (cart) from run 52474356250"]
    (CAL / "calibration_effective.json").write_text(json.dumps(eff, indent=2))
    print("A5 RESULT", rec["result"], json.dumps({"anchor_path": chosen, "threshold": r["p95_threshold_ms"],
                                                  "perf_cpu": r["perf_cpu"], "images": r["images"]}), flush=True)


if __name__ == "__main__":
    main()
