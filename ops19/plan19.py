"""Study 19 shard plan (operational; no experimental content). Assigns the 84 registered executions of
outcome_study19/measure/cases.yaml to N shards by longest-processing-time-first, using expected durations from the
Study 17 timing record (mean wall time per case by whether the previous / current release contains a crash; Study 17
measurements, 336 case executions; timing only, never outcomes). Every case appears in exactly one shard. Output: JSON list of
{"shard": i, "cases": "id id ...", "expected_min": m} on stdout, or a summary with --summary.

Usage: python ops19/plan19.py N [--summary] [--only "ids"]   (--only: plan only those ids, for resume rounds)
"""
from __future__ import annotations

import heapq
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_MIN = {(False, False): 40.0, (False, True): 76.0, (True, False): 64.0, (True, True): 100.0}  # Study 17 means
SETUP_MIN = 15.0  # cluster + OpenTelemetry Demo + base images (probe/calibration runs: ~10-15 min)


def expected(c: dict) -> float:
    return EXPECTED_MIN[("crash" in c["previous"], "crash" in c["current"])]


def plan(n: int, only: list[str] | None = None) -> list[dict]:
    cases = yaml.safe_load((ROOT / "outcome_study19" / "measure" / "cases.yaml").read_text())["cases"]
    if only:
        cases = [c for c in cases if c["id"] in set(only)]
    n = max(1, min(n, len(cases)))
    heap = [(0.0, i, []) for i in range(n)]
    heapq.heapify(heap)
    for c in sorted(cases, key=lambda c: (-expected(c), c["id"])):  # deterministic
        load, i, ids = heapq.heappop(heap)
        ids.append(c["id"])
        heapq.heappush(heap, (load + expected(c), i, ids))
    out = sorted(({"shard": i, "cases": " ".join(sorted(ids)), "expected_min": round(load + SETUP_MIN, 1)}
                  for load, i, ids in heap), key=lambda x: x["shard"])
    allids = [x for s in out for x in s["cases"].split()]
    assert sorted(allids) == sorted(c["id"] for c in cases) and len(allids) == len(set(allids))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    only = sys.argv[sys.argv.index("--only") + 1].split() if "--only" in sys.argv else None
    p = plan(n, only)
    if "--summary" in sys.argv:
        e = [s["expected_min"] for s in p]
        print(json.dumps({"shards": len(p), "cases": sum(len(s["cases"].split()) for s in p),
                          "max_expected_min": max(e), "min_expected_min": min(e),
                          "runner_min": round(sum(e)), "cases_per_shard": sorted({len(s["cases"].split()) for s in p})}))
    else:
        print(json.dumps(p))
