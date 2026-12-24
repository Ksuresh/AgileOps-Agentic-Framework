"""Study 17 Amendment 20, Safeguard B: supplementary descriptive analysis (infrastructure-diagnostic-informed;
specified and frozen before any comparative outcome inspection).

Subset CP = cases whose derived composition (from the assigned previous and current releases) for at least one of the
five action states contains the perf modifier and not the crash modifier, restricted to the services whose perf states
were attributed to the injected fault under Amendment 20 (Online Boutique: cartservice). The complement is every other
case of the same application. Subset membership uses assigned treatments only.

For CP and its complement, within the primary analysis set (fault cases, design strata other than S1P, as in
outcome_study/analyze17.py), and for each replicate separately and for the primary (both-replicate) outcome table:
  - O1 and O2 accuracy of every decider (analyze17.summary: counts and Wilson intervals);
  - observed O1 differences AAF-14 minus comparator for H17.1 (PL-B), H17.2 (experts and fixed policies), H17.3 (LLM
    deciders) and the S17-WSM pair (WSM, WSM-bonus), with design-cluster bootstrap 95% intervals
    (analyze17.design_bootstrap, seed 1717).
Descriptive only: no p-values, no hypothesis test, no validity or success judgement; the primary analysis is unchanged.

Usage (after decisions exist; not before): python3 revision_2026/safeguard_b17.py outcome_study17a
Writes <study>/safeguard_b17.json. Uses analyze17's functions unchanged (imported, not edited)."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outcome_study"))
_ARGV = list(sys.argv)
sys.argv = sys.argv[:1] + ["--"]  # analyze17 reads sys.argv at import; keep its DIRS default harmless
import analyze17 as A  # noqa: E402

ATTRIBUTED_SERVICES = {"outcome_study17a": {"cartservice"}, "outcome_study17b": set()}  # Amendment 20 (rep 1 attribution)
KEY = {"H17_1": ["PL-B"], "H17_2": A.EXPERTS + A.FIXED, "H17_3": A.LLM, "S17_WSM": A.SUPP_WSM}


def compositions(case: dict) -> list[list[str]]:
    cur, prev = list(case["current"]), list(case["previous"])
    return [cur, prev, [m for m in cur if m not in {"vuln", "secret", "lowrisk"}], [m for m in cur if m != "perf"] + ["mitigated"], cur]


def in_cp(case: dict, services: set[str]) -> bool:
    return case["service"] in services and any("perf" in m and "crash" not in m for m in compositions(case))


def subset_ids(here: Path, services: set[str]) -> tuple[set[str], set[str]]:
    cp, allc = set(), set()
    for p in sorted((here / "measurements").glob("rep1/*.json")):
        case = json.loads(p.read_text())["case"]
        allc.add(case["id"])
        if in_cp(case, services):
            cp.add(case["id"])
    return cp, allc - cp


def block(table: dict, dec: dict, ids: set[str]) -> dict:
    fault = sorted(c for c in ids if c in table and table[c]["fault"] and table[c]["design_stratum"] != "S1P")
    design = {c: table[c]["design"] for c in table}
    sc = A.score(dec, table, sorted(table))
    out = {"n_primary_fault_cases": len(fault), "n_designs": len({design[c] for c in fault}), "accuracy": A.summary(sc, fault),
           "AAF14_minus": {}}
    for k, comps in KEY.items():
        out["AAF14_minus"][k] = {b: A.design_bootstrap(sc, "AAF-14", b, fault, design) for b in comps if b in sc}
    return out


def table_for_rep(here: Path, cal: dict, rep: str) -> dict:
    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        (t / "measurements").mkdir()
        shutil.copytree(here / "measurements" / rep, t / "measurements" / rep)
        return A.outcome_table(t, cal)


def main(study: str) -> dict:
    here = ROOT / study
    cal = json.loads((here / "calibration" / "calibration.json").read_text())
    services = ATTRIBUTED_SERVICES.get(study, set())
    cp, comp = subset_ids(here, services)
    dec = A.load_decisions(here)
    res = {"study": study, "note": "Descriptive only (Amendment 20, Safeguard B): no tests; primary analysis unchanged.",
           "attributed_services": sorted(services), "CP_cases": sorted(cp), "n_CP": len(cp), "n_complement": len(comp)}
    if not cp:
        res["result"] = "no attributed perf states in this application; Safeguard B does not apply"
        return res
    tables = {"primary_both_replicates": A.outcome_table(here, cal)}
    for rep in sorted(p.name for p in (here / "measurements").glob("rep*")):
        tables[rep] = table_for_rep(here, cal, rep)
    res["by_table"] = {name: {"CP": block(t, dec, cp), "complement": block(t, dec, comp)} for name, t in tables.items()}
    return res


if __name__ == "__main__":
    study = _ARGV[1] if len(_ARGV) > 1 else None
    if study is None:
        raise SystemExit("usage: safeguard_b17.py <study folder>")
    r = main(study)
    (ROOT / study / "safeguard_b17.json").write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps({k: r[k] for k in ("study", "n_CP", "n_complement")}, indent=1))
