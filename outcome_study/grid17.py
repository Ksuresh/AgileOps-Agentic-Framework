"""Study 17 case generator: full grid of release compositions, strata assigned by rule from the composition only (never
from outcomes), stratified random sample with a fresh seed. Writes outcome_study17a/cases.yaml (Online Boutique) and
outcome_study17b/cases.yaml (Sock Shop). Run once; the output is committed before calibration or any measurement.

Modifiers (as Studies 9-16): perf (reliability degradation), crash (release cannot start), vuln (image with critical
CVEs), secret (secret-like value in runtime configuration), lowrisk (image with HIGH/MEDIUM findings only), feature
(delivered feature flag; always in the current release).

Grid. previous = any subset of {perf, crash, vuln, secret}; current = {feature} + any subset of
{perf, crash, vuln, secret, lowrisk}; size in {(1 replica, normal load), (5 replicas, low load)}.
Validity: no release with both crash and perf (a release that cannot start has no measurable latency); no release with
both vuln and lowrisk (both set the image); lowrisk never in the previous release.

Strata (first that applies):
  S1 regression onto a less secure previous release: the current release adds perf or crash that the previous release
     did not have, and the previous release has vuln or secret that the current release does not.
  S2 fault that predates the release: perf or crash is present in both releases.
  S4 everything else (release-caused faults, security, cost, compound, healthy and low-risk releases).
S3 (missing baseline) is not a composition: it is an evidence variant of every Study 17 case (PROTOCOL.md).

Sample per application: 6 from S1, 6 from S2, 8 from S4 (S4 drawn as 6 compositions with a fault in the current release
and 2 without), without replacement, seed SEED. Each sampled composition is instantiated for both services of the
application (slots NEW and ANCHOR; the NEW service is chosen at calibration by the written rule in PROTOCOL.md).
"""
from __future__ import annotations

import itertools
import random
from pathlib import Path

import yaml


class _NoAlias(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261224
SEED_S1P = 20261225  # Amendment 1 (item 7), drawn before any measurement: supplementary stratum S1P
QUOTA_S1P = 4
SEED_EXT = 20261226  # Amendment 5, drawn before any measurement: enlargement of the original strata for power
QUOTA_EXT = {"S1": 6, "S2": 6, "S4_fault": 6}
FAULTS = ("perf", "crash", "vuln", "secret")
QUOTA = {"S1": 6, "S2": 6, "S4_fault": 6, "S4_nofault": 2}
SIZES = ({"replicas": 1, "load": "normal"}, {"replicas": 5, "load": "low"})
APPS = {"outcome_study17a": ("OB", "Online Boutique"), "outcome_study17b": ("SS", "Sock Shop")}


def subsets(items):
    return [set(c) for r in range(len(items) + 1) for c in itertools.combinations(items, r)]


def valid(release: set) -> bool:
    return not ({"crash", "perf"} <= release) and not ({"vuln", "lowrisk"} <= release)


def grid() -> list[dict]:
    out = []
    for prev in subsets(FAULTS):
        if not valid(prev):
            continue
        for cur in subsets(FAULTS + ("lowrisk",)):
            if not valid(cur):
                continue
            for size in SIZES:
                out.append({"previous": sorted(prev), "current": sorted(cur | {"feature"}), **size})
    return out


def stratum(c: dict) -> str:
    prev, cur = set(c["previous"]), set(c["current"])
    new_fault = bool(({"perf", "crash"} & cur) - prev)
    lost_insecurity = bool(({"vuln", "secret"} & prev) - cur)
    if new_fault and lost_insecurity:
        return "S1"
    if {"perf", "crash"} & prev & cur:
        return "S2"
    return "S4_fault" if set(FAULTS) & cur else "S4_nofault"


def sample(rng: random.Random) -> list[dict]:
    g = grid()
    by = {}
    for c in g:
        by.setdefault(stratum(c), []).append(c)
    picked = []
    for s, n in QUOTA.items():
        picked += [dict(c, stratum=s.split("_")[0]) for c in rng.sample(by[s], n)]
    return picked, {s: len(v) for s, v in by.items()}


def s1p(c: dict) -> bool:
    """S1 compositions in which the release adds a reliability degradation (perf, not crash): the only S1 designs in which
    rule set v1.5's change C1 can act."""
    prev, cur = set(c["previous"]), set(c["current"])
    return stratum(c) == "S1" and "perf" in cur - prev


def main() -> None:
    rng = random.Random(SEED)
    rng_p = random.Random(SEED_S1P)
    rng_e = random.Random(SEED_EXT)
    for d, (tag, app) in APPS.items():
        designs, sizes = sample(rng)
        key = lambda c: (tuple(c["previous"]), tuple(c["current"]), c["replicas"], c["load"])
        taken = {key(c) for c in designs}
        pool = [c for c in grid() if s1p(c) and key(c) not in taken]
        designs += [dict(c, stratum="S1P") for c in rng_p.sample(pool, QUOTA_S1P)]
        sizes["S1P_pool"] = len(pool)
        taken = {key(c) for c in designs}
        for s, n in QUOTA_EXT.items():  # Amendment 5: appended after all earlier designs, so earlier ids are unchanged
            ext_pool = [c for c in grid() if stratum(c) == s and key(c) not in taken]
            designs += [dict(c, stratum=s.split("_")[0], ext=True) for c in rng_e.sample(ext_pool, n)]
            taken |= {key(c) for c in designs}
        cases = []
        for slot in ("NEW", "ANCHOR"):
            for i, c in enumerate(designs, 1):
                case = {"id": f"{tag}{slot[0]}-{i:02d}", "slot": slot, "stratum": c["stratum"], "previous": c["previous"],
                        "current": c["current"], "replicas": c["replicas"], "load": c["load"]}
                if c.get("ext"):
                    case["sample"] = "A5"
                if "perf" in c["previous"] + c["current"]:
                    case["perf_cpu"] = "PERF"
                if "vuln" in c["previous"] + c["current"]:
                    case["vuln"] = "V1"
                if "lowrisk" in c["current"]:
                    case["lowrisk"] = "N"
                cases.append(case)
        p = ROOT / d / "cases.yaml"
        p.parent.mkdir(parents=True, exist_ok=True)
        head = (f"# Study 17 cases, {app} (generated by outcome_study/grid17.py, seed {SEED}; S1P seed {SEED_S1P}; Amendment 5\n"
                f"# enlargement seed {SEED_EXT}, cases marked sample: A5; all committed before any measurement).\n"
                f"# Original header: seed {SEED}; committed before calibration and\n"
                f"# before any measurement). Grid sizes per stratum: {sizes}. Slots NEW/ANCHOR are resolved at calibration.\n"
                f"# Symbolic values (PERF, V1, N) are filled by the calibration rules in PROTOCOL.md. No case names an action.\n")
        p.write_text(head + yaml.dump({"loads": {"low": 4, "normal": 20}, "cases": cases}, Dumper=_NoAlias, sort_keys=False, width=200, default_flow_style=None))
        print(d, len(cases), sizes)


if __name__ == "__main__":
    main()
