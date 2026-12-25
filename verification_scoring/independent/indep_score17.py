#!/usr/bin/env python3
"""Independent Study 17 scorer, written from the protocol text only
(STUDY17_PROTOCOL.md incl. amendments, STUDIES_9_16_PROTOCOL.md, INTERFACE.md).
Standard library only.  Usage:  python3 indep_score17.py <study_dir> <out.json>
See SPEC_NOTES.md for the source of every rule and every interpretation choice.
"""
import glob
import itertools
import json
import math
import os
import sys
from fractions import Fraction

ACTIONS = ["none", "rollback", "patch", "mitigate", "scale"]
FAULT_MODS = {"perf", "crash", "vuln", "secret"}
PRIMARY_STRATA = {"S1", "S2", "S4"}

# INTERFACE.md, registered action-label mapping (frozen)
LABEL_TO_STATE = {
    "Rollback to stable deployment": "rollback",
    "Block release and fix pipeline": "rollback",
    "Patch or block release": "patch",
    "Mitigate and monitor": "mitigate",
    "Scale adjustment": "scale",
    "No action (observe)": "none",
    "Review scaling policy": "none",
    "Escalate for evidence/human review": "none",
}

FAMILIES = {
    "H17_1": ("AAF-14", ["PL-B"], False),
    "H17_2": ("AAF-14", ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14",
                         "AlwaysRollback", "Dominant", "BlockAnyCVE"], True),
    "H17_3": ("AAF-14", ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT",
                         "B6-14E-AD", "B5-AD", "B6-AD"], True),
    "H17_6": ("AAF-15", ["AAF-14"], False),
    "H17_7": ("AAF-14", ["Canary", "SecGate", "Pipeline"], True),
}

# Amendment 22 section 3: the six strict lexicographic orderings over (S, R, C)
O3_ORDERS = {
    "O3-SRC": ("security", "reliability", "cost"),
    "O3-SCR": ("security", "cost", "reliability"),
    "O3-RSC": ("reliability", "security", "cost"),
    "O3-RCS": ("reliability", "cost", "security"),
    "O3-CSR": ("cost", "security", "reliability"),
    "O3-CRS": ("cost", "reliability", "security"),
}

WARNINGS = []


def warn(msg):
    WARNINGS.append(msg)
    sys.stderr.write("WARNING: " + msg + "\n")


# ----------------------------------------------------------------- statistics
def binom_two_sided_sign(k1, k2):
    """Exact two-sided binomial (p = 0.5) test: McNemar exact / sign test.
    p = min(1, 2 * P(X <= min(k1, k2))), X ~ Bin(k1 + k2, 0.5); n = 0 -> 1."""
    n = k1 + k2
    if n == 0:
        return 1.0
    k = min(k1, k2)
    tail = sum(Fraction(math.comb(n, i)) for i in range(k + 1)) / Fraction(2 ** n)
    return float(min(Fraction(1), 2 * tail))


def holm(pvals):
    """Holm step-down adjustment. pvals: dict name -> p. Returns dict name -> p_adj."""
    m = len(pvals)
    order = sorted(pvals, key=lambda name: (pvals[name], name))
    out, running = {}, 0.0
    for i, name in enumerate(order):
        adj = min(1.0, (m - i) * pvals[name])
        running = max(running, adj)
        out[name] = running
    return out


def wilson_pct(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 100.0]  # interval undefined; reported as uninformative (SPEC_NOTES)
    ph = k / n
    den = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    return [round(100 * lo, 1), round(100 * hi, 1)]


# ------------------------------------------------------------------ case data
def design_of(case_id):
    prefix, _, number = case_id.partition("-")
    return prefix[:2] + "-" + number


def base_id(case_id):
    """Return None for variant ids (-W, -NB), else the id."""
    for suf in ("-W", "-NB"):
        if case_id.endswith(suf):
            return None
    return case_id


def mean(xs):
    return sum(xs) / len(xs)


def load_measurements(study_dir):
    reps = sorted(d for d in glob.glob(os.path.join(study_dir, "measurements", "rep*"))
                  if os.path.isdir(d))
    per_case = {}  # case_id -> list of measurement dicts (one per replicate)
    for rep in reps:
        for path in sorted(glob.glob(os.path.join(rep, "*.json"))):
            with open(path) as fh:
                m = json.load(fh)
            cid = m["case"]["id"]
            if base_id(cid) is None:
                continue
            per_case.setdefault(cid, []).append(m)
    for cid, ms in per_case.items():
        if len(ms) != len(reps):
            warn(f"{cid}: found in {len(ms)} of {len(reps)} replicates; using those available")
    return per_case


def violations_for_case(ms, threshold):
    """Per action state: violation flags + aggregated feature/footprint (Amendment 22 s.3)."""
    out = {}
    for a in ACTIONS:
        outs = [m["outcomes"][a] for m in ms if a in m.get("outcomes", {})]
        if not outs:
            continue
        if len(outs) != len(ms):
            warn(f"{ms[0]['case']['id']}: action {a} measured in {len(outs)}/{len(ms)} replicates")
        p95s = [(o.get("http") or {}).get("latency_p95_ms") for o in outs]
        errs = [(o.get("http") or {}).get("error_rate_pct") for o in outs]
        if any(p is None for p in p95s):
            rel = True  # p95 missing = no successful response -> violation
        else:
            rel = mean(p95s) > threshold
        errs_known = [e for e in errs if e is not None]
        if errs_known and mean(errs_known) > 1.0:
            rel = True
        sec = any(max(0, int(o.get("critical_cves_new", 0) or 0)) > 0 or bool(o.get("secret_in_config"))
                  for o in outs)
        fp = mean([float(o.get("footprint_cpu_m", 0.0)) for o in outs])
        cost = fp > 300.0
        feat = mean([1.0 if o.get("feature_delivered") else 0.0 for o in outs])
        out[a] = {"reliability": bool(rel), "security": bool(sec), "cost": bool(cost),
                  "_footprint": fp, "_feature": feat}
    return out


def oracle_sets(viol):
    counts = {a: v["reliability"] + v["security"] + v["cost"] for a, v in viol.items()}
    best = min(counts.values())
    o1 = sorted(a for a in viol if counts[a] == best)
    # O2: among O1, keep the feature (higher mean delivered share), then lower mean footprint
    best_feat = max(viol[a]["_feature"] for a in o1)
    o2 = [a for a in o1 if viol[a]["_feature"] == best_feat]
    best_fp = min(viol[a]["_footprint"] for a in o2)
    o2 = sorted(a for a in o2 if viol[a]["_footprint"] == best_fp)
    o3 = {}
    for name, order in O3_ORDERS.items():
        key = {a: tuple(int(viol[a][d]) for d in order) for a in viol}
        kmin = min(key.values())
        o3[name] = sorted(a for a in viol if key[a] == kmin)
    return o1, o2, o3


# ------------------------------------------------------------------ decisions
def load_decisions(study_dir):
    ddir = os.path.join(study_dir, "decisions")
    files = []
    det = os.path.join(ddir, "deterministic.jsonl")
    if os.path.exists(det):
        files.append(det)
    files += sorted(glob.glob(os.path.join(ddir, "llm_shard_*.jsonl")))
    # runs[decider][case][run] = state (completed) ; failed rows recorded separately
    runs, seen = {}, {}
    for path in files:
        with open(path) as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                cid = r.get("case")
                if not cid or base_id(cid) is None:
                    continue
                dec = r["decider"]
                run = r.get("run")
                run = 0 if run is None else int(run)
                seen.setdefault(dec, {}).setdefault(cid, set()).add(run)
                action = r.get("action")
                if r.get("error") is not None or action is None or str(action).strip() == "":
                    continue  # failed run
                label = str(action).strip()
                state = LABEL_TO_STATE.get(label)
                if state is None:
                    warn(f"{os.path.basename(path)}:{ln}: unmapped label {label!r} ({dec}, {cid}); treated as failed run")
                    continue
                slot = runs.setdefault(dec, {}).setdefault(cid, {})
                if run in slot and slot[run] != state:
                    warn(f"{dec} {cid} run {run}: duplicate completed rows with different states; last row kept")
                slot[run] = state
    return runs, seen


def majority_state(run_states):
    """Amendment 1 item 11: state chosen by most completed runs; with no majority
    (tie for the most), the lowest-numbered completed run's state."""
    if not run_states:
        return None
    tally = {}
    for s in run_states.values():
        tally[s] = tally.get(s, 0) + 1
    top = max(tally.values())
    winners = [s for s, c in tally.items() if c == top]
    if len(winners) == 1:
        return winners[0]
    return run_states[min(run_states)]


# --------------------------------------------------------------------- main
def main(study_dir, out_path):
    with open(os.path.join(study_dir, "calibration", "calibration.json")) as fh:
        thresholds = json.load(fh)["p95_threshold_ms"]

    meas = load_measurements(study_dir)
    cases, o3_out = {}, {}
    for cid in sorted(meas):
        ms = meas[cid]
        c = ms[0]["case"]
        svc = c["service"]
        if svc not in thresholds:
            raise SystemExit(f"no p95 threshold for service {svc!r} (case {cid})")
        viol = violations_for_case(ms, float(thresholds[svc]))
        o1, o2, o3 = oracle_sets(viol)
        comp = c.get("design_current")
        if comp is None:
            comp = c.get("current", [])
        fault = bool(FAULT_MODS & set(comp)) or int(c.get("replicas", 1)) == 5
        primary = fault and c.get("stratum") in PRIMARY_STRATA
        cases[cid] = {
            "O1": o1, "O2": o2, "fault": fault, "primary": primary,
            "design": design_of(cid),
            "discriminating": set(o1) != set(ACTIONS),
            "violations": {a: {k: v[k] for k in ("reliability", "security", "cost")}
                           for a, v in viol.items()},
        }
        o3_out[cid] = o3

    runs, seen = load_decisions(study_dir)
    deciders = sorted(set(runs) | set(seen))
    decided = {}
    for d in deciders:
        decided[d] = {cid: majority_state(runs.get(d, {}).get(cid, {})) for cid in sorted(cases)}

    primary_ids = [cid for cid in sorted(cases) if cases[cid]["primary"]]

    def correct(d, cid, key="O1"):
        s = decided.get(d, {}).get(cid)
        return None if s is None else (s in cases[cid][key])

    summary = {}
    for d in deciders:
        n = k1 = k2 = 0
        for cid in primary_ids:
            s = decided[d][cid]
            if s is None:
                continue
            n += 1
            k1 += s in cases[cid]["O1"]
            k2 += s in cases[cid]["O2"]
        summary[d] = {"n": n, "O1": k1, "O2": k2,
                      "O1_wilson95_pct": wilson_pct(k1, n), "O2_wilson95_pct": wilson_pct(k2, n)}

    exec_mc, design_sign = {}, {}
    for fam, (a, comps, adjust) in FAMILIES.items():
        em, ds = {}, {}
        for b in comps:
            a_only = b_only = 0
            per_design = {}
            for cid in primary_ids:
                ca, cb = correct(a, cid), correct(b, cid)
                if ca is None or cb is None:
                    continue
                a_only += ca and not cb
                b_only += cb and not ca
                dsg = cases[cid]["design"]
                per_design[dsg] = per_design.get(dsg, 0) + int(ca) - int(cb)
            em[b] = {"a_only": a_only, "b_only": b_only,
                     "p_exact": binom_two_sided_sign(a_only, b_only), "p_holm": None}
            pos = sum(1 for v in per_design.values() if v > 0)
            neg = sum(1 for v in per_design.values() if v < 0)
            ds[b] = {"designs_a_better": pos, "designs_b_better": neg,
                     "p_exact": binom_two_sided_sign(pos, neg), "p_holm": None}
            if a not in decided or b not in decided:
                # missing decider counts as p = 1 (Amendment 1 item 10; INTERFACE)
                em[b]["p_exact"] = 1.0
                ds[b]["p_exact"] = 1.0
                warn(f"{fam}: decider {a if a not in decided else b} missing; p = 1")
        if adjust:
            for res in (em, ds):
                adj = holm({b: res[b]["p_exact"] for b in comps})
                for b in comps:
                    res[b]["p_holm"] = adj[b]
        exec_mc[fam], design_sign[fam] = em, ds

    out = {"cases": cases, "decided_state": decided, "summary_primary_fault": summary,
           "exec_mcnemar": exec_mc, "design_sign": design_sign, "O3": o3_out}
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 indep_score17.py <study_dir> <out.json>")
    main(sys.argv[1], sys.argv[2])
