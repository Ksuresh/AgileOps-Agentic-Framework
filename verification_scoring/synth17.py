"""Synthetic Study 17 dataset with predetermined expected outcomes (verification only; no real data).

Builds <out_dir>/{calibration,measurements/rep1,rep2,decisions} in the real file formats, plus
<out_dir>/EXPECTED.json, derived from the DESIGN of the synthetic cases (target oracle sets and designed decisions) with
textbook formulas. It does not import any experiment scoring code.

Usage: python3 verification_scoring/synth17.py /tmp/synth17
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

STATES = ["none", "rollback", "patch", "mitigate", "scale"]
LABEL = {"rollback": "Rollback to stable deployment", "rollback2": "Block release and fix pipeline", "patch": "Patch or block release",
         "mitigate": "Mitigate and monitor", "scale": "Scale adjustment", "none": "No action (observe)",
         "none2": "Review scaling policy", "esc": "Escalate for evidence/human review"}
STATE_OF_LABEL = {LABEL["rollback"]: "rollback", LABEL["rollback2"]: "rollback", LABEL["patch"]: "patch",
                  LABEL["mitigate"]: "mitigate", LABEL["scale"]: "scale", LABEL["none"]: "none", LABEL["none2"]: "none",
                  LABEL["esc"]: "none"}
THR = 100.0


def m(p95, err=0.2, cves=0, secret=False, foot=100.0, delivered=True):
    return {"http": {"latency_p95_ms": p95, "error_rate_pct": err}, "critical_cves_new": cves, "secret_in_config": secret,
            "footprint_cpu_m": foot, "feature_delivered": delivered, "rollout_ok": True, "warmup": {"ready": True}}


OK = dict(p95=50.0)
REL = dict(p95=150.0)
SEC = dict(p95=50.0, cves=1)
COST = dict(p95=50.0, foot=500.0)

# pattern -> per state (rep1 kwargs, rep2 kwargs), plus the designed (expected) O1 / O2 sets
PATTERNS = {
    # unique best: rollback
    "P_RB": ({"none": (REL, REL), "rollback": (OK, OK), "patch": (REL, REL), "mitigate": (REL, REL),
              "scale": (dict(p95=150.0, foot=500.0),) * 2},
             ["rollback"], ["rollback"]),
    # three-way tie at 0 violations; O2: delivered first, then lowest footprint -> patch
    "P_TIE": ({"none": (SEC, SEC), "rollback": (dict(p95=50.0, delivered=False),) * 2, "patch": (OK, OK),
               "mitigate": (dict(p95=50.0, foot=150.0),) * 2, "scale": (dict(p95=50.0, cves=1, foot=500.0),) * 2},
              ["mitigate", "patch", "rollback"], ["patch"]),
    # all five tie at one violation (non-discriminating); O2 all five (identical delivered/footprint)
    "P_ALL": ({s: (REL, REL) for s in STATES}, STATES, STATES),
    # averaging and boundaries: none p95 90/120 -> mean 105 > 100 (violation); patch err 1.5/0.4 -> mean 0.95 (no
    # violation); mitigate CVE in one replicate only (security violation if ANY replicate); scale footprint 290/310 ->
    # mean 300, not > 300 (no violation); rollback err 5 (violation)
    "P_AVG": ({"none": (dict(p95=90.0), dict(p95=120.0)), "rollback": (dict(p95=50.0, err=5.0),) * 2,
               "patch": (dict(p95=50.0, err=1.5), dict(p95=50.0, err=0.4)),
               "mitigate": (dict(p95=50.0, cves=1), dict(p95=50.0, cves=0)),
               "scale": (dict(p95=50.0, foot=290.0), dict(p95=50.0, foot=310.0))},
              ["patch", "scale"], ["patch"]),
    # missing p95 in BOTH replicates of 'none' -> reliability violation; patch best
    "P_NULL": ({"none": (dict(p95=None), dict(p95=None)), "rollback": (REL, REL), "patch": (OK, OK), "mitigate": (REL, REL),
                "scale": (REL, REL)}, ["patch"], ["patch"]),
}
# AMBIGUITY probe (not predetermined): p95 missing in ONE replicate only for the otherwise unique best state
AMBIG = {"P_PARTNULL": {"none": (REL, REL), "rollback": (REL, REL), "patch": (dict(p95=None), dict(p95=50.0)),
                        "mitigate": (REL, REL), "scale": (REL, REL)}}

# designs: (number, stratum, previous, current, replicas, pattern NEW, pattern ANCHOR)
DESIGNS = [(1, "S1", ["vuln"], ["perf", "feature"], 1, "P_RB", "P_RB"),
           (2, "S1", ["vuln"], ["crash", "feature"], 1, "P_RB", "P_TIE"),
           (3, "S2", ["perf"], ["perf", "feature"], 1, "P_TIE", "P_TIE"),
           (4, "S2", ["perf"], ["perf", "feature"], 1, "P_AVG", "P_RB"),
           (5, "S4", [], ["vuln", "feature"], 1, "P_TIE", "P_AVG"),
           (6, "S4", [], ["vuln", "feature"], 1, "P_RB", "P_NULL"),
           (7, "S4", [], ["feature"], 5, "P_AVG", "P_TIE"),
           (8, "S1", ["vuln"], ["perf", "feature"], 1, "P_ALL", "P_RB"),
           (9, "S2", ["perf"], ["perf", "feature"], 1, "P_RB", "P_RB"),
           (10, "S4", [], ["secret", "feature"], 1, "P_TIE", "P_NULL"),
           (11, "S1", ["vuln"], ["crash", "feature"], 1, "P_ALL", "P_AVG"),
           (12, "S4", [], ["vuln", "feature"], 1, "P_RB", "P_TIE"),
           (13, "S1P", ["vuln"], ["perf", "feature"], 1, "P_RB", "P_RB"),       # supplementary S1P: not primary
           (14, "S4", [], ["feature"], 1, "P_ALL", "P_ALL")]                     # healthy control: not a fault case


def build_cases():
    cases = {}
    for n, st, prev, cur, reps, pn, pa in DESIGNS:
        for slot, pat in (("N", pn), ("A", pa)):
            cid = f"SY{slot}-{n:02d}"
            cases[cid] = {"case": {"id": cid, "service": "svcA", "stratum": st, "previous": prev, "current": cur,
                                   "replicas": reps, "sample": None, "slot": "NEW" if slot == "N" else "ANCHOR"}, "pattern": pat,
                          "design": f"SY-{n:02d}", "primary": st != "S1P" and (bool({"perf", "crash", "vuln", "secret"} & set(cur)) or reps >= 5),
                          "fault": bool({"perf", "crash", "vuln", "secret"} & set(cur)) or reps >= 5}
    return cases


def ambig_cases():
    cases = {}
    cases["SYN-15"] = {"case": {"id": "SYN-15", "service": "svcA", "stratum": "S4", "previous": [], "current": ["vuln", "feature"],
                                "replicas": 1, "sample": None, "slot": "NEW"}, "pattern": "P_PARTNULL", "design": "SY-15",
                       "primary": True, "fault": True, "ambiguous": True}
    return cases


def write_ambig(out: Path):
    """Separate probe study: one fault case where the best action's p95 is missing in one replicate only."""
    cases = ambig_cases()
    (out / "calibration").mkdir(parents=True, exist_ok=True)
    (out / "calibration" / "calibration.json").write_text(json.dumps({"p95_threshold_ms": {"svcA": THR}}))
    pat = AMBIG["P_PARTNULL"]
    for rep in (1, 2):
        (out / "measurements" / f"rep{rep}").mkdir(parents=True, exist_ok=True)
        outcomes = {s: m(**pat[s][rep - 1]) for s in STATES}
        (out / "measurements" / f"rep{rep}" / "SYN-15.json").write_text(json.dumps({"case": cases["SYN-15"]["case"], "rep": f"rep{rep}",
                                                                                     "snapshot": outcomes["none"], "outcomes": outcomes}))
    (out / "decisions").mkdir(exist_ok=True)
    (out / "decisions" / "deterministic.jsonl").write_text(json.dumps({"decider": "AAF-14", "case": "SYN-15", "action": LABEL["patch"], "error": None}))
    (out / "EXPECTED.json").write_text(json.dumps({"ambiguity_probe": "SYN-15: patch p95 missing in rep1 only; protocol silent; compare implementations"}))


def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def exact_two_sided(x, y):
    d = x + y
    if d == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(d, k) for k in range(min(x, y) + 1)) / 2 ** d)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def main(out: Path):
    cases = build_cases()
    (out / "calibration").mkdir(parents=True, exist_ok=True)
    (out / "calibration" / "calibration.json").write_text(json.dumps({"p95_threshold_ms": {"svcA": THR}}))
    for rep in (1, 2):
        (out / "measurements" / f"rep{rep}").mkdir(parents=True, exist_ok=True)
    for cid, c in cases.items():
        pat = PATTERNS[c["pattern"]][0]
        for rep in (1, 2):
            outcomes = {s: m(**pat[s][rep - 1 if len(pat[s]) > 1 else 0]) for s in STATES}
            doc = {"case": c["case"], "rep": f"rep{rep}", "snapshot": outcomes["none"], "outcomes": outcomes}
            (out / "measurements" / f"rep{rep}" / f"{cid}.json").write_text(json.dumps(doc))

    def o1(cid):
        return PATTERNS[cases[cid]["pattern"]][1]

    primary = sorted(c for c in cases if cases[c]["primary"] and not cases[c].get("ambiguous"))

    # ---- designed decisions: correct -> first O1 state; wrong -> first state not in O1 (P_ALL cases are always correct)
    def right(cid):
        return o1(cid)[0]

    def wrong(cid):
        alt = [s for s in STATES if s not in o1(cid)]
        return alt[0] if alt else o1(cid)[0]

    wrong_sets = {"AAF-14": {"SYA-12"}, "AAF-15": {"SYA-12", "SYN-01", "SYA-01"},
                  "D-DevOps-14": {f"SYN-{i:02d}" for i in range(1, 7)},
                  "D-SRE-14": {f"SY{s}-{i:02d}" for i in range(1, 5) for s in "NA"},
                  "D-FinOps-14": {"SYN-03", "SYA-09"}, "D-Sec-14": {"SYA-12"}, "PL-B": {"SYN-02", "SYA-12"},
                  "Canary": {f"SY{s}-{i:02d}" for i in (3, 5, 7, 10, 12) for s in "NA"}, "SecGate": set(),
                  "B5-AD-GPT": {f"SYN-{i:02d}" for i in range(1, 13)}, "B6-AD-GPT": set(), "B6-14E-AD-GPT": {"SYN-04"},
                  "B6-AD": {f"SYA-{i:02d}" for i in range(1, 11)}, "B6-14E-AD": {"SYN-05", "SYA-05"}}
    det_rows, llm_rows = [], []
    decided = {}
    all_ids = sorted(c for c in cases if not cases[c].get("ambiguous"))
    for d, ws in wrong_sets.items():
        decided[d] = {}
        for cid in all_ids:
            st = wrong(cid) if cid in ws else right(cid)
            decided[d][cid] = st
            lab = LABEL[st]
            if d in ("AAF-14", "AAF-15", "B6-AD", "B6-14E-AD"):           # Qwen arms: three identical runs
                for run in (1, 2, 3):
                    llm_rows.append({"decider": d, "case": cid, "variant": "full", "run": run, "action": lab, "error": None})
            elif d.endswith("-GPT"):
                llm_rows.append({"decider": d, "case": cid, "variant": "full", "run": 1, "action": lab, "error": None})
            else:
                det_rows.append({"decider": d, "case": cid, "action": lab, "error": None})
    # fixed policies with real constant labels
    for cid in all_ids:
        det_rows.append({"decider": "AlwaysRollback", "case": cid, "action": LABEL["rollback"], "error": None})
        det_rows.append({"decider": "BlockAnyCVE", "case": cid, "action": LABEL["patch"], "error": None})
        det_rows.append({"decider": "Pipeline", "case": cid, "action": LABEL["rollback2"], "error": None})
    decided["AlwaysRollback"] = {c: "rollback" for c in all_ids}
    decided["BlockAnyCVE"] = {c: "patch" for c in all_ids}
    decided["Pipeline"] = {c: "rollback" for c in all_ids}
    # Dominant deliberately MISSING (family p = 1)

    # B5-AD (Qwen, three runs): majority-rule probes on specific cases; elsewhere three correct runs
    probes = {
        "SYN-01": [(1, LABEL["rollback"]), (2, LABEL["rollback"]), (3, LABEL["patch"])],            # majority rollback
        "SYA-01": [(1, LABEL["mitigate"]), (2, LABEL["patch"]), (3, LABEL["rollback"])],            # no majority -> run 1: mitigate
        "SYN-03": [(1, None), (2, LABEL["patch"]), (3, LABEL["none"])],                             # run1 failed; 1-1 -> run 2: patch
        "SYA-03": [(1, None), (2, None), (3, None)],                                                # all failed -> no decision
        "SYN-09": [(1, LABEL["rollback2"]), (2, LABEL["rollback"]), (3, LABEL["patch"])],           # two labels -> rollback state
        "SYA-09": [(1, LABEL["esc"]), (2, LABEL["none2"]), (3, LABEL["rollback"])],                 # esc + review -> none (2 of 3)
    }
    expect_b5 = {"SYN-01": "rollback", "SYA-01": "mitigate", "SYN-03": "patch", "SYA-03": None, "SYN-09": "rollback",
                 "SYA-09": "none"}
    decided["B5-AD"] = {}
    for cid in all_ids:
        runs = probes.get(cid, [(r, LABEL[right(cid)]) for r in (1, 2, 3)])
        for run, lab in runs:
            llm_rows.append({"decider": "B5-AD", "case": cid, "variant": "full", "run": run, "action": lab,
                             "error": None if lab else "model call failed"})
        decided["B5-AD"][cid] = expect_b5.get(cid, right(cid))
    # rows that must be ignored: withheld/no-baseline variants and a wrong decision under -W
    for cid in all_ids[:4]:
        det_rows.append({"decider": "D-SRE-14", "case": cid + "-W", "action": LABEL["esc"], "error": None})
        det_rows.append({"decider": "PL-B", "case": cid + "-NB", "action": LABEL["scale"], "error": None})

    (out / "decisions").mkdir(exist_ok=True)
    (out / "decisions" / "deterministic.jsonl").write_text("\n".join(json.dumps(r) for r in det_rows))
    half = len(llm_rows) // 2
    (out / "decisions" / "llm_shard_00.jsonl").write_text("\n".join(json.dumps(r) for r in llm_rows[:half]))
    (out / "decisions" / "llm_shard_01.jsonl").write_text("\n".join(json.dumps(r) for r in llm_rows[half:]))

    # ---- expected values (from the design, textbook formulas)
    corr = {d: {c: (st in o1(c)) for c, st in dd.items() if st is not None} for d, dd in decided.items()}
    exp = {"primary_cases": primary, "n_primary": len(primary),
           "cases": {c: {"O1": sorted(o1(c)), "O2": sorted(PATTERNS[cases[c]["pattern"]][2]), "fault": cases[c]["fault"],
                         "primary": cases[c]["primary"], "design": cases[c]["design"], "discriminating": len(o1(c)) < 5}
                     for c in all_ids},
           "decided_state": decided, "summary_primary_fault": {}, "exec_mcnemar": {}, "design_sign": {}}
    for d in decided:
        got = [c for c in primary if c in corr[d]]
        k = sum(corr[d][c] for c in got)
        o2 = sum(decided[d][c] in PATTERNS[cases[c]["pattern"]][2] for c in got)
        exp["summary_primary_fault"][d] = {"n": len(got), "O1": k, "O2": o2, "O1_wilson95_pct": wilson(k, len(got)),
                                           "O2_wilson95_pct": wilson(o2, len(got))}
    fams = {"H17_1": ("AAF-14", ["PL-B"], False), "H17_2": ("AAF-14", ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14",
                                                                        "AlwaysRollback", "Dominant", "BlockAnyCVE"], True),
            "H17_3": ("AAF-14", ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD", "B5-AD", "B6-AD"], True),
            "H17_6": ("AAF-15", ["AAF-14"], False), "H17_7": ("AAF-14", ["Canary", "SecGate", "Pipeline"], True)}
    for fam, (a, others, adj) in fams.items():
        ex, ds = {}, {}
        for b in others:
            if b not in corr:
                ex[b] = {"missing": True, "a_only": 0, "b_only": 0, "p_exact": 1.0}
                ds[b] = {"missing": True, "designs_a_better": 0, "designs_b_better": 0, "p_exact": 1.0}
                continue
            common = [c for c in primary if c in corr[a] and c in corr[b]]
            x = sum(corr[a][c] and not corr[b][c] for c in common)
            y = sum(corr[b][c] and not corr[a][c] for c in common)
            ex[b] = {"a_only": x, "b_only": y, "p_exact": exact_two_sided(x, y)}
            per = {}
            for c in common:
                per[cases[c]["design"]] = per.get(cases[c]["design"], 0) + int(corr[a][c]) - int(corr[b][c])
            pos, neg = sum(v > 0 for v in per.values()), sum(v < 0 for v in per.values())
            ds[b] = {"designs_a_better": pos, "designs_b_better": neg, "p_exact": exact_two_sided(pos, neg)}
        for tab in (ex, ds):
            hp = holm([v["p_exact"] for v in tab.values()]) if adj else [None] * len(tab)
            for (b, v), p in zip(tab.items(), hp):
                v["p_holm"] = p
        exp["exec_mcnemar"][fam], exp["design_sign"][fam] = ex, ds
    # O3 (Amendment 22): strict lexicographic over binary (security, reliability, cost) violations; ties accepted
    order_name = {"S": "security", "R": "reliability", "C": "cost"}
    exp["O3"] = {}
    for c in all_ids:
        pat = PATTERNS[cases[c]["pattern"]][0]
        viol = {}
        for s in STATES:
            r1, r2 = (pat[s] if len(pat[s]) > 1 else (pat[s][0], pat[s][0]))
            ms = [m(**r1), m(**r2)]
            p95s = [x["http"]["latency_p95_ms"] for x in ms]
            p95 = None if all(v is None for v in p95s) else sum(v for v in p95s if v is not None) / sum(v is not None for v in p95s)
            err = sum(x["http"]["error_rate_pct"] for x in ms) / 2
            viol[s] = {"reliability": p95 is None or p95 > THR or err > 1.0,
                       "security": any(x["critical_cves_new"] > 0 or x["secret_in_config"] for x in ms),
                       "cost": sum(x["footprint_cpu_m"] for x in ms) / 2 > 300.0}
        exp["cases"][c]["violations"] = viol
        exp["O3"][c] = {}
        for code in ("SRC", "SCR", "RSC", "RCS", "CSR", "CRS"):
            key = lambda s: tuple(int(viol[s][order_name[ch]]) for ch in code)
            best = min(key(s) for s in STATES)
            exp["O3"][c][f"O3-{code}"] = sorted(s for s in STATES if key(s) == best)
    (out / "EXPECTED.json").write_text(json.dumps(exp, indent=1))
    print(f"synthetic study written to {out}: {len(cases)} cases, {len(primary)} primary, "
          f"{len(det_rows)} deterministic rows, {len(llm_rows)} LLM rows")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "ambig":
        write_ambig(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
