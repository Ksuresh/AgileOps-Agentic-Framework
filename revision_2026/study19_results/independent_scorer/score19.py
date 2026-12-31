#!/usr/bin/env python3
"""Independent scorer for Study 19 (and Study 17 GPT re-check), written from the protocol text only.

Reads raw data only: cases.yaml, calibration/calibration.json, measurements/rep*/*.json, decisions/*.jsonl.
Writes /tmp/indep19/results.json.
"""
import json, glob, os, random, math, sys
from collections import Counter, defaultdict
from math import comb
import yaml

REPO = "/home/claude/agileops-agentic-framework"
OUT = "/tmp/indep19/results.json"
SEED = 1717
NBOOT = 10000

STATES = ["none", "rollback", "patch", "mitigate", "scale"]
STATE_NUM = {s: i for i, s in enumerate(STATES)}
STATE_OF = {
    "No action (observe)": "none",
    "Escalate for evidence/human review": "none",
    "Review scaling policy": "none",
    "Rollback to stable deployment": "rollback",
    "Block release and fix pipeline": "rollback",
    "Patch or block release": "patch",
    "Mitigate and monitor": "mitigate",
    "Scale adjustment": "scale",
}
FAULT_MODS = {"perf", "crash", "vuln", "secret"}


# ---------------------------------------------------------------- oracle
def load_study(folders):
    """Return cases dict id -> info (stratum, fault, design, outcome table)."""
    cases = {}
    for folder in folders:
        cal = json.load(open(f"{folder}/calibration/calibration.json"))
        thr = cal["p95_threshold_ms"]
        cy = yaml.safe_load(open(f"{folder}/cases.yaml"))["cases"]
        for c in cy:
            cid = c["id"]
            fault = bool(FAULT_MODS & set(c["current"])) or c["replicas"] == 5
            reps = []
            for f in sorted(glob.glob(f"{folder}/measurements/rep*/{cid}.json")):
                reps.append(json.load(open(f)))
            assert len(reps) == 2, (cid, len(reps))
            svc = reps[0]["case"]["service"]
            t = thr[svc]
            table = {}
            for a in STATES:
                os_ = [r["outcomes"][a] for r in reps]
                p95s = [o["http"]["latency_p95_ms"] for o in os_]
                errs = [o["http"]["error_rate_pct"] for o in os_]
                if any(p is None for p in p95s):
                    vr = 1
                else:
                    vr = int(sum(p95s) / len(p95s) > t or sum(errs) / len(errs) > 1.0)
                vs = int(any((o["critical_cves_new"] or 0) > 0 or bool(o["secret_in_config"]) for o in os_))
                fp = sum(o["footprint_cpu_m"] for o in os_) / len(os_)
                vc = int(fp > 300.0)
                deliv = all(bool(o["feature_delivered"]) for o in os_)
                table[a] = dict(S=vs, R=vr, C=vc, n=vs + vr + vc, fp=fp, delivered=deliv)
            mn = min(table[a]["n"] for a in STATES)
            o1 = {a for a in STATES if table[a]["n"] == mn}
            keep = {a for a in o1 if table[a]["delivered"]} or o1
            mfp = min(table[a]["fp"] for a in keep)
            o2 = {a for a in keep if table[a]["fp"] == mfp}
            # replicate-wise O1 sets (diagnostic)
            def o1_rep(i):
                v = {}
                for a in STATES:
                    o = reps[i]["outcomes"][a]
                    p = o["http"]["latency_p95_ms"]
                    vr = 1 if p is None else int(p > t or o["http"]["error_rate_pct"] > 1.0)
                    vs = int((o["critical_cves_new"] or 0) > 0 or bool(o["secret_in_config"]))
                    vc = int(o["footprint_cpu_m"] > 300.0)
                    v[a] = vr + vs + vc
                m = min(v.values())
                return {a for a in STATES if v[a] == m}
            num = cid.split("-")[1]
            design = cid[:2] + "-" + num
            cases[cid] = dict(id=cid, stratum=c["stratum"], fault=fault, design=design, slot=c["slot"],
                              table=table, o1=o1, o2=o2, o1min=mn,
                              rep_agree=(o1_rep(0) == o1_rep(1)), current=c["current"], previous=c["previous"])
    return cases


def primary_ids(cases):
    return sorted(cid for cid, c in cases.items() if c["fault"] and c["stratum"] != "S1P")


# ---------------------------------------------------------------- decisions
def read_rows(files):
    rows = []
    for f in files:
        for i, l in enumerate(open(f)):
            l = l.strip()
            if l:
                x = json.loads(l)
                x["_order"] = (f, i)
                rows.append(x)
    return rows


def majority(votes):
    """votes: list of (run, order, state). Majority state; no majority -> lowest-numbered run's state."""
    if not votes:
        return None
    cnt = Counter(s for _, _, s in votes)
    top = max(cnt.values())
    winners = [s for s, k in cnt.items() if k == top]
    if len(winners) == 1:
        return winners[0]
    first = sorted(votes, key=lambda v: (v[0], v[1]))[0]
    return first[2]


def decisions(rows, variant="full", mode="primary"):
    """Return {decider: {case: state}}.
    mode primary: valid rows only (error null and action present); one valid row per key expected.
    mode esc_key: per (decider,case,run) key, valid row if any else escalation (none) vote  [failed run = escalation].
    mode esc_row: every valid row is a vote; every error row adds an escalation (none) vote (literal reading)."""
    byk = defaultdict(list)
    for x in rows:
        if x["variant"] != variant:
            continue
        byk[(x["decider"], x["case"], x["run"])].append(x)
    votes = defaultdict(list)
    for (d, c, r), xs in byk.items():
        valid = [x for x in xs if x["error"] is None and x.get("action")]
        if mode == "primary":
            if valid:
                v = sorted(valid, key=lambda x: x["_order"])[-1]
                votes[(d, c)].append((r, v["_order"], STATE_OF[v["action"]]))
        elif mode == "esc_key":
            if valid:
                v = sorted(valid, key=lambda x: x["_order"])[-1]
                votes[(d, c)].append((r, v["_order"], STATE_OF[v["action"]]))
            else:
                votes[(d, c)].append((r, xs[0]["_order"], "none"))
        elif mode == "esc_row":
            for x in xs:
                if x["error"] is None and x.get("action"):
                    votes[(d, c)].append((r, x["_order"], STATE_OF[x["action"]]))
                else:
                    votes[(d, c)].append((r, x["_order"], "none"))
    out = defaultdict(dict)
    for (d, c), vs in votes.items():
        s = majority(vs)
        if s is not None:
            out[d][c] = s
    return out


def dup_valid_keys(rows):
    k = Counter((x["decider"], x["case"], x["run"]) for x in rows if x["error"] is None and x.get("action"))
    return [kk for kk, n in k.items() if n > 1]


# ---------------------------------------------------------------- statistics
def sign_test(b, w):
    n = b + w
    if n == 0:
        return 1.0
    k = min(b, w)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * ps[i])
        run = max(run, v)
        adj[i] = run
    return adj


def correct(cases, dec, cid, oracle="o1"):
    return int(dec[cid] in cases[cid][oracle])


def design_compare(cases, ids, decA, decB, oracle="o1"):
    """Design-level comparison on executions where both deciders decided."""
    per = defaultdict(lambda: [0, 0, 0])  # A correct, B correct, n
    for cid in ids:
        if cid in decA and cid in decB:
            d = cases[cid]["design"]
            per[d][0] += correct(cases, decA, cid, oracle)
            per[d][1] += correct(cases, decB, cid, oracle)
            per[d][2] += 1
    better = sum(1 for v in per.values() if v[0] > v[1])
    worse = sum(1 for v in per.values() if v[0] < v[1])
    tied = sum(1 for v in per.values() if v[0] == v[1])
    nA = sum(v[0] for v in per.values()); nB = sum(v[1] for v in per.values()); n = sum(v[2] for v in per.values())
    return dict(designs=len(per), executions=n, A_correct=nA, B_correct=nB,
                A_better=better, B_better=worse, tied=tied, p=sign_test(better, worse), _per=dict(per))


def bootstrap(per, seed=SEED, nboot=NBOOT):
    keys = sorted(per)
    rng = random.Random(seed)
    diffs = []
    for _ in range(nboot):
        a = b = n = 0
        for _ in keys:
            v = per[keys[rng.randrange(len(keys))]]
            a += v[0]; b += v[1]; n += v[2]
        diffs.append((a - b) / n if n else 0.0)
    diffs.sort()
    lo = diffs[int(0.025 * nboot)]
    hi = diffs[int(0.975 * nboot) - 1]
    a = sum(v[0] for v in per.values()); b = sum(v[1] for v in per.values()); n = sum(v[2] for v in per.values())
    return dict(diff=(a - b) / n, lo=lo, hi=hi, seed=seed, nboot=nboot,
                note="percentile interval: sorted[250], sorted[9749]")


def mcnemar(cases, ids, decA, decB):
    a_only = b_only = n = 0
    for cid in ids:
        if cid in decA and cid in decB:
            n += 1
            ca = correct(cases, decA, cid); cb = correct(cases, decB, cid)
            a_only += ca and not cb
            b_only += cb and not ca
    return dict(n=n, a_only=a_only, b_only=b_only, p=sign_test(a_only, b_only))


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------- boundary
def boundary(cases, ids, decs, names):
    def prof(c):
        t = c["table"]["none"]
        return t["S"], t["R"], t["C"]
    groups = defaultdict(list)
    for cid in ids:
        c = cases[cid]; S, R, C = prof(c)
        if S:
            groups["SEC-involved"].append(cid)
        elif R or C:
            groups["NON-SEC"].append(cid)
        else:
            groups["P-0"].append(cid)
        tb = c["table"]
        if c["o1min"] >= 1:
            doms = [d for d in "SRC" if tb["none"][d] == 1]
            clearable = [d for d in doms if any(tb[a][d] == 0 for a in STATES)]
            if len(clearable) >= 2:
                groups["CONFLICT"].append(cid)
        if tb["none"]["R"] == 1 and tb["rollback"]["R"] == 0 and tb["rollback"]["S"] == 1:
            groups["RB-SEC-CONFLICT"].append(cid)
    res = {"sizes": {g: dict(executions=len(v), designs=len({cases[x]["design"] for x in v})) for g, v in groups.items()}}
    o1 = {}
    for name in names:
        dec = decs[name]
        o1[name] = {g: dict(correct=sum(correct(cases, dec, x) for x in v if x in dec), n=sum(1 for x in v if x in dec))
                    for g, v in groups.items()}
    res["o1_by_group"] = o1
    meas = {}
    for name in names:
        dec = decs[name]
        unnec = missed = S = R = C = excess = kept = n = 0
        kept_o1_num = kept_o1_den = 0
        for cid in ids:
            if cid not in dec:
                continue
            c = cases[cid]; s = dec[cid]; t = c["table"][s]; n += 1
            if s == "rollback" and "rollback" not in c["o1"]:
                unnec += 1
            if c["o1"] == {"rollback"} and s != "rollback":
                missed += 1
            S += t["S"]; R += t["R"]; C += t["C"]; excess += t["n"] - c["o1min"]
            kept += int(t["delivered"])
            if any(c["table"][a]["delivered"] for a in c["o1"]):
                kept_o1_den += 1
                kept_o1_num += int(s in c["o1"] and t["delivered"])
        meas[name] = dict(n=n, unnecessary_rollbacks=unnec, missed_rollbacks=missed,
                          left_security=S, left_reliability=R, left_cost=C, excess_over_best=excess,
                          feature_kept=kept, feature_kept_O1_among_cases_with_feature_keeping_O1=kept_o1_num,
                          cases_with_feature_keeping_O1=kept_o1_den)
    res["measures"] = meas
    res["n_rollback_only_O1"] = sum(1 for cid in ids if cases[cid]["o1"] == {"rollback"})
    return res


# ---------------------------------------------------------------- main analysis
def analyse(folders, label, full=True):
    cases = load_study(folders)
    ids = primary_ids(cases)
    det = read_rows([f"{f}/decisions/deterministic.jsonl" for f in folders])
    llm = read_rows(sorted(sum([glob.glob(f"{f}/decisions/llm_shard_*.jsonl") for f in folders], [])))
    gpt = read_rows([f"{f}/decisions/gpt_rows.jsonl" for f in folders])
    allrows = det + llm + gpt
    dec = decisions(allrows, "full", "primary")
    dec_ek = decisions(allrows, "full", "esc_key")
    dec_er = decisions(allrows, "full", "esc_row")
    R = {"label": label, "n_primary_executions": len(ids),
         "n_primary_designs": len({cases[c]["design"] for c in ids}),
         "n_all_cases": len(cases),
         "duplicate_valid_keys": [list(k) for k in dup_valid_keys(allrows)],
         "replicate_O1_agreement_all_cases": sum(c["rep_agree"] for c in cases.values()),
         "primary_strata": dict(Counter(cases[c]["stratum"] for c in ids))}
    A = "AAF-14"
    deciders = ["AAF-14", "AAF-15", "PL-B", "PL", "D-Sec-14", "BlockAnyCVE", "D-SRE-14", "D-DevOps-14", "D-FinOps-14",
                "Dominant", "AlwaysRollback", "AlwaysNone", "Canary", "SecGate", "Pipeline", "WSM", "WSM-bonus",
                "Abl-noR1", "Abl-noR2", "Abl-base", "B1-14", "B1-15", "B6-AD", "B6-14E-AD", "B5-AD", "B5-ADR",
                "B6-AD-GPT", "B6-14E-AD-GPT", "B5-AD-GPT", "B5-ADR-GPT",
                "LODO-DevOps", "LODO-SRE", "LODO-FinOps", "LODO-Sec"]
    acc = {}
    for d in deciders:
        dd = dec.get(d, {})
        n = sum(1 for c in ids if c in dd)
        acc[d] = dict(n_decided=n, O1=sum(correct(cases, dd, c) for c in ids if c in dd),
                      O2=sum(correct(cases, dd, c, "o2") for c in ids if c in dd))
    R["accuracy"] = acc
    fams = {
        "H17.1": ["PL-B"],
        "H17.2": ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14", "AlwaysRollback", "Dominant", "BlockAnyCVE"],
        "H17.3": ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD", "B5-AD", "B6-AD"],
        "H17.6": ["AAF-15"],
        "H17.7": ["Canary", "SecGate", "Pipeline"],
        "H17.8": ["LODO-DevOps", "LODO-SRE", "LODO-FinOps", "LODO-Sec"],
        "S17-WSM": ["WSM", "WSM-bonus"],
    }
    F = {}
    for fam, comps in fams.items():
        rs = []
        for comp in comps:
            if comp not in dec:
                rs.append(dict(comparator=comp, missing=True, p=1.0))
                continue
            r = design_compare(cases, ids, dec[A], dec[comp])
            b = bootstrap(r["_per"])
            r = strip(r); r["comparator"] = comp; r["bootstrap"] = b
            rs.append(r)
        ph = holm([r["p"] for r in rs])
        for r, p in zip(rs, ph):
            r["p_holm"] = p
        F[fam] = rs
    R["families"] = F
    # H17.1 agreement
    R["H17.1_state_agreement_PLB_AAF14"] = sum(1 for c in ids if c in dec["PL-B"] and c in dec[A] and dec["PL-B"][c] == dec[A][c])
    # H17.6 on S1+S2
    s12 = [c for c in ids if cases[c]["stratum"] in ("S1", "S2")]
    R["H17.6_S1S2"] = strip(design_compare(cases, s12, dec[A], dec["AAF-15"]))
    R["H17.6_S1S2_execution_mcnemar_AAF15_vs_AAF14"] = mcnemar(cases, s12, dec["AAF-15"], dec[A])
    R["H17.6_execution_mcnemar_AAF15_vs_AAF14"] = mcnemar(cases, ids, dec["AAF-15"], dec[A])
    # execution-level McNemar for H17.3 primary and sensitivities
    for tag, dd in [("primary", dec), ("errors_as_escalation_keylevel", dec_ek), ("errors_as_escalation_rowlevel", dec_er)]:
        rs = []
        for comp in fams["H17.3"]:
            r = mcnemar(cases, ids, dd[A], dd[comp]); r["comparator"] = comp
            r["comp_O1"] = sum(correct(cases, dd[comp], c) for c in ids if c in dd[comp])
            r["AAF_O1_on_same"] = sum(correct(cases, dd[A], c) for c in ids if c in dd[comp])
            rs.append(r)
        ph = holm([r["p"] for r in rs])
        for r, p in zip(rs, ph):
            r["p_holm"] = p
        R[f"H17.3_execution_mcnemar_{tag}"] = rs
        # also design-level under sensitivity
        rs2 = []
        for comp in fams["H17.3"]:
            r = strip(design_compare(cases, ids, dd[A], dd[comp])); r["comparator"] = comp; rs2.append(r)
        ph = holm([r["p"] for r in rs2])
        for r, p in zip(rs2, ph):
            r["p_holm"] = p
        R[f"H17.3_design_{tag}"] = rs2
    # reasoning control
    R["B5-ADR-GPT_vs_B5-AD-GPT_execution"] = mcnemar(cases, ids, dec["B5-ADR-GPT"], dec["B5-AD-GPT"])
    R["B5-ADR_vs_B5-AD_execution"] = mcnemar(cases, ids, dec["B5-ADR"], dec["B5-AD"])
    R["AAF-14_vs_B5-ADR_design"] = strip(design_compare(cases, ids, dec[A], dec["B5-ADR"]))
    R["AAF-14_vs_B5-ADR-GPT_design"] = strip(design_compare(cases, ids, dec[A], dec["B5-ADR-GPT"]))
    return cases, ids, dec, allrows, llm, R


def qwen_coverage(cases, ids, llm, dec):
    qdec = ["AAF-14", "AAF-15", "B5-AD", "B5-ADR", "B6-AD", "B6-14E-AD"]
    case_variants = sorted(set(cid for cid in cases) | set(cid + "-W" for cid in cases))
    # expected variants: from variants listed in the data for full and withheld
    full_ids = sorted(cases)
    w_ids = sorted(set(x["case"] for x in llm if x["variant"] == "withheld"))
    expected = [(d, c, r) for d in qdec for c in full_ids + w_ids for r in (1, 2, 3)]
    valid = set((x["decider"], x["case"], x["run"]) for x in llm if x["error"] is None and x.get("action"))
    missing = [k for k in expected if k not in valid]
    extra = [k for k in valid if k not in set(expected)]
    out = dict(expected=len(expected), n_withheld_variants=len(w_ids), valid=len(valid & set(expected)),
               missing=[list(k) for k in sorted(missing)], extra=[list(k) for k in extra])
    # missing B6-AD keys on full-evidence primary cases
    info = []
    for d, c, r in missing:
        if d == "B6-AD" and c in cases:
            rows = [x for x in llm if x["decider"] == d and x["case"] == c and x["error"] is None and x.get("action")]
            avail = {x["run"]: STATE_OF[x["action"]] for x in rows}
            states = list(avail.values())
            agree = len(set(states)) == 1
            # outcome under each possible state of the missing run
            alt = {}
            for s in STATES:
                vs = [(rr, (0, rr), st) for rr, st in avail.items()] + [(r, (0, r), s)]
                alt[s] = majority(vs)
            maj_now = majority([(rr, (0, rr), st) for rr, st in avail.items()])
            info.append(dict(case=c, missing_run=r, primary=c in ids, available_runs=avail, runs_agree=agree,
                             current_majority=maj_now, current_O1_correct=maj_now in cases[c]["o1"],
                             O1=sorted(cases[c]["o1"]),
                             majority_if_missing_run_were=alt,
                             decision_could_change=len(set(alt.values())) > 1,
                             O1_correctness_could_change=len({v in cases[c]["o1"] for v in alt.values()}) > 1))
    out["missing_B6AD_full"] = info
    return out


def main():
    os.makedirs("/tmp/indep19", exist_ok=True)
    res = {}
    s19 = [f"{REPO}/outcome_study19/measure"]
    cases, ids, dec, allrows, llm, R = analyse(s19, "Study 19")
    R["qwen_coverage"] = qwen_coverage(cases, ids, llm, dec)
    names = ["AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14"]
    R["boundary"] = boundary(cases, ids, dec, names)
    res["study19"] = R
    s17 = [f"{REPO}/outcome_study17a", f"{REPO}/outcome_study17b"]
    cases17, ids17, dec17, _, llm17, R17 = analyse(s17, "Study 17a+17b")
    res["study17"] = R17
    json.dump(res, open(OUT, "w"), indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
