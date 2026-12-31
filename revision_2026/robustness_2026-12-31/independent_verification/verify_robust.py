"""Independent verifier for the post hoc robustness exercise (SPEC.md R-a..R-f).
Written without reading robustness_x.py / results.json."""
import json, math, random, itertools
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/claude/agileops-agentic-framework")
APPS = {"OB": ROOT / "outcome_study17a", "SS": ROOT / "outcome_study17b", "OT": ROOT / "outcome_study19/measure"}
STATES = ("none", "rollback", "patch", "mitigate", "scale")
STATE_OF = {"Rollback to stable deployment": "rollback", "Block release and fix pipeline": "rollback", "Patch or block release": "patch",
            "Mitigate and monitor": "mitigate", "Scale adjustment": "scale", "No action (observe)": "none",
            "Review scaling policy": "none", "Escalate for evidence/human review": "none"}
FAULT_MODS = {"perf", "crash", "vuln", "secret"}
EXPERTS = ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14"]
FIXED = ["AlwaysRollback", "Dominant", "BlockAnyCVE"]
LLM = ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD", "B5-AD", "B6-AD"]
INDUSTRY = ["Canary", "SecGate", "Pipeline"]
LODO = ["LODO-DevOps", "LODO-SRE", "LODO-FinOps", "LODO-Sec"]
WSMF = ["WSM", "WSM-bonus"]
HEADLINE = ["AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE", "PL-B", "D-SRE-14", "D-DevOps-14", "D-FinOps-14",
            "AlwaysRollback", "Dominant", "Canary", "SecGate", "Pipeline", "WSM", "WSM-bonus", "B5-AD", "B6-AD", "B6-14E-AD",
            "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD-GPT", "AlwaysNone"]
BOOT_PAIRS = [("AAF-14", "D-Sec-14"), ("AAF-14", "BlockAnyCVE"), ("AAF-14", "D-SRE-14"), ("AAF-15", "D-Sec-14"), ("Abl-noR1", "D-Sec-14")]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------- raw loading ----------------
def load_meas():
    """case key 'APP:cid' -> dict(case, thr, reps=[outcomes dict per replicate])"""
    out = {}
    for app, here in APPS.items():
        thr = json.loads((here / "calibration/calibration.json").read_text())["p95_threshold_ms"]
        reps = defaultdict(list)
        for p in sorted((here / "measurements").glob("rep*/*.json")):
            d = json.loads(p.read_text())
            reps[d["case"]["id"]].append(d)
        for cid, ds in reps.items():
            case = ds[0]["case"]
            out[f"{app}:{cid}"] = {"app": app, "cid": cid, "case": case, "thr": thr[case["service"]],
                                   "reps": [d["outcomes"] for d in ds],
                                   "design": app + "-" + cid.split("-")[0][:2] + "-" + cid.split("-")[1]}
    return out


def maj_state(runs):
    runs = sorted((r, a) for r, a in runs if a)
    if not runs:
        return None
    c = Counter(STATE_OF.get(a) for _, a in runs).most_common()
    if len(c) == 1 or c[0][1] > c[1][1]:
        return c[0][0]
    return STATE_OF.get(runs[0][1])


def load_dec():
    """decider -> case key -> state"""
    raw = defaultdict(lambda: defaultdict(list))
    for app, here in APPS.items():
        dd = here / "decisions"
        for f in [dd / "deterministic.jsonl", *sorted(dd.glob("llm_shard_*.jsonl")), dd / "gpt_rows.jsonl", dd / "b3_derived.jsonl"]:
            if not f.exists():
                continue
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("error") is None and r.get("action"):
                    raw[r["decider"]][f"{app}:{r['case']}"].append((r.get("run", 0), r["action"]))
    return {d: {c: maj_state(xs) for c, xs in cs.items()} for d, cs in raw.items()}


# ---------------- oracle ----------------
def summarise_action(ms, p95_max, e, c):
    p95 = mean([m["http"]["latency_p95_ms"] for m in ms])
    err = mean([m["http"]["error_rate_pct"] for m in ms])
    sec = any(m["critical_cves_new"] > 0 or m["secret_in_config"] for m in ms)
    foot = mean([m["footprint_cpu_m"] for m in ms])
    rel = bool(p95 is None or p95 > p95_max or err > e)
    return {"vec": (int(rel), int(sec), int(foot > c)), "delivered": all(m["feature_delivered"] for m in ms), "foot": foot}


def acts_for(M, f=2.0, e=1.0, c=300.0, swap=()):
    p95_max = f * M["thr"] / 2.0
    acts = {}
    for a in STATES:
        src = "none" if a in swap else a
        acts[a] = summarise_action([r[src] for r in M["reps"]], p95_max, e, c)
    return acts


def o1_of(acts):
    nv = {a: sum(x["vec"]) for a, x in acts.items()}
    b = min(nv.values())
    return {a for a in acts if nv[a] == b}


def o2_of(acts, o1):
    key = lambda a: (not acts[a]["delivered"], acts[a]["foot"])
    m = min(key(a) for a in o1)
    return {a for a in o1 if key(a) == m}


def pareto(acts, feature=False):
    vec = {a: x["vec"] + ((int(not x["delivered"]),) if feature else ()) for a, x in acts.items()}
    return {a for a in acts if not any(all(vb <= va for vb, va in zip(vec[b], vec[a])) and vec[b] != vec[a] for b in acts)}


def reps_agree(M):
    p95_max = M["thr"]
    sets = []
    for r in M["reps"]:
        nv = {}
        for a in STATES:
            m = r[a]
            nv[a] = int(m["http"]["latency_p95_ms"] is None or m["http"]["latency_p95_ms"] > p95_max or m["http"]["error_rate_pct"] > 1.0) \
                + int(m["critical_cves_new"] > 0 or m["secret_in_config"]) + int(m["footprint_cpu_m"] > 300.0)
        sets.append(sorted(a for a in nv if nv[a] == min(nv.values())))
    return len(sets) == 2 and sets[0] == sets[1]


# ---------------- statistics ----------------
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def sign_test(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(pos, neg) + 1)) / 2 ** n)


def correct_map(dec, ids, sets):
    """decider -> {case: bool} using sets[case] (set of acceptable states)"""
    return {d: {c: (acts[c] in sets[c]) for c in ids if acts.get(c) is not None} for d, acts in dec.items()}


def design_test(cm, a, b, ids, design):
    if a not in cm or b not in cm:
        return {"missing": True, "p_exact": 1.0, "n_designs": 0}
    per, seen = defaultdict(int), set()
    for i in ids:
        if i in cm[a] and i in cm[b]:
            per[design[i]] += int(cm[a][i]) - int(cm[b][i])
            seen.add(design[i])
    pos = sum(v > 0 for v in per.values()); neg = sum(v < 0 for v in per.values())
    return {"a_better": pos, "b_better": neg, "tied": len(seen) - pos - neg, "n_designs": len(seen), "p_exact": sign_test(pos, neg)}


def family(cm, a, others, ids, design, adjust=True):
    res = {b: design_test(cm, a, b, ids, design) for b in others}
    if adjust:
        for b, p in zip(res, holm([r["p_exact"] for r in res.values()])):
            res[b]["p_holm"] = p
    return res


def all_tests(cm, ids, design):
    return {"H17_1_PL-B": family(cm, "AAF-14", ["PL-B"], ids, design, adjust=False),
            "H17_2": family(cm, "AAF-14", EXPERTS + FIXED, ids, design),
            "H17_3": family(cm, "AAF-14", LLM, ids, design),
            "H17_6": family(cm, "AAF-15", ["AAF-14"], ids, design, adjust=False),
            "H17_7": family(cm, "AAF-14", INDUSTRY, ids, design),
            "H17_8": family(cm, "AAF-14", LODO, ids, design),
            "WSM": family(cm, "AAF-14", WSMF, ids, design)}


def boot(cm, a, b, ids, design, B=10000):
    ids = [i for i in ids if i in cm[a] and i in cm[b]]
    by = defaultdict(list)
    for i in ids:
        by[design[i]].append(int(cm[a][i]) - int(cm[b][i]))
    keys = sorted(by)
    rng = random.Random(1717)
    est = sum(sum(v) for v in by.values()) / len(ids)
    bs = []
    for _ in range(B):
        pick = [by[keys[rng.randrange(len(keys))]] for _ in keys]
        bs.append(sum(sum(p) for p in pick) / sum(len(p) for p in pick))
    bs.sort()
    return {"diff": est, "ci95": [bs[int(0.025 * B)], bs[int(0.975 * B) - 1]], "n_designs": len(keys)}


def boots(cm, ids, design):
    return {f"{a}_minus_{b}": boot(cm, a, b, ids, design) for a, b in BOOT_PAIRS}


def counts(cm, ids):
    return {d: {"n": sum(1 for i in ids if i in v), "k": sum(v[i] for i in ids if i in v)} for d, v in sorted(cm.items())}


def block(dec, ids, design, o1, o2=None):
    cm1 = correct_map(dec, ids, o1)
    out = {"n_exec": len(ids), "n_designs": len({design[i] for i in ids}), "O1": counts(cm1, ids)}
    if o2 is not None:
        out["O2"] = counts(correct_map(dec, ids, o2), ids)
    out["tests"] = all_tests(cm1, ids, design)
    out["bootstraps"] = boots(cm1, ids, design)
    return out


def main():
    M = load_meas()
    dec = load_dec()
    design = {k: v["design"] for k, v in M.items()}
    base = {k: acts_for(v) for k, v in M.items()}
    O1 = {k: o1_of(a) for k, a in base.items()}
    O2 = {k: o2_of(base[k], O1[k]) for k in base}
    fault = sorted(k for k, v in M.items() if (FAULT_MODS & set(v["case"]["current"]) or int(v["case"]["replicas"]) >= 5)
                   and v["case"].get("stratum") != "S1P")
    res = {"primary": {"n": len(fault), "per_app": dict(Counter(M[k]["app"] for k in fault)),
                       "n_designs": len({design[k] for k in fault})}}
    res["primary"]["block"] = block(dec, fault, design, O1, O2)

    # R-a
    ra = [k for k in fault if M[k]["app"] != "OB"]
    res["R_a"] = block(dec, ra, design, O1, O2)

    # R-b
    rb = {}
    for f, e, c in itertools.product([1.5, 2.0, 3.0], [0.5, 1.0, 2.0], [200, 300, 400]):
        o = {k: o1_of(acts_for(M[k], f, e, c)) for k in fault}
        cm = correct_map(dec, fault, o)
        rb[f"{f}_{e}_{c}"] = counts(cm, fault)
    res["R_b"] = {"settings": rb}
    acc = lambda s, d: s[d]["k"] / s[d]["n"] if s.get(d, {}).get("n") else None
    res["R_b"]["minmax"] = {d: {"min": min(s[d]["k"] for s in rb.values()), "max": max(s[d]["k"] for s in rb.values()),
                                "min_acc": round(min(acc(s, d) for s in rb.values()), 4), "max_acc": round(max(acc(s, d) for s in rb.values()), 4)}
                            for d in HEADLINE if d in dec}
    res["R_b"]["AAF14_vs"] = {d: {"ge": sum(acc(s, "AAF-14") >= acc(s, d) for s in rb.values()),
                                  "gt": sum(acc(s, "AAF-14") > acc(s, d) for s in rb.values()),
                                  "ge_counts": sum(s["AAF-14"]["k"] >= s[d]["k"] for s in rb.values()),
                                  "gt_counts": sum(s["AAF-14"]["k"] > s[d]["k"] for s in rb.values())}
                              for d in HEADLINE if d in dec and d != "AAF-14"}
    res["R_b"]["AAF15_vs_DSec"] = {"ge": sum(s["AAF-15"]["k"] >= s["D-Sec-14"]["k"] for s in rb.values()),
                                   "gt": sum(s["AAF-15"]["k"] > s["D-Sec-14"]["k"] for s in rb.values())}

    # R-c
    rc = [k for k in fault if reps_agree(M[k])]
    res["R_c"] = {"retained_per_app": dict(Counter(M[k]["app"] for k in rc))} | block(dec, rc, design, O1, O2)

    # R-d
    D1 = {s: 0.2 for s in STATES}
    D2 = {"none": 3 / 8, "rollback": 2 / 8, "patch": 1 / 8, "mitigate": 1 / 8, "scale": 1 / 8}
    rd = {}
    for name, P in (("d1", D1), ("d2", D2)):
        rd[name] = {}
        for oname, OS in (("O1", O1), ("O2", O2)):
            grp = {"pooled": fault, **{a: [k for k in fault if M[k]["app"] == a] for a in APPS}}
            rd[name][oname] = {}
            for g, ids in grp.items():
                ps = [sum(P[s] for s in OS[k]) for k in ids]
                E = sum(ps); V = sum(p * (1 - p) for p in ps)
                rd[name][oname][g] = {"n": len(ids), "expected": round(E, 4), "sd": round(math.sqrt(V), 4),
                                      "ci95": [round(E - 1.96 * math.sqrt(V), 4), round(E + 1.96 * math.sqrt(V), 4)]}
    res["R_d"] = rd

    # R-e
    P1 = {k: pareto(base[k]) for k in fault}
    P2 = {k: pareto(base[k], True) for k in fault}
    assert all(O1[k] <= P1[k] for k in fault)
    res["R_e"] = {}
    for nm, P in (("e1", P1), ("e2", P2)):
        sz = Counter(len(P[k]) for k in fault)
        b = block(dec, fault, design, P)
        res["R_e"][nm] = {"size_distribution": dict(sorted(sz.items())), "mean_size": sum(len(P[k]) for k in fault) / len(fault),
                          "total_size": sum(len(P[k]) for k in fault),
                          "n_larger_than_O1": sum(len(P[k]) > len(O1[k]) for k in fault), "n_O1_not_subset": sum(not (O1[k] <= P[k]) for k in fault)} | b
    res["R_e"]["O1_size_distribution"] = dict(sorted(Counter(len(O1[k]) for k in fault).items()))

    # R-f
    rf = {}
    for var in ("both", "patch", "mitigate"):
        rf[var] = {}
        for q in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            fp = q if var in ("both", "patch") else 0.0
            fm = q if var in ("both", "mitigate") else 0.0
            exp_sets = {}
            for k in fault:
                real = []
                for pf in (False, True):
                    for mf in (False, True):
                        w = (fp if pf else 1 - fp) * (fm if mf else 1 - fm)
                        if w == 0:
                            continue
                        swap = tuple(x for x, on in (("patch", pf), ("mitigate", mf)) if on)
                        real.append((w, o1_of(acts_for(M[k], swap=swap))))
                exp_sets[k] = real
            ex = {}
            for d, acts in dec.items():
                got = [k for k in fault if acts.get(k) is not None]
                if not got:
                    continue
                val = sum(sum(w for w, s in exp_sets[k] if acts[k] in s) for k in got)
                ex[d] = {"n": len(got), "expected": val, "acc": val / len(got)}
            diffs = {}
            for a in ("AAF-14", "AAF-15", "Abl-noR1"):
                for b in ("D-Sec-14", "BlockAnyCVE"):
                    diffs[f"{a}_minus_{b}"] = {"count": ex[a]["expected"] - ex[b]["expected"], "acc": ex[a]["acc"] - ex[b]["acc"]}
            rf[var][str(q)] = {"deciders": ex, "diffs": diffs}
    res["R_f"] = rf
    Path("/home/claude/indep_robust/results_indep.json").write_text(json.dumps(res, indent=1, default=lambda o: sorted(o)))
    # console summary
    pb = res["primary"]["block"]["O1"]
    print("primary", res["primary"]["n"], res["primary"]["per_app"], res["primary"]["n_designs"])
    print({d: pb[d]["k"] for d in ["AAF-14", "AAF-15", "Abl-noR1", "D-Sec-14", "BlockAnyCVE"]})


if __name__ == "__main__":
    main()
