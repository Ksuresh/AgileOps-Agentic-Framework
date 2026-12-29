import json, glob, collections, re, sys
R = "/home/claude/agileops-agentic-framework"
STATE_OF = {"Rollback to stable deployment": "rollback", "Block release and fix pipeline": "rollback", "Patch or block release": "patch",
            "Mitigate and monitor": "mitigate", "Scale adjustment": "scale", "No action (observe)": "none",
            "Review scaling policy": "none", "Escalate for evidence/human review": "none"}
ACTS = ["none", "rollback", "patch", "mitigate", "scale"]
DOM = ["S", "R", "C"]
anom = []

def m(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs)/len(xs) if xs else None

cases = {}; dec = collections.defaultdict(dict)
for app in "ab":
    base = f"{R}/outcome_study17{app}"
    cal = json.load(open(f"{base}/calibration/calibration.json"))
    thr = cal["p95_threshold_ms"]
    reps = collections.defaultdict(list)
    for p in sorted(glob.glob(f"{base}/measurements/rep*/*.json")):
        d = json.load(open(p)); reps[d["case"]["id"]].append(d)
    for cid, ds in reps.items():
        c = ds[0]["case"]
        for d in ds[1:]:
            if d["case"] != c: anom.append(f"{cid}: case dict differs across replicates")
        svc = c.get("service")
        if svc not in thr: anom.append(f"{cid}: service {svc} not in calibration thresholds")
        acts = {}
        for a in ACTS:
            ms = [d["outcomes"][a] for d in ds]
            p95 = m([x["http"]["latency_p95_ms"] for x in ms])
            err = m([x["http"]["error_rate_pct"] for x in ms])
            if err is None: anom.append(f"{cid}/{a}: all error_rate None")
            Rv = p95 is None or p95 > thr[svc] or (err is not None and err > 1.0)
            Sv = any((x["critical_cves_new"] or 0) > 0 or bool(x["secret_in_config"]) for x in ms)
            foot = m([x["footprint_cpu_m"] for x in ms])
            Cv = foot is not None and foot > 300
            if foot is None: anom.append(f"{cid}/{a}: footprint all None")
            acts[a] = {"S": int(Sv), "R": int(Rv), "C": int(Cv), "n": int(Sv)+int(Rv)+int(Cv),
                       "kept": all(x["feature_delivered"] for x in ms)}
        best = min(v["n"] for v in acts.values())
        o1 = sorted(a for a in ACTS if acts[a]["n"] == best)
        cur = c.get("current", [])
        primary = (any(k in cur for k in ("perf", "crash", "vuln", "secret")) or (c.get("replicas") or 0) >= 5) and c.get("stratum") != "S1P"
        mm = re.match(r"^([A-Z]{2})[A-Z]-(\d+)$", cid)
        design = f"{mm.group(1)}-{mm.group(2)}" if mm else cid
        if not mm: anom.append(f"{cid}: id does not match design pattern")
        vn = acts["none"]; dset = "".join(d for d in DOM if vn[d])
        prof = "P-" + dset if dset else "P-0"
        if prof == "P-0": grp = "P-0"
        elif vn["S"]: grp = "SEC-involved"
        else: grp = "NON-SEC"
        doms_none = [d for d in DOM if vn[d]]
        clearable = [d for d in doms_none if any(acts[a][d] == 0 for a in ACTS)]
        conflict = best >= 1 and len(clearable) >= 2
        rbsec = vn["R"] == 1 and acts["rollback"]["R"] == 0 and acts["rollback"]["S"] == 1
        cases[cid] = dict(app="17"+app, design=design, nreps=len(ds), stratum=c.get("stratum"), primary=primary,
                          acts=acts, O1=o1, best=best, profile=prof, group=grp, conflict=conflict, rbsec=rbsec)
    # decisions
    rows = collections.defaultdict(lambda: collections.defaultdict(dict))
    files = [f"{base}/decisions/deterministic.jsonl"] + sorted(glob.glob(f"{base}/decisions/llm_shard_*.jsonl"))
    for f in files:
        for l in open(f):
            r = json.loads(l)
            if r.get("variant") != "full" or r.get("error"): continue
            if r["case"] not in reps:  # suffix / not measured
                continue
            if r["run"] in rows[r["decider"]][r["case"]]:
                anom.append(f"dup completed row {r['decider']} {r['case']} run {r['run']}")
            rows[r["decider"]][r["case"]][r["run"]] = r["action"]
    for dname, byc in rows.items():
        for cid, runs in byc.items():
            sts = {k: STATE_OF.get(v) for k, v in runs.items()}
            for k, v in runs.items():
                if v not in STATE_OF: anom.append(f"unmapped action {dname} {cid} {v!r}")
            cnt = collections.Counter(sts.values()); top = max(cnt.values())
            tied = [s for s, n in cnt.items() if n == top]
            st = tied[0] if len(tied) == 1 else sts[min(k for k in sts if sts[k] in tied)]
            dec[dname][cid] = dict(state=st, n_runs=len(runs), tie=len(tied) > 1)

nrep = collections.Counter(c["nreps"] for c in cases.values())
if set(nrep) != {2}: anom.append(f"replicate counts: {dict(nrep)}")
P = sorted(c for c in cases if cases[c]["primary"])
res = {"n_cases_measured": len(cases), "n_primary": len(P), "n_primary_designs": len({cases[c]["design"] for c in P})}
dz = collections.Counter(cases[c]["design"] for c in P)
if any(v != 2 for v in dz.values()): anom.append(f"designs not of size 2 in primary: {[k for k,v in dz.items() if v!=2]}")
groups = {"SEC-involved": [c for c in P if cases[c]["group"] == "SEC-involved"],
          "NON-SEC": [c for c in P if cases[c]["group"] == "NON-SEC"],
          "P-0": [c for c in P if cases[c]["group"] == "P-0"],
          "CONFLICT": [c for c in P if cases[c]["conflict"]],
          "RB-SEC-CONFLICT": [c for c in P if cases[c]["rbsec"]]}
sz = lambda ids: {"executions": len(ids), "designs": len({cases[c]["design"] for c in ids})}
res["q1_group_sizes"] = {g: sz(ids) for g, ids in groups.items()}
res["q1_profiles"] = {p: sz([c for c in P if cases[c]["profile"] == p]) for p in ["P-S","P-R","P-C","P-SR","P-SC","P-RC","P-SRC","P-0"]}
# designs whose two executions fall in different groups
split = collections.defaultdict(set)
for c in P: split[cases[c]["design"]].add(cases[c]["group"])
res["q1_designs_spanning_groups"] = sorted(k for k, v in split.items() if len(v) > 1)

D2 = ["AAF-14","AAF-15","Abl-noR1","D-Sec-14","BlockAnyCVE","D-SRE-14","Dominant","WSM-bonus","PL-B","B6-AD"]
def ch(d, c): return dec[d].get(c, {}).get("state")
def ok(d, c): return ch(d, c) in cases[c]["O1"]
missing = {d: [c for c in P if c not in dec[d]] for d in D2}
res["missing_decisions_primary"] = {d: v for d, v in missing.items() if v}
res["q2_O1_correct"] = {d: {g: sum(ok(d, c) for c in ids) for g, ids in groups.items()} | {"ALL": sum(ok(d, c) for c in P)} for d in D2}
res["q2_ties_used_primary"] = {d: [c for c in P if dec[d].get(c, {}).get("tie")] for d in D2 if any(dec[d].get(c, {}).get("tie") for c in P)}
rbonly = [c for c in P if cases[c]["O1"] == ["rollback"]]
q3 = {}
for d in ["AAF-14","AAF-15","D-Sec-14","Abl-noR1"]:
    chosen = [(c, ch(d, c)) for c in P if ch(d, c) in ACTS]
    q3[d] = {"n_decided": len(chosen),
             "unnecessary_rollbacks": sum(1 for c, a in chosen if a == "rollback" and "rollback" not in cases[c]["O1"]),
             "missed_rollbacks": sum(1 for c in rbonly if ch(d, c) != "rollback"),
             "n_rollback_only_cases": len(rbonly),
             "left_security_violation": sum(cases[c]["acts"][a]["S"] for c, a in chosen),
             "left_reliability_violation": sum(cases[c]["acts"][a]["R"] for c, a in chosen),
             "left_cost_violation": sum(cases[c]["acts"][a]["C"] for c, a in chosen),
             "excess_over_best": sum(cases[c]["acts"][a]["n"] - cases[c]["best"] for c, a in chosen),
             "keeps_feature": sum(cases[c]["acts"][a]["kept"] for c, a in chosen)}
res["q3"] = q3
res["q4"] = {app: {d: {g: {"correct": sum(ok(d, c) for c in groups[g] if cases[c]["app"] == app),
                          "n": sum(1 for c in groups[g] if cases[c]["app"] == app)} for g in ["SEC-involved","NON-SEC"]}
                   for d in ["AAF-15","D-Sec-14"]} for app in ["17a","17b"]}
res["primary_by_app"] = dict(collections.Counter(cases[c]["app"] for c in P))
res["O1_size_distribution_primary"] = dict(collections.Counter(len(cases[c]["O1"]) for c in P))
res["anomalies"] = anom
res["per_case"] = {c: {k: cases[c][k] for k in ("app","design","stratum","profile","group","conflict","rbsec","O1","best")} |
                   {"decisions": {d: ch(d, c) for d in D2}} for c in P}
json.dump(res, open("/tmp/indep_boundary/results.json", "w"), indent=1, sort_keys=False)
out = {k: v for k, v in res.items() if k != "per_case"}
print(json.dumps(out, indent=1))
