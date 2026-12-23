"""Study 17 pre-specified analysis (outcome_study17a/PROTOCOL.md). Pools Study 17a (Online Boutique) and 17b (Sock Shop).

Oracle: as Studies 9-16 (O1 fewest violations; O2 then feature kept, then lower footprint), outcomes averaged over the two
measurement replicates, with each service's own reliability threshold from calibration (2 x median healthy p95 on its
path; errors > 1%), security = critical CVEs above the stable image or an exposed secret, cost = footprint > 300m (three
times the normalised healthy footprint). Escalation is scored as no immediate change and also reported separately.
Fault cases (by design, as Studies 15-16 groups R, P, S, K, D, X): the measured (resolved) current release carries perf,
crash, vuln or secret, or the service runs 5 replicas (the cost condition; footprint 500m against 300m). LLM arms with three runs are
scored by their majority action (ties: alphabetically first label, as in Studies 9-16).
Writes <dir>/analysis17.json for each application and outcome_study17a/analysis17_pooled.json."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from external_validation.expert_study.analyze import holm, mcnemar, wilson  # noqa: E402
from outcome_study.analyze import STATE_OF  # noqa: E402

DIRS = [d for d in sys.argv[1:]] or ["outcome_study17a", "outcome_study17b"]
FAULT_MODS = {"perf", "crash", "vuln", "secret"}
ESC = "Escalate for evidence/human review"
EXPERTS = ["D-DevOps-14", "D-SRE-14", "D-FinOps-14", "D-Sec-14"]
FIXED = ["AlwaysRollback", "Dominant", "BlockAnyCVE"]
LLM = ["B6-14E-AD-GPT", "B5-AD-GPT", "B6-AD-GPT", "B6-14E-AD", "B5-AD", "B6-AD"]
ALL = (["AAF-14", "AAF-15", "B1-14", "B1-15", "B2-14", "B2-15", "PL-B", "PL"] + LLM + EXPERTS + FIXED + ["AlwaysNone"])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def outcome_table(here: Path, cal: dict) -> dict:
    reps = defaultdict(list)
    for p in sorted((here / "measurements").glob("rep*/*.json")):
        d = json.loads(p.read_text())
        reps[d["case"]["id"]].append(d)
    table = {}
    for cid, ds in reps.items():
        svc = ds[0]["case"]["service"]
        p95_max = cal["p95_threshold_ms"][svc]
        acts = {}
        for a in ("none", "rollback", "patch", "mitigate", "scale"):
            ms = [d["outcomes"][a] for d in ds]
            p95 = mean([m["http"]["latency_p95_ms"] for m in ms])
            err = mean([m["http"]["error_rate_pct"] for m in ms])
            sec = any(m["critical_cves_new"] > 0 or m["secret_in_config"] for m in ms)
            foot = mean([m["footprint_cpu_m"] for m in ms])
            v = {"reliability": bool(p95 is None or p95 > p95_max or err > 1.0), "security": sec, "cost": foot > 300.0}
            acts[a] = {"violations": v, "n_violations": sum(v.values()), "delivered": all(m["feature_delivered"] for m in ms),
                       "footprint": foot, "p95": p95, "err": err}
        best = min(x["n_violations"] for x in acts.values())
        o1 = sorted(a for a, x in acts.items() if x["n_violations"] == best)
        key = lambda a: (not acts[a]["delivered"], acts[a]["footprint"])
        o2 = sorted(a for a in o1 if key(a) == min(key(b) for b in o1))
        per_rep_o1 = []
        for d in ds:
            nv = {a: (lambda m: (m["http"]["latency_p95_ms"] is None or m["http"]["latency_p95_ms"] > p95_max or m["http"]["error_rate_pct"] > 1.0)
                      + (m["critical_cves_new"] > 0 or m["secret_in_config"]) + (m["footprint_cpu_m"] > 300.0))(d["outcomes"][a]) for a in acts}
            per_rep_o1.append(sorted(a for a in nv if nv[a] == min(nv.values())))
        case = ds[0]["case"]
        table[cid] = {"actions": acts, "O1": o1, "O2": o2, "n_reps": len(ds), "min_violations": best,
                      "fault": bool(FAULT_MODS & set(case["current"])) or int(case["replicas"]) >= 5, "stratum": case.get("stratum"), "service": svc,
                      "discriminating": len(o1) < 5, "reps_agree_O1": len(per_rep_o1) == 2 and per_rep_o1[0] == per_rep_o1[1]}
    return table


def maj(xs):
    c = Counter(x for x in xs if x)
    if not c:
        return None
    top = c.most_common()
    return sorted(a for a, n in top if n == top[0][1])[0]


def load_decisions(here: Path) -> dict:
    dec = defaultdict(lambda: defaultdict(list))
    ddir = here / "decisions"
    for f in [ddir / "deterministic.jsonl", *sorted(ddir.glob("llm_shard_*.jsonl")), ddir / "gpt_rows.jsonl"]:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("error") is None and r.get("action"):
                dec[r["decider"]][r["case"]].append(r["action"])
    return {d: {c: maj(xs) for c, xs in cs.items()} for d, cs in dec.items()}


def score(dec: dict, table: dict, ids: list[str], suffix: str = "") -> dict:
    """Per decider: O1 and O2 correctness per case id (variant id = case id + suffix)."""
    out = {}
    for d, acts in dec.items():
        o1, o2, esc = {}, {}, 0
        for c in ids:
            a = acts.get(c + suffix)
            if a is None:
                continue
            st = STATE_OF.get(a)
            o1[c], o2[c] = st in table[c]["O1"], st in table[c]["O2"]
            esc += a == ESC
        out[d] = {"O1": o1, "O2": o2, "escalations": esc}
    return out


def compare(sc: dict, a: str, others: list[str], ids: list[str], adjust: bool = True) -> dict:
    res = {}
    for b in others:
        if a not in sc or b not in sc:
            continue
        common = [i for i in ids if i in sc[a]["O1"] and i in sc[b]["O1"]]
        res[b] = dict(mcnemar(sc[a]["O1"], sc[b]["O1"], common), n=len(common))
    if adjust and res:
        for b, p in zip(res, holm([r["p_exact"] for r in res.values()])):
            res[b]["p_holm"] = p
    return res


def summary(sc: dict, ids: list[str]) -> dict:
    out = {}
    for d in ALL:
        if d not in sc:
            continue
        got = [i for i in ids if i in sc[d]["O1"]]
        k1, k2 = sum(sc[d]["O1"][i] for i in got), sum(sc[d]["O2"][i] for i in got)
        out[d] = {"n": len(got), "O1": k1, "O1_ci": wilson(k1, len(got)), "O2": k2, "O2_ci": wilson(k2, len(got))}
    return out


def analyse(table: dict, dec: dict) -> dict:
    fault = sorted(c for c, t in table.items() if t["fault"])
    disc = [c for c in fault if table[c]["discriminating"]]
    sc = score(dec, table, sorted(table))
    res = {"n_cases": len(table), "n_fault": len(fault), "n_discriminating_fault": len(disc),
           "replicate_O1_agreement": f"{sum(t['reps_agree_O1'] for t in table.values())}/{len(table)}",
           "fault_cases": summary(sc, fault), "discriminating": summary(sc, disc)}
    # H17.1 priority list vs AAF v1.4
    same = [c for c in fault if dec.get("PL-B", {}).get(c) and STATE_OF.get(dec["PL-B"][c]) == STATE_OF.get(dec.get("AAF-14", {}).get(c))]
    res["H17_1"] = {"same_action": f"{len(same)}/{len(fault)}", "mcnemar": compare(sc, "AAF-14", ["PL-B"], fault, adjust=False)}
    res["H17_2"] = compare(sc, "AAF-14", EXPERTS + FIXED, fault)
    res["H17_3"] = compare(sc, "AAF-14", LLM, fault)
    strata = defaultdict(list)
    for c in fault:
        strata[table[c]["stratum"]].append(c)
    res["H17_4_per_stratum"] = {s: summary(sc, ids) for s, ids in sorted(strata.items())}
    res["H17_6"] = {"all_fault": compare(sc, "AAF-15", ["AAF-14"], fault, adjust=False),
                    "rules_alone": compare(sc, "B1-15", ["B1-14"], fault, adjust=False),
                    "S1_S2": compare(sc, "AAF-15", ["AAF-14"], strata.get("S1", []) + strata.get("S2", []), adjust=False)}
    # H17.5 no-baseline variants: rollback rate on healthy releases (non-fault cases) and O1 on all cases
    nb = score(dec, table, sorted(table), "-NB")
    healthy = [c for c in table if not table[c]["fault"] and dec.get("B1-14", {}).get(c + "-NB")]
    res["H17_5"] = {d: {"rollbacks_on_healthy": sum(STATE_OF.get(dec[d].get(c + "-NB")) == "rollback" for c in healthy),
                        "n_healthy": len(healthy), "O1_all": f"{sum(nb[d]['O1'].values())}/{len(nb[d]['O1'])}"}
                    for d in ("B1-14", "B1-15", "PL-B", "PL") if d in nb}
    # Withheld evidence (Studies 9-16 design)
    wh = score(dec, table, sorted(table), "-W")
    wids = sorted(set().union(*[set(v["O1"]) for v in wh.values()])) if wh else []
    res["withheld"] = {"summary": summary(wh, wids),
                       "AAF-14_vs": compare(wh, "AAF-14", ["B1-14", "B2-14"], wids, adjust=False),
                       "AAF-15_vs": compare(wh, "AAF-15", ["B1-15", "B2-15"], wids, adjust=False)}
    res["escalations_fault_full"] = {d: sc[d]["escalations"] for d in ALL if d in sc}
    res["O1_excluding_escalations"] = {d: f"{sum(v for c, v in sc[d]['O1'].items() if c in fault and dec[d].get(c) != ESC)}/"
                                          f"{sum(1 for c in sc[d]['O1'] if c in fault and dec[d].get(c) != ESC)}" for d in ALL if d in sc}
    res["per_case"] = {c: {"O1": table[c]["O1"], "O2": table[c]["O2"], "stratum": table[c]["stratum"], "service": table[c]["service"],
                           "fault": table[c]["fault"], **{d: dec.get(d, {}).get(c) for d in ALL}} for c in sorted(table)}
    return res


def main() -> None:
    tables, decs = {}, {}
    for d in DIRS:
        here = ROOT / d if not d.startswith("/") else Path(d)
        cal = json.loads((here / "calibration" / "calibration.json").read_text())
        tables[d], decs[d] = outcome_table(here, cal), load_decisions(here)
        res = analyse(tables[d], decs[d])
        (here / "analysis17.json").write_text(json.dumps(res, indent=1, default=str))
        print(d, json.dumps({k: res[k] for k in ("n_cases", "n_fault", "n_discriminating_fault", "H17_1")}, default=str))
    pooled_t = {f"{d}:{c}": t for d in DIRS for c, t in tables[d].items()}
    pooled_d = defaultdict(dict)
    for d in DIRS:
        for name, acts in decs[d].items():
            for c, a in acts.items():
                pooled_d[name][f"{d}:{c}"] = a
    res = analyse(pooled_t, pooled_d)
    out = (ROOT / DIRS[0]) if not DIRS[0].startswith("/") else Path(DIRS[0])
    (out / "analysis17_pooled.json").write_text(json.dumps(res, indent=1, default=str))
    print("pooled", json.dumps({k: res[k] for k in ("n_cases", "n_fault", "H17_1", "H17_2", "H17_3")}, default=str)[:3000])


if __name__ == "__main__":
    main()
