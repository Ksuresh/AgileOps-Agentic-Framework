#!/usr/bin/env python3
"""Independent verification, part 2 (pooled 3 apps, O3 governance oracles, label agreement, H17.5 no-baseline).

Reuses the scoring conventions/functions of /tmp/indep19/score19.py (imported, not modified).
Reads raw data only. Writes /tmp/indep19b/results2.json.
"""
import importlib.util, json, glob, os, sys
from collections import Counter, defaultdict
from itertools import permutations

spec = importlib.util.spec_from_file_location("score19", "/tmp/indep19/score19.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)

REPO = S.REPO
OUT = "/tmp/indep19b/results2.json"
F17 = [f"{REPO}/outcome_study17a", f"{REPO}/outcome_study17b"]
F19 = [f"{REPO}/outcome_study19/measure"]
FALL = F17 + F19
A = "AAF-14"
ORDERS = {"O3-" + "".join(p): p for p in permutations("SRC")}
ORDER_NAMES = ["O3-SRC", "O3-SCR", "O3-RSC", "O3-RCS", "O3-CSR", "O3-CRS"]


def add_o3(cases):
    for c in cases.values():
        t = c["table"]
        for name in ORDER_NAMES:
            p = ORDERS[name]
            keys = {a: tuple(t[a][d] for d in p) for a in S.STATES}
            m = min(keys.values())
            c[name] = {a for a in S.STATES if keys[a] == m}


def load_all(folders):
    cases = S.load_study(folders)
    add_o3(cases)
    det = S.read_rows([f"{f}/decisions/deterministic.jsonl" for f in folders])
    llm = S.read_rows(sorted(sum([glob.glob(f"{f}/decisions/llm_shard_*.jsonl") for f in folders], [])))
    gpt = S.read_rows([f"{f}/decisions/gpt_rows.jsonl" for f in folders])
    return cases, det, llm, gpt


def acc(cases, ids, dd, oracle):
    return dict(n_decided=sum(1 for c in ids if c in dd), correct=sum(S.correct(cases, dd, c, oracle) for c in ids if c in dd))


def boot(cases, ids, dA, dB, oracle):
    r = S.design_compare(cases, ids, dA, dB, oracle)
    b = S.bootstrap(r["_per"])
    out = S.strip(r); out["bootstrap"] = b
    return out


# ------------------------------------------------------------------ task 1
def task1():
    cases, ids, dec, allrows, llm, R = S.analyse(FALL, "Pooled 17a+17b+19")
    add_o3(cases)
    names = ["AAF-14", "AAF-15", "PL-B", "D-Sec-14", "BlockAnyCVE", "D-SRE-14", "D-DevOps-14", "D-FinOps-14", "Dominant",
             "AlwaysRollback", "Canary", "SecGate", "Pipeline", "WSM", "WSM-bonus", "Abl-noR1", "B6-AD", "B6-14E-AD", "B5-AD",
             "B5-ADR", "B6-AD-GPT", "B6-14E-AD-GPT", "B5-AD-GPT", "B5-ADR-GPT"]
    out = {"n_primary_executions": R["n_primary_executions"], "n_primary_designs": R["n_primary_designs"],
           "primary_strata": R["primary_strata"], "apps_prefixes": sorted({cases[c]["design"][:2] for c in ids}),
           "accuracy": {n: R["accuracy"][n] for n in names}}
    fams = {}
    for fam, rs in R["families"].items():
        fams[fam] = [{k: v for k, v in r.items() if k != "bootstrap"} for r in rs]
    out["families_design_level"] = fams
    out["H17.1_state_agreement_PLB_AAF14"] = R["H17.1_state_agreement_PLB_AAF14"]
    bl = {}
    for comp in ["D-Sec-14", "BlockAnyCVE", "AAF-15", "Abl-noR1", "B6-14E-AD", "B6-AD-GPT", "B6-14E-AD-GPT", "B5-AD-GPT"]:
        bl[comp] = boot(cases, ids, dec[A], dec[comp], "o1")
    out["bootstrap_AAF14_minus"] = bl
    return out, cases, ids, dec


# ------------------------------------------------------------------ task 2
def task2(folders, label):
    cases, det, llm, gpt = load_all(folders)
    ids = S.primary_ids(cases)
    dec = S.decisions(det + llm + gpt, "full", "primary")
    res = {"label": label, "n_primary": len(ids), "n_designs": len({cases[c]["design"] for c in ids})}
    # oracle diagnostics: how many primary cases O3 set differs from O1
    res["O3_set_differs_from_O1"] = {o: sum(1 for c in ids if cases[c][o] != cases[c]["o1"]) for o in ORDER_NAMES}
    res["accuracy"] = {}
    for d in ["AAF-14", "AAF-15", "D-Sec-14", "BlockAnyCVE", "PL-B", "B6-14E-AD-GPT", "D-SRE-14", "Canary"]:
        res["accuracy"][d] = {o: acc(cases, ids, dec[d], o) for o in ["o1"] + ORDER_NAMES}
    res["bootstrap_AAF14_minus"] = {}
    for comp in ["D-Sec-14", "BlockAnyCVE", "D-SRE-14", "Canary"]:
        res["bootstrap_AAF14_minus"][comp] = {o: boot(cases, ids, dec[A], dec[comp], o) for o in ["o1"] + ORDER_NAMES}
    return res


# ------------------------------------------------------------------ task 3
def label_of(rows, variant="full"):
    """{decider: {case: label}}: label of the lowest-numbered valid run whose mapped state equals the majority state
    (majority per score19 convention). For single-run GPT / unanimous AAF-14 this is simply the row's label."""
    by = defaultdict(list)
    for x in rows:
        if x["variant"] == variant and x["error"] is None and x.get("action"):
            by[(x["decider"], x["case"])].append(x)
    out = defaultdict(dict); lab_multi = defaultdict(int)
    for (d, c), xs in by.items():
        # one valid row per (d,c,run): keep last by order (score19 convention)
        perrun = {}
        for x in sorted(xs, key=lambda x: x["_order"]):
            perrun[x["run"]] = x
        votes = [(r, x["_order"], S.STATE_OF[x["action"]]) for r, x in perrun.items()]
        st = S.majority(votes)
        cand = sorted((r for r, x in perrun.items() if S.STATE_OF[x["action"]] == st))
        out[d][c] = perrun[cand[0]]["action"]
        if len({perrun[r]["action"] for r in cand}) > 1:
            lab_multi[d] += 1
    return out, dict(lab_multi)


def task3(folders, label):
    cases, det, llm, gpt = load_all(folders)
    ids = S.primary_ids(cases)
    rows = det + llm + gpt
    dec = S.decisions(rows, "full", "primary")
    labs, multi = label_of(rows)
    # AAF-14 run unanimity check
    aaf_runs = defaultdict(set)
    for x in llm:
        if x["decider"] == A and x["variant"] == "full" and x["error"] is None and x.get("action"):
            aaf_runs[x["case"]].add(x["action"])
    res = {"label": label, "AAF14_cases_with_nonunanimous_labels": sum(len(v) > 1 for v in aaf_runs.values()),
           "majority_state_supported_by_different_labels": multi, "comparisons": {}}
    for comp in ["B6-14E-AD-GPT", "B6-AD-GPT", "B6-14E-AD"]:
        cs = [c for c in ids if c in dec[comp] and c in dec[A]]
        same_label = sum(labs[comp][c] == labs[A][c] for c in cs)
        same_state = sum(dec[comp][c] == dec[A][c] for c in cs)
        both_c = sum(S.correct(cases, dec[comp], c) and S.correct(cases, dec[A], c) for c in cs)
        both_w = sum((not S.correct(cases, dec[comp], c)) and (not S.correct(cases, dec[A], c)) for c in cs)
        aaf_only = sum(S.correct(cases, dec[A], c) and not S.correct(cases, dec[comp], c) for c in cs)
        comp_only = sum(S.correct(cases, dec[comp], c) and not S.correct(cases, dec[A], c) for c in cs)
        r = dict(n_cases=len(cs), same_label=same_label, same_state=same_state, both_O1_correct=both_c,
                 both_O1_wrong=both_w, differ_in_correctness=aaf_only + comp_only, AAF14_only_correct=aaf_only,
                 comp_only_correct=comp_only)
        lst = []
        for c in cs:
            ca = S.correct(cases, dec[A], c); cc = S.correct(cases, dec[comp], c)
            if ca == cc and (dec[comp][c] != dec[A][c] or labs[comp][c] != labs[A][c]):
                lst.append(dict(case=c, stratum=cases[c]["stratum"], O1=sorted(cases[c]["o1"]), both_correct=bool(ca),
                                AAF14_label=labs[A][c], AAF14_state=dec[A][c], comp_label=labs[comp][c],
                                comp_state=dec[comp][c]))
        r["same_correctness_diff_state_or_label"] = lst
        r["n_same_correctness_diff_state_or_label"] = len(lst)
        r["n_same_correctness_diff_state"] = sum(1 for x in lst if x["AAF14_state"] != x["comp_state"])
        res["comparisons"][comp] = r
    return res


# ------------------------------------------------------------------ task 4
def task4(folders, label):
    cases, det, llm, gpt = load_all(folders)
    ids = S.primary_ids(cases)
    allc = sorted(cases)
    full = S.decisions(det, "full", "primary")
    nbraw = S.decisions(det, "nobaseline", "primary")
    nb = {d: {c[:-3] if c.endswith("-NB") else c: s for c, s in m.items()} for d, m in nbraw.items()}

    def cat(c):
        x = cases[c]
        return "healthy" if not x["fault"] else x["stratum"]
    healthy = [c for c in allc if not cases[c]["fault"]]
    res = {"label": label, "n_cases": len(allc), "n_nobaseline_variants": len({c for m in nbraw.values() for c in m}),
           "n_healthy": len(healthy), "healthy_cases": [dict(case=c, stratum=cases[c]["stratum"], O1=sorted(cases[c]["o1"]),
                                                              current=cases[c]["current"], previous=cases[c]["previous"])
                                                         for c in healthy],
           "category_sizes": dict(Counter(cat(c) for c in allc)), "deciders": {}}
    for d in ["B1-14", "B1-15", "PL-B", "PL"]:
        r = {}
        r["O1_nobaseline_all"] = dict(correct=sum(S.correct(cases, nb[d], c) for c in allc if c in nb[d]),
                                      n=sum(1 for c in allc if c in nb[d]))
        r["O1_full_all"] = dict(correct=sum(S.correct(cases, full[d], c) for c in allc if c in full[d]),
                                n=sum(1 for c in allc if c in full[d]))
        r["O1_nobaseline_primary"] = dict(correct=sum(S.correct(cases, nb[d], c) for c in ids), n=len(ids))
        wr = Counter(); rb = Counter(); wr_full = Counter()
        for c in allc:
            k = cat(c)
            if nb[d][c] == "rollback":
                rb[k] += 1
                if "rollback" not in cases[c]["o1"]:
                    wr[k] += 1
            if full[d][c] == "rollback" and "rollback" not in cases[c]["o1"]:
                wr_full[k] += 1
        cats = ["S1", "S1P", "S2", "S4", "healthy"]
        r["nobaseline_wrong_rollbacks_by_stratum"] = {k: wr.get(k, 0) for k in cats}
        r["nobaseline_wrong_rollbacks_total"] = sum(wr.values())
        r["nobaseline_all_rollbacks_by_stratum"] = {k: rb.get(k, 0) for k in cats}
        r["full_wrong_rollbacks_by_stratum"] = {k: wr_full.get(k, 0) for k in cats}
        r["healthy_rolled_back_nobaseline"] = [c for c in healthy if nb[d][c] == "rollback"]
        r["healthy_rolled_back_full"] = [c for c in healthy if full[d][c] == "rollback"]
        r["healthy_states_nobaseline"] = {c: nb[d][c] for c in healthy}
        r["decision_changes_full_to_nb"] = sum(full[d][c] != nb[d][c] for c in allc)
        r["mcnemar_full_vs_nobaseline_all"] = {**S.mcnemar(cases, allc, full[d], nb[d]),
                                                "note": "a_only = correct with full only; b_only = correct with no-baseline only"}
        r["mcnemar_full_vs_nobaseline_primary"] = S.mcnemar(cases, ids, full[d], nb[d])
        res["deciders"][d] = r
    # any deterministic decider rolling back a healthy release on no-baseline
    anyrb = {}
    for d in sorted(nb):
        l = [c for c in healthy if nb[d].get(c) == "rollback"]
        lf = [c for c in healthy if full[d].get(c) == "rollback"]
        if l or lf:
            anyrb[d] = dict(nobaseline=l, full=lf)
    res["all_det_deciders_healthy_rollbacks"] = anyrb
    return res


def main():
    os.makedirs("/tmp/indep19b", exist_ok=True)
    out = {}
    t1, *_ = task1()
    out["task1_pooled"] = t1
    out["task2_O3"] = {"study19": task2(F19, "Study 19"), "pooled": task2(FALL, "Pooled 17a+17b+19")}
    out["task3_labels"] = {"study17": task3(F17, "Study 17a+17b"), "study19": task3(F19, "Study 19")}
    out["task4_H17_5"] = {"study19": task4(F19, "Study 19"), "study17": task4(F17, "Study 17a+17b")}
    json.dump(out, open(OUT, "w"), indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
