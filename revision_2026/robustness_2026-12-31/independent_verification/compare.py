import json
O = json.load(open("/home/claude/agileops-agentic-framework/revision_2026/robustness_2026-12-31/results.json"))
M = json.load(open("/home/claude/indep_robust/results_indep.json"))
FAM = {"H17_1": "H17_1_PL-B", "SUPP_WSM": "WSM"}
log = {"match": 0, "diff": []}


def chk(path, off, mine, tol=0.0):
    ok = (off == mine) if tol == 0 else (off is not None and mine is not None and abs(off - mine) <= tol)
    if ok:
        log["match"] += 1
    else:
        log["diff"].append((path, off, mine))


def r3(x):
    return round(x + 0.0, 3)


def cmp_block(name, ob, mb, n_key="n"):
    chk(f"{name}/n", ob[n_key], mb["n_exec"])
    chk(f"{name}/n_designs", ob["n_designs"], mb["n_designs"])
    if "summary" in ob:
        for d, v in ob["summary"].items():
            m1, m2 = mb["O1"].get(d), mb["O2"].get(d)
            if m1 is None:
                log["diff"].append((f"{name}/summary/{d}", v, "missing in mine")); continue
            chk(f"{name}/summary/{d}/n", v["n"], m1["n"]); chk(f"{name}/summary/{d}/O1", v["O1"], m1["k"]); chk(f"{name}/summary/{d}/O2", v["O2"], m2["k"])
    cmp_tests(name, ob["tests"], mb)


def cmp_tests(name, ot, mb):
    for fam, res in ot.items():
        if fam == "bootstrap":
            for k, v in res.items():
                mv = mb["bootstraps"][k]
                chk(f"{name}/boot/{k}/diff", v["diff"], r3(mv["diff"]), 1e-9)
                chk(f"{name}/boot/{k}/ci_lo", v["ci95"][0], r3(mv["ci95"][0]), 1e-9)
                chk(f"{name}/boot/{k}/ci_hi", v["ci95"][1], r3(mv["ci95"][1]), 1e-9)
                chk(f"{name}/boot/{k}/n_designs", v["n_designs"], mv["n_designs"])
            continue
        mf = mb["tests"][FAM.get(fam, fam)]
        for b, v in res.items():
            m = mf[b]
            chk(f"{name}/{fam}/{b}/a_better", v["designs_a_better"], m["a_better"])
            chk(f"{name}/{fam}/{b}/b_better", v["designs_b_better"], m["b_better"])
            chk(f"{name}/{fam}/{b}/tied", v["designs_tied"], m["tied"])
            chk(f"{name}/{fam}/{b}/n_designs", v["n_designs"], m["n_designs"])
            chk(f"{name}/{fam}/{b}/p_exact", v["p_exact"], m["p_exact"], 1e-12)
            if "p_holm" in v or "p_holm" in m:
                chk(f"{name}/{fam}/{b}/p_holm", v.get("p_holm"), m.get("p_holm"), 1e-12)


# R-a
cmp_block("R_a", O["R_a_exclude_OB"], M["R_a"])
# R-b
rb = O["R_b_threshold_sweep"]
chk("R_b/n_settings", rb["settings"], len(M["R_b"]["settings"]))
for row in rb["rows"]:
    key = f"{row['rel_factor']}_{row['err_pct']}_{int(row['cost_m'])}"
    ms = M["R_b"]["settings"][key]
    for d, v in row["counts"].items():
        chk(f"R_b/{key}/{d}/n", v["n"], ms[d]["n"]); chk(f"R_b/{key}/{d}/k", v["correct"], ms[d]["k"])
for d, (lo, hi) in rb["range"].items():
    chk(f"R_b/range/{d}", [lo, hi], [M["R_b"]["minmax"][d]["min"], M["R_b"]["minmax"][d]["max"]])
for d, v in rb["AAF14_ge"].items():
    chk(f"R_b/AAF14_ge(prop)/{d}", v, M["R_b"]["AAF14_vs"][d]["ge"])
for d, v in rb["AAF14_gt"].items():
    chk(f"R_b/AAF14_gt(prop)/{d}", v, M["R_b"]["AAF14_vs"][d]["gt"])
chk("R_b/AAF15_vs_DSec", rb["AAF15_vs_DSec"], M["R_b"]["AAF15_vs_DSec"])
S = M["R_b"]["settings"].values()
chk("R_b/AblnoR1_vs_DSec", rb["AblnoR1_vs_DSec"], {"ge": sum(s["Abl-noR1"]["k"] >= s["D-Sec-14"]["k"] for s in S),
                                                    "gt": sum(s["Abl-noR1"]["k"] > s["D-Sec-14"]["k"] for s in S)})
chk("R_b/default_reproduces_frozen", rb["default_reproduces_frozen"], M["R_b"]["settings"]["2.0_1.0_300"] == M["primary"]["block"]["O1"])
# R-c
oc = O["R_c_replicate_agreeing"]
pa = {"OB": "OB", "SS": "SS", "OTel": "OT"}
for a, s in oc["per_app"].items():
    chk(f"R_c/per_app/{a}", int(s.split("/")[0]), M["R_c"]["retained_per_app"][pa[a]])
cmp_block("R_c", oc, M["R_c"])
# R-d
od = O["R_d_chance_baseline"]
for on, mn in (("d1_uniform_5_states", "d1"), ("d2_uniform_8_labels", "d2")):
    for k, v in od[on].items():
        orc, g = k.split("_")
        g = {"OTel": "OT"}.get(g, g)
        mv = M["R_d"][mn][orc][g]
        chk(f"R_d/{on}/{k}/n", v["n"], mv["n"])
        chk(f"R_d/{on}/{k}/expected", v["expected"], mv["expected"], 0.0051)
        chk(f"R_d/{on}/{k}/ci_lo", v["ci95"][0], mv["ci95"][0], 0.0051)
        chk(f"R_d/{on}/{k}/ci_hi", v["ci95"][1], mv["ci95"][1], 0.0051)
        chk(f"R_d/{on}/{k}/pct", v["expected_pct"], round(100 * mv["expected"] / mv["n"], 1), 0.051)
# R-e
for on, mn in (("e1_three_violation_types", "e1"), ("e2_plus_feature_loss", "e2")):
    v = O["R_e_pareto"][on]; m = M["R_e"][mn]
    chk(f"R_e/{on}/mean_set_size", v["mean_set_size"], round(m["mean_size"], 3), 1e-9)
    o1sz = M["R_e"]["O1_size_distribution"]
    chk(f"R_e/{on}/mean_o1_set_size", v["mean_o1_set_size"], round(sum(int(k) * c for k, c in o1sz.items()) / 220, 3), 1e-9)
    for d, c in v["counts"].items():
        chk(f"R_e/{on}/{d}/n", c["n"], m["O1"][d]["n"]); chk(f"R_e/{on}/{d}/k", c["correct"], m["O1"][d]["k"])
    cmp_tests(f"R_e/{on}", v["tests"], m)
# R-f
for on, mn in (("both", "both"), ("patch_only", "patch"), ("mitigate_only", "mitigate")):
    for q, v in O["R_f_imperfect_actions"][on].items():
        m = M["R_f"][mn][q]
        for d, x in v.items():
            if d == "diffs_pts":
                for k, val in x.items():
                    chk(f"R_f/{on}/{q}/diff/{k}", val, round(100 * m["diffs"][k]["acc"], 1), 0.051)
                continue
            chk(f"R_f/{on}/{q}/{d}/n", x["n"], m["deciders"][d]["n"])
            chk(f"R_f/{on}/{q}/{d}/expected", x["expected_correct"], m["deciders"][d]["expected"], 0.0051)
            chk(f"R_f/{on}/{q}/{d}/pct", x["pct"], round(100 * m["deciders"][d]["acc"], 1), 0.051)
chk("R_f/q0_reproduces", O["R_f_q0_reproduces_frozen"], all(M["R_f"][v]["0.0"]["deciders"][d]["expected"] == M["primary"]["block"]["O1"][d]["k"]
                                                         for v in M["R_f"] for d in M["R_f"][v]["0.0"]["deciders"]))
# top-level
chk("n_primary", O["n_primary"], M["primary"]["n"]); chk("n_primary_designs", O["n_primary_designs"], M["primary"]["n_designs"])
for d, v in O["frozen_check"].items():
    chk(f"frozen_check/{d}", [v["n"], v["O1"]], [M["primary"]["block"]["O1"][d]["n"], M["primary"]["block"]["O1"][d]["k"]])
print("matches:", log["match"], "discrepancies:", len(log["diff"]))
for x in log["diff"]:
    print(x)
