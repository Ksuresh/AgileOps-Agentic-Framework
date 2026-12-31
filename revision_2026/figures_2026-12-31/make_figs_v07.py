"""Figures 2-5 for manuscript v0.7 (vector: SVG, PDF; PNG preview). Every plotted value is read from the frozen JSON outputs
in the public repository (paths below) or, for Study 18, from the verified final report values
listed in STUDY18 (sourced from outcome_study18 analysis JSON via the Study 18 final report rev 1).
Run: python3 make_figs_v06.py <repo_root> <out_dir>"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import sqrt

REPO, OUT = sys.argv[1], sys.argv[2]
B17 = json.load(open(os.path.join(REPO, "revision_2026/study17_results/exploratory/boundary17.json")))
B19 = json.load(open(os.path.join(REPO, "revision_2026/study19_results/boundary_replication/boundary19.json")))
POOL = json.load(open(os.path.join(REPO, "revision_2026/study19_results/frozen_analysis_2026-12-31/analysis17_pooled_3apps.json")))
OS = json.load(open(os.path.join(REPO, "revision_2026/study19_results/frozen_analysis_2026-12-31/oracle_sensitivity_pooled_3apps.json")))

BLUE, ORANGE, GREEN, GREY, INK = "#0072B2", "#E69F00", "#009E73", "#8A8F98", "#222222"
plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#888888",
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
LABEL = {"AAF-14": "v1.4 (primary)", "AAF-15": "v1.5 (secondary)", "Abl-noR1": "v1.4 without R1 (ablation)",
         "D-Sec-14": "Security-only rules", "BlockAnyCVE": "Patch on any critical CVE", "D-SRE-14": "SRE-only rules",
         "Dominant": "Most severe domain", "WSM-bonus": "Weighted sum + bonus", "WSM": "Weighted sum",
         "B6-14E-AD": "Qwen, full v1.4 policy", "AlwaysRollback": "Always roll back", "PL-B": "Priority list"}


def pct(frac):
    n, d = map(int, frac.split("/"))
    return 100.0 * n / d


def worst(B, dec):
    m = B["measures"]
    s = m["SEC-involved"][dec]; ns = m["NON-SEC"][dec]
    return min(100.0 * s["O1"] / s["n"], 100.0 * ns["O1"] / ns["n"]), 100.0 * s["O1"] / s["n"], 100.0 * ns["O1"] / ns["n"]


# ---------- Figure 2: worst-group accuracy ----------
decs = ["Abl-noR1", "AAF-15", "AAF-14", "D-Sec-14", "B6-14E-AD", "WSM-bonus", "AlwaysRollback", "Dominant", "D-SRE-14"]
rows = []
for d in decs:
    w17 = worst(B17, d); w19 = worst(B19, d)
    rows.append((d, w17, w19))
fig, ax = plt.subplots(figsize=(6.6, 3.6))
for i, (d, w17, w19) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.plot([w17[0], w19[0]], [y, y], color="#cccccc", lw=2, zorder=1)
    ax.scatter(w17[0], y, s=46, color=BLUE, zorder=3, label="Study 17 (OB + SS; exploratory)" if i == 0 else None)
    ax.scatter(w19[0], y, s=46, color=ORANGE, marker="D", zorder=3, label="Study 19 (OTel; registered replication)" if i == 0 else None)
    lab = LABEL[d]
    ax.text(-2, y, lab, ha="right", va="center", fontsize=8.5, fontweight="bold" if d in ("AAF-15", "Abl-noR1") else "normal")
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("Worst-group O1 accuracy (%) = min(security-involved, non-security)")
ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.subplots_adjust(left=0.33, right=0.98, top=0.97, bottom=0.14)
[fig.savefig(os.path.join(OUT, "fig2_worst_group."+e), dpi=300) for e in ("png","svg","pdf")]; plt.close(fig)
json.dump({d: {"S17": w17, "S19": w19} for d, w17, w19 in rows}, open(os.path.join(OUT, "fig2_values.json"), "w"), indent=1)

# ---------- Figure 3: preference forest (pooled AAF-14 minus D-Sec-14) ----------
order = ["O1", "O3-SRC", "O3-SCR", "O3-CSR", "O3-RSC", "O3-RCS", "O3-CRS"]
pick = {}
for o in order:
    key = f"pooled/primary_fault/by_oracle/{o}/AAF14_minus/H17_2/D-Sec-14"
    pick[o] = (key, OS["pooled"]["primary_fault"]["by_oracle"][o]["AAF14_minus"]["H17_2"]["D-Sec-14"])
fig, ax = plt.subplots(figsize=(7.0, 3.2))
for i, o in enumerate(order):
    y = len(order) - 1 - i
    v = pick[o][1]; d = 100 * v["diff"]; lo, hi = 100 * v["ci95"][0], 100 * v["ci95"][1]
    col = BLUE if o == "O1" else GREY
    ax.plot([lo, hi], [y, y], color=col, lw=2); ax.scatter(d, y, color=col, s=36, zorder=3)
    name = {"O1": "O1 fewest violations (primary)", "O3-SRC": "Security > reliability > cost", "O3-SCR": "Security > cost > reliability",
            "O3-CSR": "Cost > security > reliability", "O3-RSC": "Reliability > security > cost", "O3-RCS": "Reliability > cost > security",
            "O3-CRS": "Cost > reliability > security"}[o]
    ax.text(-47, y, name, ha="right", va="center", fontsize=8.5)
    ax.text(26, y, f"{d:+.1f} [{lo:.1f}, {hi:.1f}]", va="center", fontsize=8)
ax.axvline(0, color="#555555", lw=0.8, ls="--")
ax.set_xlim(-45, 25); ax.set_yticks([])
ax.set_xlabel("v1.4 minus security-only rules (points)\npooled, 220 executions; design-cluster bootstrap 95% CI")
fig.subplots_adjust(left=0.33, right=0.78, top=0.97, bottom=0.22)
[fig.savefig(os.path.join(OUT, "fig3_preference_forest."+e), dpi=300) for e in ("png","svg","pdf")]; plt.close(fig)
json.dump({o: {"source_key": pick[o][0], **pick[o][1]} for o in order}, open(os.path.join(OUT, "fig3_values.json"), "w"), indent=1)

# ---------- Figure 4: pooled O1 vs O2 ----------
fc = POOL["fault_cases"]
pts = ["Abl-noR1", "AAF-15", "D-Sec-14", "BlockAnyCVE", "PL-B", "AAF-14", "WSM-bonus", "WSM", "Dominant", "D-SRE-14", "AlwaysRollback"]
fig, ax = plt.subplots(figsize=(6.4, 4.6))
POS = {"Abl-noR1": (88, 83, "center"), "D-Sec-14": (66, 81, "center"), "BlockAnyCVE": (66, 67, "center"),
       "AAF-15": (92, 55, "center"), "PL-B": (78, 36, "left"), "AAF-14": (60, 42, "right"),
       "WSM-bonus": (48, 58, "center"), "WSM": (57, 25, "left"), "Dominant": (35, 36, "center"),
       "D-SRE-14": (42, 6, "left"), "AlwaysRollback": (22, 15, "left")}
for d in pts:
    x = 100 * fc[d]["O1"] / fc[d]["n"]; y = 100 * fc[d]["O2"] / fc[d]["n"]
    col = BLUE if d in ("AAF-14", "AAF-15") else (GREEN if d == "Abl-noR1" else (ORANGE if d in ("D-Sec-14", "BlockAnyCVE") else GREY))
    ax.scatter(x, y, s=42, color=col, zorder=3, edgecolor="white", linewidth=0.8)
    tx, ty, h = POS[d]
    ax.annotate(f"{LABEL[d]}\n({fc[d]['O1']}, {fc[d]['O2']})", (x, y), xytext=(tx, ty), textcoords="data",
                fontsize=7.3, ha=h, va="center", color=INK,
                arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.6, shrinkA=2, shrinkB=3))
ax.set_xlim(20, 100); ax.set_ylim(0, 90)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0],[0],marker="o",ls="",color=c,label=l,markersize=6) for c,l in
    [(BLUE,"v1.4 (primary) and v1.5 (secondary)"),(GREEN,"Ablation: v1.4 without R1"),(ORANGE,"Security-first policies"),(GREY,"Other comparators")]],
    loc="lower right", frameon=False, fontsize=7.5)
ax.set_xlabel("Outcome-correct, O1 (% of 220 pooled executions)")
ax.set_ylabel("Outcome-optimal, O2 (%)")
ax.grid(color="#eeeeee"); ax.set_axisbelow(True)
fig.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.12)
[fig.savefig(os.path.join(OUT, "fig4_o1_o2."+e), dpi=300) for e in ("png","svg","pdf")]; plt.close(fig)
json.dump({d: fc[d] for d in pts}, open(os.path.join(OUT, "fig4_values.json"), "w"), indent=1)

# ---------- Figure 5: Pillar 2, Study 18 ----------
# Verified values, Study 18 final consolidated report rev 1 (Table 12 and H18.3 table); clean variants.
STUDY18 = [("No investigation", 194, 374, 0, "det"), ("Generic tool order", 203, 374, 0, "det"),
           ("Strong deterministic playbook", 235, 374, 0, "det"), ("Fetch every tool (reference)", 235, 374, 0, "det"),
           ("Qwen investigator, always on", 203, 374, 1122, "llm"), ("AAF selective gate (Qwen)", 202, 374, 489, "llm"),
           ("GPT investigator", 227, 365, None, "gpt")]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
for i, (nm, k, n, calls, kind) in enumerate(STUDY18):
    y = len(STUDY18) - 1 - i; lo, hi = wilson(k, n); col = {"det": GREY, "llm": BLUE, "gpt": ORANGE}[kind]
    a1.plot([lo, hi], [y, y], color=col, lw=2); a1.scatter(100 * k / n, y, color=col, s=30, zorder=3)
    a1.text(38.5, y, nm, ha="right", va="center", fontsize=7.8)
    a1.text(70.5, y, f"{k}/{n}", va="center", fontsize=7.3)
a1.axvline(100*235/374, color="#555555", lw=0.8, ls=":"); a1.text(100*235/374+0.3, 6.35, "best observed\n(playbook = fetch all)", fontsize=6.5, color="#555555", va="center"); a1.set_xlim(40, 70); a1.set_yticks([]); a1.set_xlabel("O1-correct, clean variants (%; Wilson 95%; axis from 40%)")
a1.set_title("(a) Accuracy by acquisition arm", fontsize=8.5, loc="left")
q = [s for s in STUDY18 if s[4] == "llm"]
a2.bar([0, 1], [q[0][3], q[1][3]], color=[BLUE, BLUE], width=0.55)
for x, s in zip([0, 1], q):
    a2.text(x, s[3] + 30, f"{s[3]:,} calls\n{s[1]}/{s[2]} correct", ha="center", fontsize=7)
a2.set_xlim(-0.6, 1.6); a2.set_xticks([0, 1]); a2.set_xticklabels(["Always-on", "Selective\n(AAF gate)"], fontsize=8)
a2.set_ylim(0, 1600); a2.set_ylabel("Calls (single-run equivalent)")
a2.set_title("(b) Qwen model calls\n(selective: −56%)", fontsize=8.5, loc="left")
fig.subplots_adjust(left=0.26, right=0.98, top=0.86, bottom=0.17, wspace=0.7)
[fig.savefig(os.path.join(OUT, "fig5_investigation."+e), dpi=300) for e in ("png","svg","pdf")]; plt.close(fig)
json.dump(STUDY18, open(os.path.join(OUT, "fig5_values.json"), "w"), indent=1)
print("ok")
