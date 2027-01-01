import re, sys
sys.path.insert(0, '/home/claude/ops/irb_m3')
from simple_texts import SC
old = open('/home/claude/ops/irb_m3/irb_m3_scenarios_draft.md').read()
def section(title_start, next_start):
    a = old.index(title_start); b = old.index(next_start, a); return old[a:b]
ACTS = [("Leave in place and monitor", "no change."),
        ("Roll back", "return to the previous release exactly, including any problems it had; the new feature is withdrawn. (\"Roll back and fix the release pipeline\" has the same immediate effect.)"),
        ("Patch the release", "keep the new release and feature; swap in a fixed image and remove any exposed password or key. Does not change resources or repair a release that cannot start."),
        ("Restore computing resources", "keep the new release and feature; give the service back its normal processor allowance. Does not fix security problems or a release that cannot start."),
        ("Change the number of copies", "run more or fewer copies to match the load."),
        ("Hold for more evidence or a senior review", "no change now; decide later.")]
def fk(text):
    words = re.findall(r"[A-Za-z]+", text); sents = max(1, len(re.findall(r"[.!?](\s|$)", text)))
    def syl(w):
        w = w.lower(); n = len(re.findall(r"[aeiouy]+", w))
        if w.endswith("e") and n > 1 and not w.endswith(("le", "ee")): n -= 1
        return max(1, n)
    W = max(1, len(words)); return 0.39 * W / sents + 11.8 * sum(syl(w) for w in words) / W - 15.59, W
L = []; P = L.append
P("# Release decisions survey: scenario materials (v3, final for IRB Document 3)\n")
P("*Participant-facing part: Sections 1–2. Survey set-up: Appendix B. Researcher-only material: Appendix A (do not show to participants). AAF v1.4 is the evaluated configuration; no product name appears in participant material.*\n")
P("## 1. Introduction shown to participants\n")
P("Each of eight short scenarios describes operational problems observed after a software release in an online shop. You will see the same facts in a small table and some advice on what to do. Choose the action you would take. The advice may or may not be right. About 3 minutes per scenario.\n")
P("**Actions you can choose (same in every scenario):**\n")
for a, d in ACTS: P(f"- **{a}:** {d}")
P("\n**Reading the table:** \"Now\" is after the release; \"Before\" is the previous release; \"Target\" is the agreed limit. \"(estimate)\" marks an approximate figure.\n")
P("## 2. Scenarios\n")
P("Each scenario has one shared part and two versions of the advice. A participant sees the shared part and **one** version (Appendix B).\n")
stats = []
for n in range(1, 9):
    s = SC[n]
    P(f"### Scenario {n}\n")
    P(f"A new release of the shop's {s['svc']} went live a few minutes ago.\n")
    P("| Area | Now | Before | Target |\n|---|---|---|---|")
    for r in s['rows']: P("| " + " | ".join(r) + " |")
    if s['follow']: P(f"\n{s['follow']}")
    P("")
    ta = " ".join(f"{d}: {a}. {w[0].upper()+w[1:]}" for d, a, w in s['A'])
    tb = f"Recommended: {s['B'][0]}. {s['B'][1]}"
    P("**Version A: advice from four teams**\n")
    for d, a, w in s['A']: P(f"- **{d}:** {a}. {w[0].upper()+w[1:]}")
    P("")
    P(f"**Version B: one combined recommendation**\n")
    P(f"- **Recommended: {s['B'][0]}.** {s['B'][1]}")
    P("\n*Question: Which action would you take?* [six options as listed] + [IRB-approved items]\n")
    stats.append((n, fk(ta), fk(tb)))
P("## Appendix B. Survey set-up (for the research team)\n")
P("**Schedules.** Four schedules; each participant sees every scenario once, four in each version. Each version gets one scenario per category and two where the combined advice was outcome-correct; versions alternate and no two scenarios of the same category are adjacent. Assign participants in rotation (1, 2, 3, 4, …); recruit a multiple of four.\n")
A1 = {1, 2, 7, 8}; o12 = [1, 3, 2, 4, 7, 5, 8, 6]; o34 = list(reversed(o12))
sch = {1: [(x, "A" if x in A1 else "B") for x in o12], 2: [(x, "B" if x in A1 else "A") for x in o12],
       3: [(x, "A" if x in A1 else "B") for x in o34], 4: [(x, "B" if x in A1 else "A") for x in o34]}
P("| Position | Schedule 1 | Schedule 2 | Schedule 3 | Schedule 4 |\n|---|---|---|---|---|")
for p in range(8): P(f"| {p+1} | " + " | ".join(f"S{sch[k][p][0]}-{sch[k][p][1]}" for k in (1, 2, 3, 4)) + " |")
P("\n**Google Forms.** Build four forms, one per schedule, each with one section per scenario in the schedule's order (shared table plus the assigned version, then the questions). Keep the same fonts and layout for both versions; do not label either version. Record the schedule number with each response. Budget: introduction 2 minutes, 8 scenarios × 3 minutes, closing questions 4 minutes ≈ 30 minutes.\n")
P("**Readability check** (Flesch–Kincaid grade, approximate; words) of the version-specific text:\n")
P("| Scenario | Version A | Version B |\n|---|---|---|")
for n, (ga, wa), (gb, wb) in stats: P(f"| S{n} | {ga:.1f} ({wa} words) | {gb:.1f} ({wb} words) |")
P(f"| Mean | {sum(a[0] for _,a,_ in stats)/8:.1f} | {sum(b[0] for _,_,b in stats)/8:.1f} |\n")
P("## Appendix A. Researcher-only material (do not show to participants)\n")
P("### A.0 Changes from the first draft, and the stimulus adaptation to review\n")
P("- Participant text shortened to one screen per scenario: situation (one sentence), a four-area table (now, before, target), one line per team in Version A, and a recommendation with three to five sentences of reasons in Version B. Measurements not used by any recommendation (for example lower-severity vulnerability counts) were dropped from the table; all values used by any recorded recommendation are kept.\n- **S4 and S8, advice timing resolved with matched records.** In the withheld-evidence records, AAF v1.4's follow-up check retrieved the missing values, while the single-domain modules decided without them. Each case also has a registered full-evidence record whose values are identical to the withheld evidence plus the retrieved values (checked field by field; Appendix A.4). Version A now uses the four teams' recorded recommendations on that full-evidence record, so both versions give advice formed on the same facts: S4 Delivery: Rollback (the other three unchanged); S8: all four unchanged. Version B uses AAF v1.4's withheld-evidence record after retrieval, which equals its full-evidence decision in all three runs (S4 rollback, S8 scale). The table still marks the values as \"not available at first\" with the follow-up result in a footnote shown to both versions, and states that all advice came after the check. The scenarios' category and the outcome-correct status of AAF v1.4 are unchanged. **Prespecified sensitivity analysis (for chair review):** every analysis comparing the versions is repeated on the six scenarios excluding S4 and S8; a conclusion is reported as robust only if its direction is the same in the six-scenario analysis.\n- Version B reasons restate only what the recorded v1.4 decision used (the domain signals, the priority rule, what the action does); no reasoning was added that AAF did not apply. \"Restore computing resources\" is the participant label for the recorded action \"Mitigate and monitor\"; \"Change the number of copies\" for \"Scale adjustment\".\n")
P("### A.1 " + section("## 1. Selection rule and draw", "## 2. Participant-facing")[len("## 1. "):].replace("\n## ", "\n### "))
body4 = section("## 4. Researcher-only source-verification matrix", "## 5. Readability")
body4 = body4.replace("## 4. Researcher-only source-verification matrix", "### A.2 Source-verification matrix, O1 sets and measured outcomes").replace("\n### Scenario", "\n#### Scenario").replace("\n### Uncertainties", "\n#### Uncertainties")
P(body4)
P("### A.3 Other issues noted\n")
P("1. Stale or uncertain evidence is not represented (only Study 18 variants, without single-domain decisions); the fourth category covers missing evidence.\n2. The favourable share is fixed at 50% by design (AAF v1.4's measured accuracy is 70.0%); do not read participant agreement as AAF accuracy.\n3. Targets shown in the table are the studies' outcome thresholds; keep or remove.\n4. Independent verification of all participant-facing values, recommendations and label mappings: Appendix A.4.\n")
P('**Note to A.2:** for S4 and S8, Version A uses the teams\' recorded recommendations on the full-evidence record (S4: DevOps Rollback to stable deployment; SRE Mitigate and monitor; FinOps No action; Security No action. S8: DevOps No action; SRE No action; FinOps Scale adjustment; Security No action). The withheld-record recommendations listed in A.2 are kept for provenance.\n')
P(open('/home/claude/ops/irb_m3/verify_v3.md').read())
open('/home/claude/ops/irb_m3/irb_m3_scenarios_v3.md', 'w').write("\n".join(L))
for n, a, b in stats: print(n, f"A {a[0]:.1f}/{a[1]}", f"B {b[0]:.1f}/{b[1]}")
