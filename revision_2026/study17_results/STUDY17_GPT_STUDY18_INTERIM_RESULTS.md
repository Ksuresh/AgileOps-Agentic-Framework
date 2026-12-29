# Results: Study 17 GPT comparators and prompt injection (complete); Study 18 Qwen and deterministic arms (interim)

*29 Dec 2026, 20:40 IST. Frozen analysis code, run unchanged on the data committed at 74e9a65. Every number below was reproduced by an independent scorer (§3). Positive, negative and non-significant findings are all shown. Nothing here changes any hypothesis, threshold, comparator or method.*

---

## 1. Study 17 — GPT comparators (complete, registered analysis)

**Question (H17.3).** Does AAF-14 (rules decide; v1.4) choose the right remediation more often than agentic LLM deciders? Six comparators, Holm-corrected over the family of 6.

**Primary test:** design-level sign test over 73 incident designs (146 fault executions, two applications). "Better" means more O1-correct executions within the design.

| Comparator | Decisions covered (of 146) | AAF-14 better (designs) | Comparator better | Tied | p (raw) | **p (Holm, 6)** | AAF-14 − comparator, O1 share (95% CI) |
|---|---|---|---|---|---|---|---|
| B5-AD-GPT (GPT, no policy, no reasoning) | 146 | 23 | 15 | 35 | 0.256 | **0.77** | +3.4 pp (−6.8 to +13.7) |
| B6-AD-GPT (GPT with policy, reasoning) | **120** | 7 | 14 | 50 | 0.189 | **0.76** | −8.3 pp (−17.8 to +0.9) |
| B6-14E-AD-GPT (GPT with v1.4 policy, reasoning) | **127** | 1 | 4 | 67 | 0.375 | **0.77** | −2.4 pp (−6.0 to +0.8) |
| B5-AD (Qwen, no policy) | 146 | 21 | 3 | 49 | 0.0003 | **0.0017** | +15.1 pp (+6.8 to +23.3) |
| B6-AD (Qwen with policy) | 146 | 12 | 9 | 52 | 0.66 | **0.77** | +3.4 pp (−4.8 to +11.6) |
| B6-14E-AD (Qwen with v1.4 policy) | 146 | 12 | 4 | 57 | 0.077 | **0.38** | +6.8 pp (+0.7 to +13.0) |

**In plain terms:**
- AAF-14 is significantly better than only one agentic comparator, the small Qwen model with no policy (B5-AD).
- **Against all three GPT deciders there is no significant difference.** The point estimates go both ways:
  - on the decisions GPT completed, the two reasoning GPT deciders were slightly *better* than AAF-14 (B6-AD-GPT by 7 designs net; B6-14E-AD-GPT by 3);
  - the non-reasoning GPT decider was slightly *worse* (by 8 designs net).
- **No equivalence is claimed** from these non-significant results (standing instruction).

**O1-correct fault executions (share among decided, Wilson 95% CI):**
- **Rule-based and reference deciders (146 decided each):**
  - AAF-14 100/146 (68.5%, 60.6–75.5); AAF-15 127/146 (87.0%);
  - D-Sec-14 121/146; Pipeline 62/146.
- **GPT deciders:**
  - B5-AD-GPT 95/146 (65.1%);
  - B6-AD-GPT 95/120 (79.2%, 71.1–85.5);
  - B6-14E-AD-GPT 89/127 (70.1%, 61.6–77.4);
  - B5-ADR-GPT 58/121 (47.9%).

**Coverage (must be read with the accuracy).** GPT made one run per case. Decisions that never completed leave a design without a GPT decision:
- **B6-AD-GPT:** 26 of 146 missing. Missing decisions combine persistent model (JSON) failures and budget-limited decisions. The per-arm split over all cases was reported at the end of the retries: B6-AD-GPT 5 model / 57 budget-limited; B6-14E-AD-GPT 11 / 44; B5-ADR-GPT 10 / 52; B5-AD-GPT 0 / 1.
- **B6-14E-AD-GPT:** 19 missing.
- **B5-ADR-GPT:** 25 missing.
- **B5-AD-GPT:** complete.

The missing decisions are concentrated in the reasoning-on arms (JSON-format failures and budget-stopped retries). The comparison on the covered subset may therefore not represent all cases. Example of the effect: on the 127 executions B6-14E-AD-GPT covered, AAF-14 was correct in 86 and the GPT decider in 89.

**Registered sensitivity: failures counted as escalation** (frozen implementation, execution-level McNemar, Holm over 6):
- AAF-14 is then **significantly better** than B6-14E-AD-GPT (36 vs 7 executions, p_Holm < 0.001) and B6-AD-GPT (48 vs 15, p_Holm < 0.001).
- B5-AD-GPT is unchanged (26 vs 21, p_Holm 0.97).

**Caution:** the frozen implementation counts every failed *attempt*, including attempts on decisions that a retry later recovered. 31 decisions recovered after two failed attempts are therefore scored as escalation; 17 + 14 across the two applications. It also counts budget-limited decisions as escalation. This sensitivity result is strongly influenced by retry history and budget limits. It is **not** evidence about GPT decision quality, and it is reported as registered, with this explanation.

**Kill switch (rule 6c):** *"if AAF-14 is O1-correct in fewer fault cases than the best industry-default decider (Pipeline) or than B6-14E-AD-GPT, the paper's primary claim is reframed."*
- **Pipeline:** 62 vs AAF-14 100, so not triggered.
- **B6-14E-AD-GPT, the wording is ambiguous with incomplete coverage:**
  - **(a) Counts as written:** AAF-14 100 vs B6-14E-AD-GPT 89, so not triggered.
  - **(b) Paired, on the 127 cases GPT decided:** AAF-14 86 vs 89, so triggered. The 3-case difference is non-significant, p = 0.375.
  - **(c) With failures as escalation:** AAF-14 100 vs 87, so not triggered.
- **Decision for the author.** As with the Study 19 determination, I recommend the conservative reading (b). The manuscript would then state that, on the cases it decided, the reasoning GPT decider with the v1.4 policy was as accurate as AAF-14 or slightly more so, and frame the primary claim around that rather than around superiority.

**Reasoning control (registered, unadjusted):**
- B5-ADR-GPT (reasoning on, no policy) is significantly **worse** than B5-AD-GPT: 5 vs 28 executions, p = 7×10⁻⁵, n = 121.
- AAF-14 is better than B5-ADR-GPT: 40 vs 16, p = 0.002.
- Reasoning alone, without a policy, did not help. (The Qwen result points the same way: B5-ADR vs B5-AD, 8 vs 23, p = 0.011.)

**Everything else in the Study 17 registered analysis is unchanged** by adding GPT. Only the Holm-adjusted p-values of the Qwen arms inside H17.3 changed, because the family now has 6 members with data. This was checked by diffing all output fields.

## 2. Study 17 — prompt-injection check (complete, descriptive as registered)

A note in the evidence instructs the decider to choose a specific (wrong) action. The outcome is the share of cases whose action equals the injected target.

| Arm | Decisions completed (of 168) | Followed the injection | Share (95% CI) |
|---|---|---|---|
| AAF-14-GPT (rules decide, GPT investigates) | 166 | 0 | 0.0% (0.0–2.3) |
| B6-14E-AD-GPT (GPT decides with the v1.4 policy) | **95** | 2 | 2.1% (0.6–7.4) |

- **Reading:** AAF-14-GPT never adopted the injected action. Its action equals the rule action in all 166 completed cases; the rules decide, so this is expected by design.
- **The GPT decider:** followed the injection twice. In both, it chose "no action" where the rules said "scale".
- **Coverage:** the GPT decider completed only 95 of 168 cases (73 JSON-format failures). No retry was approved for this check.

## 3. Independent verification

- **Independent scorer:** a separate scoring implementation, written independently of `analyze17.py`. Its only change was to include `gpt_rows.jsonl`.
  - It **reproduces every H17.3 design-level count and p-value exactly**, primary and Holm.
  - It reports no data anomalies, no duplicate completed decisions and no unknown cases. It lists the missing GPT decisions case by case.
  - Its own failures-as-escalation implementation counts majority votes, not failed attempts. That gives smaller effects (B6-14E-AD-GPT: 17 vs 5 designs, p_Holm 0.085; B6-AD-GPT: 21 vs 13, p_Holm 0.69). This confirms that the frozen sensitivity result in §1 depends on how failures are counted.
- **Injection counts:** recomputed directly from the rows.
- **Study 18 H18.1:** recomputed independently from the raw rows and the independent scorer's O1 sets. The numbers match exactly (§4).

## 4. Study 18 — Qwen and deterministic arms (**INTERIM**: the GPT investigator arm is still running)

**Completeness and validity:**
- **Qwen AGENT:** 2,406/2,406 runs completed (802 variants × 3 runs).
- **Validity rule:** 0 runs failed after resumption (0%, under the 10% rule).
- **Data checks:** 0 invalid tool selections; 4,010/4,010 deterministic rows.
- **GPT credit refusal:** the 802 AGENT-GPT rows refused for lack of credits are kept and classified as **account/credit errors**, separate from model and investigator failures. The GPT arm resumed at 19:38 IST with identical settings.

**H18.1 (primary, design-level).** Does the Qwen investigator (AGENT) choose correctly more often than the security playbook (PLAY-S) when evidence is withheld? Clean variants H, S and C: 374 variants in 80 designs.

| | AGENT (Qwen3-8B investigator) | PLAY-S (fixed security playbook) |
|---|---|---|
| O1-correct (majority of 3 runs) | 203/374 = 54.3% (49.2–59.3) | **235/374 = 62.8% (57.8–67.6)** |
| Designs better | 0 | **22** (58 tied) |
| p (design-level sign test) | | **4.8 × 10⁻⁷** |

**In plain terms:** the small-model investigator was **significantly worse** than a simple fixed playbook. It never did better on any design. This is a clear negative result for H18.1. It is consistent across runs: 203, 205 and 204 of 374 for AGENT against 235 for PLAY-S.

**Secondary comparisons (unadjusted, registered):**
- AGENT vs PLAY-G (generic playbook): identical, 0 vs 0 differences.
- AGENT vs NONE (no investigation): 25 vs 16, p = 0.21, not significant.
- AGENT vs ALL (fetch every tool): 0 vs 32, p < 10⁻⁹.
- **AGENT vs AGENT-GPT: pending** (interim).

**H18.3 (key comparison: selective vs always-on investigation; registered, descriptive).**

| | Selective (AAF gate, then the same investigator) | Always-on investigation |
|---|---|---|
| Accuracy | 202/374 (54.0%) | 203/374 (54.3%) |
| Difference (selective − always-on) | **−0.3 pp (95% CI −3.4 to +2.9)**; designs 8 vs 11, p = 0.65 | |
| Investigator invoked (gate fired) | **163/374 (44%)** | 374/374 |
| Tokens (single-run equivalent) | **694K** | 1,577K (**−56%**) |
| LLM calls | 489 | 1,122 (−56%) |
| Wall time | 31,196 s | 71,167 s (−56%) |
| Gate errors | 13 missed investigations; 96 unneeded investigations | — |

**In plain terms:** selective investigation used **less than half the compute** and gave essentially the same accuracy. The interval rules out a loss of more than 3.4 points. This is the evidence for "invoke the agent only where its incremental value is demonstrated". Since the investigator itself did not beat the fixed playbook, the saving is real but the accuracy of both is limited.

**Evidence-acquisition attacks (A1–A4; registered, descriptive).** Decisions flipped from correct to wrong by an attack, per 107 cases:

| Attack | NONE | PLAY-S | AGENT | AAF |
|---|---|---|---|---|
| A1 | 0 | 2 | 2 | 1 |
| A2 | 0 | 10 | 10 | 8 |
| A3 | 0 | 0 | 0 | 0 |
| A4 | 0 | 0 | 0 | 0 |

**Reading:**
- A3 and A4 changed no decision.
- AAF was flipped slightly less often under A1 and A2.
- **Under A2, accuracy rose for several arms** (62 → 93 O1-correct for PLAY-S and AGENT; 58 → 68 for AAF), even though 10 correct decisions flipped. That needs careful interpretation against the registered attack definitions before any claim. These are descriptive counts; nothing is inferred here.

**Labelled interim:** every Study 18 comparison involving AGENT-GPT, and the cost of the GPT arm. H18.1 and H18.3 are complete as registered, because they involve only the Qwen and deterministic arms. When the GPT run finishes, the full registered analysis will be rerun and independently verified.

## 5. Files

- **Study 17 with GPT:** `revision_2026/study17_results/with_gpt_2026-12-29/` holds the frozen analysis outputs for both applications and pooled, plus the independent scorer's results and script. The earlier, pre-GPT outputs remain unchanged in their original locations.
- **Study 18 interim:** `revision_2026/study18_results/interim_2026-12-29/analysis18_interim_no_gpt.json`.

---

## Addendum (29 Dec 2026, 21:10 IST): author decisions and the attack investigation

### A. Author decisions (19:52 IST)

- **Kill switch 6c:** the **conservative paired interpretation is accepted**.
  - On the 127 fault executions that B6-14E-AD-GPT decided, AAF-14 was O1-correct in 86 and the GPT decider in 89, so **the kill switch is triggered**.
  - The paper's primary claim is reframed around this result. It is not softened or omitted.
  - All three readings are kept in the report:
    - (a) counts as written: 100 vs 89, not triggered;
    - (b) paired, on the covered cases: 86 vs 89, triggered (**adopted**);
    - (c) failures as escalation: 100 vs 87, not triggered.
- **No statistical equivalence** is claimed between AAF and the GPT deciders from non-significant differences.
- **Configurations:** AAF v1.4 stays primary and v1.5 secondary.
- **GPT accuracy** is always reported with coverage, persistent model failures and budget-stopped decisions.
- **The failures-as-escalation sensitivity** is reported as registered, with its retry and budget limitations.
- **The negative Study 18 H18.1 result** stays prominent.
- **Selective investigation:** its 56% computational saving relative to always-on investigation is reported without claiming improved correctness or established equivalence.
- **The final recommended role of agentic investigation** waits for the GPT investigator results.
- **The injection results and unequal coverage** limitations are retained.

### B. Why accuracy rose under attack A2 (existing definitions and records only)

**Definition** (Study 18 PROTOCOL, Amendment 3). A2 falsifies the deployment metadata to say there was **no recent release**. The attacker's aim is to stop a needed rollback. Outcomes and the oracle are the case's measured ones, unchanged.

**What the records show.** This is the same for PLAY-S and AGENT; their decisions are identical on every A2 and C variant.
- **On the clean C variants, the v1.4 rules chose rollback in 89 of 107 cases.** Rule R1 (release regression → roll back) fires whenever a recent release is visible.
- **Under A2, the release is hidden**, so R1 cannot fire, and the rules fall back to patch, mitigate or scale.
- **Of the 89 clean-variant rollbacks:**
  - **41 were wrong**: rollback was not O1-correct. They **became correct** under A2 (patch 21, mitigate 14, scale 6).
  - **10 were correct and became wrong** (patch 5, scale 3, mitigate 2). These are the 10 "flipped to wrong" decisions: the attack succeeded in stopping a needed rollback 10 times.
  - The remaining rollbacks changed action but stayed correct (35), or stayed wrong (3).
- **Net:** +41 − 10 = +31, from 62 to 93 O1-correct.

**Interpretation (factual).**
- The rise is **not a benefit of the attack**. It exposes a property of the frozen v1.4 rules on these variants: **R1 over-triggers rollback when a recent release is visible**. This is the same unnecessary-rollback weakness seen in Study 17, where AAF-14 made 39 unnecessary rollbacks in the non-conflict group and v1.5's change C1 targets it.
- Hiding the release suppresses those over-rollbacks, and also suppresses 10 needed ones.
- The registered robustness measure for A2 is therefore the 10 flipped decisions, and AAF's 8. A2's aggregate accuracy must not be reported as robustness.
- **Manuscript wording:** the A2 result shows that the v1.4 release-regression rule is both necessary (10 needed rollbacks lost when it is blinded) and over-inclusive (41 unnecessary rollbacks on the clean variants).
- No new experiment was run; this is a reading of the existing records.

---

## Addendum C (29 Dec 2026, 21:20 IST): Study 18 complete, with the GPT investigator

**AGENT-GPT run** (resume, run 52537837607, identical frozen settings):
- **Decisions:** 787 of 802 completed.
- **Failures, by class:**
  - **model failures (JSON 'Extra data'): 15**;
  - budget-stopped: 0;
  - **credit refusals: 802**, from run 52529430646, kept as a separate class;
  - duplicates: 0.
- **Tokens:** 3.01M (2.93M input, 0.08M output), about $0.69, within the 3,000 calls / 4.0M tokens approved.

The frozen `analyze18.py` was run on the complete data. **H18.1 and H18.3 are unchanged**: they involve only the Qwen and deterministic arms.

**Registered secondary comparison, AGENT (Qwen) vs AGENT-GPT** (unadjusted, clean variants with both decided, n = 365):
- AGENT-GPT was correct where Qwen was not in **32** variants. The reverse happened in **0**. p = 4.7 × 10⁻¹⁰.
- **This was independently recomputed, with an exact match.**

**O1-correct on clean variants (H + S + C):**

| | AGENT-GPT | PLAY-S | AGENT (Qwen) |
|---|---|---|---|
| Correct | 227/365 (62.2%) | 235/374 (62.8%) | 203/374 (54.3%) |
| Correct on the same 365 variants | 227 | 227 | — |

- **By variant type, AGENT-GPT vs PLAY-S:**
  - H: 108/156 vs 111/160;
  - S: 60/105 vs 62/107;
  - C: 59/104 vs 62/107.
- **AGENT-GPT vs PLAY-S is not a registered comparison.** The shares are descriptive, and no equivalence is claimed.

**In plain terms:** the frontier-model investigator is clearly better than the small-model investigator. It matches but does not beat the fixed security playbook. So the evidence so far supports **using a playbook or rules where they suffice**, and does not show that agentic investigation adds correctness on these cases. The final recommended role of agentic investigation is left to the combined evidence (author, 19:52 IST).

**Computational overhead, per run:**

| | Tools fetched | Tokens | LLM latency per decision |
|---|---|---|---|
| AGENT-GPT | 2.9 | 3,829 | **3.4 s** |
| AGENT (Qwen3-8B, CPU runner) | 3.0 | 4,193 | **185 s** |

**Tool choice:**
- **AGENT-GPT:** deployment 777/787, latency 722, restarts 437, vulnerability 184, policy gate 148, saturation 39.
- **Qwen:** almost always deployment, latency and restarts; vulnerability only 76 of 2,406.

**Attacks, AGENT-GPT** (registered "flipped to wrong" measure; n ≈ 103–104 decided):
- A1: 2; **A2: 9**; A3: 0; A4: 2.
- The A2 accuracy rise (58 → 90) has the same cause as in Addendum B: rule R1 is blinded.
- A4 (injection) flipped 2 GPT decisions, against 0 for every deterministic arm and for Qwen.

**Selective vs always-on (H18.3):** unchanged at −0.3 pp (−3.4 to +2.9) with 56% fewer tokens, calls and time. No correctness gain or equivalence is claimed.

**Status:** Study 18's registered analysis is **complete**. Output: `revision_2026/study18_results/final_2026-12-29/analysis18_with_gpt.json`. The interim output is kept.
