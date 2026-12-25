# Pre-unblinding scoring verification: Studies 17 and 18 (synthetic data only)

**Status:** draft 2, approved by the author (25 Dec, 13:19 IST); committed as the pre-unblinding verification record (commit SHA recorded in the research chronology). Originally 25 Dec 2026, about 13:35 IST. Authorised by the author at 13:03 IST. Study 17 and Study 18 comparisons complete.

**Blindness:**
- No real decision was scored, and no real accuracy, oracle agreement or hypothesis result was computed or inspected.
- All runs of the frozen analysis code used synthetic directories under `/tmp`.
- The only reads of real study files were data-quality counts on measurement inputs (missing p95, mixed feature delivery, composition fields) and decider *names*. None involves decisions or oracle sets.

**Frozen code:** unchanged (`git status` shows only the new `verification_scoring/` directory). No workflow was triggered and no paid service was used.

## 1. Method
1. **Independent implementation.**
   - A separate agent was given only the protocol texts (Study 17 with all amendments, Studies 9–16 oracle origin, Study 18) and an interface file.
   - The interface file gives data formats, the registered eight-label → five-state mapping (registered by reference in the protocol) and an output schema.
   - The agent had no access to the repository code or to any real data.
   - It wrote `indep_score17.py`, `SPEC_NOTES.md` (23 rules with protocol sources, 23 ambiguities B1–B23) and a self-test (40/40 passed).
2. **Synthetic data with predetermined expectations** (`synth17.py`).
   - 28 cases (14 designs × NEW/ANCHOR): 24 primary fault cases, one S1P design and one healthy control design.
   - Five outcome patterns:
     - unique best;
     - a three-way tie with an O2 tie-break;
     - all five tied (non-discriminating);
     - averaging and boundaries (mean p95 above the threshold; mean error rate 0.95 below 1%; CVE in one replicate only; mean footprint exactly 300);
     - p95 missing in both replicates.
   - Designed decisions for 20 deciders, including:
     - majority-rule probes: majority; no majority → run 1; a failed run with a 1–1 split → lowest completed run; all failed → no decision; two labels mapping to one state; escalate + review scaling → none;
     - one decider missing from a family (p = 1);
     - `-W` and `-NB` rows that must be ignored.
   - `EXPECTED.json` is derived from the design with textbook formulas (exact binomial McNemar, exact sign test, Holm step-down, Wilson). It does not import experiment code.
   - A separate ambiguity probe (`synth17amb`) holds one case whose best action has p95 missing in one replicate only.
3. **Three-way comparison** (`compare17.py`): frozen (`analyze17.py` output, plus `oracle_sensitivity17.o3_set` on the frozen outcome table) vs independent vs expected. Compared:
   - per-case O1, O2, violations, design and discriminating flags;
   - O3-SRC…O3-CRS;
   - decided states after the majority rule;
   - per-decider n, O1 and O2 with Wilson intervals on the primary set;
   - execution-level McNemar (a-only, b-only, exact p, Holm) for H17.1, H17.2, H17.3, H17.6 and H17.7;
   - design-level sign tests for the same families.
4. **End-to-end dry runs on synthetic data:**
   - `analyze17.py` (full output);
   - `oracle_sensitivity17.main()` and `oracle_sensitivity18.main()` called as functions, so their result files are **not** written into the repository;
   - `study18.py KIND=det`, which built 23 variants of every type: H, S, C, A1–A4;
   - the Study 18 LLM-investigator path with a stub model (`dryrun18.py`): valid tools, full budget, invalid tool, repeated tool, non-JSON reply, raised model failure;
   - `analyze18.py`.

## 2. Results: Study 17
- **Frozen vs expected:** 0 substantive differences. 5 representational differences:
  - an all-failed case is absent in the frozen output, null in the expected;
  - a missing decider has counts `None` in the frozen output, 0 in the expected.
- **Independent vs expected:** 0 differences.
- **Frozen vs independent:** the same 5 representational differences; 0 substantive.
- **Covered and agreeing:**
  - the action mapping (all 8 labels);
  - replicate averaging; per-service thresholds; boundary handling (> vs ≥); any-replicate security;
  - O1 ties; O2 tie-break; discriminating flag; S1P exclusion; fault definition (including 5 replicas);
  - all six O3 orderings;
  - the majority rule and failed runs;
  - Wilson intervals (percent, 0.1);
  - exact McNemar; design-level sign test; Holm, including a missing decider as p = 1.
- **End-to-end:** `analyze17.py` produced its full output, including the bootstrap, ladder, strata, H17.5 and withheld sections, without error. `oracle_sensitivity17` ran without error on the synthetic data.

## 3. Results: Study 18 (dry run)
- **Deterministic run:** `study18.py` (KIND=det) built all variant types and wrote the deterministic arms and the AAF-GATE rows.
- **Investigator path (stub model):** 69 AGENT rows with 12 error rows from the stub failure.
  - The 3-call budget was respected in every row; rows had 0–3 tools.
  - Invalid or repeated tools stopped the loop and were flagged `valid: false`.
  - Non-JSON replies stopped the loop.
- **Analysis:** `analyze18.py` and `oracle_sensitivity18` ran end to end without error.
- **Independent Study 18 scorer** (`indep_score18.py`; `SPEC_NOTES18.md`: 12 rules, ambiguities B1–B13; self-test 11/11): compared with the frozen `analyze18.py` on the same synthetic dry-run data. Compared items:
  - per-type and per-arm n, O1 and Wilson interval for v14 (H, S, C, A1–A4, all);
  - H18.1 execution-level McNemar;
  - H18.1 design-level sign test;
  - H18.3 (paired n, both accuracies, design counts, exact p, gate activation).

  **0 substantive differences.** 3 Wilson lower bounds differ by 0.1 (D-8).
- **Limitation:** the Study 18 synthetic data were not designed with predetermined expectations (unlike Study 17), so this is a **two-way** agreement check between implementations. The majority rule, mapping and oracle it relies on were verified three-way in Study 17.

## 4. Discrepancies and interpretation differences
None of these is a defect requiring a change to frozen code. All are recorded for the methods section.

| # | Item | Frozen behaviour | Independent (protocol-only) reading | Material for the real data? | Proposed resolution (approval needed for any change) |
|---|---|---|---|---|---|
| D-1 | p95 missing in **one** replicate only (ambiguity B2) | mean of the available replicate (no reliability violation if that value is within threshold) | reliability violation (Amendment 22: "p95 is missing") | **No:** 0 state-pairs in 17a and 0 in 17b have p95 missing in exactly one replicate (also 0 in both) | No code change. State in the methods: "no outcome had p95 missing in only one replicate". Rule unchanged |
| D-2 | `feature_delivered` across replicates (B5) | delivered only if **all** replicates delivered | mean share delivered, then footprint | **No:** 0 state-pairs with mixed delivery in 17a and 17b | No change; state in the methods |
| D-3 | Fault definition, intended vs realised composition (B7) | realised (measured) `current` | intended `design_current`, falling back to `current` | **No:** fault status identical under both in 17a and 17b (0 differences) | No change; state in the methods |
| D-4 | Wilson interval when n = 0 (B14); k = 0 display | [0.0, 0.0] when n = 0; lower bound printed as "-0.0" when k = 0 (floating-point sign) | [0.0, 100.0] | Cosmetic only. n = 0 arises only for an absent decider; "-0.0" affects table display, not values | No code change. **Reporting layer (author decision, 13:19 IST):** an interval for a missing sample (n = 0) is reported as **N/A**, and "-0.0" is printed as "0.0". Frozen analysis output unchanged |
| D-5 | Duplicate completed rows for one (decider, case, run) (B11) | every row counts as a run in the majority vote | last row kept | **Unknown until completion.** It could arise after a resume | Add to the completeness check: count duplicate non-error (decider, case, run) rows. If any exist, **stop and report** before analysis |
| D-6 | Action label outside the 8 registered labels (B12) | maps to an undefined state that can enter the majority vote | treated as a failed run | **Unknown until completion** | Add to the completeness check: count unmapped labels per decider. If any exist, **stop and report** |
| D-7 | Representation of missing deciders and all-failed cases | absent / `None` | 0 / null | None | None |
| D-8 | Wilson z value | z = 1.96 | z = 1.959964 | Cosmetic: a 0.1-point difference in a rounded bound in rare cases (e.g., 3/3: 43.8 vs 43.9) | No change. The paper states z = 1.96 (the frozen value) |
| D-9 | Study 18 AAF composite when the gate fires but every AGENT run failed | (frozen: AGENT's state absent → AAF has no decision for that variant; same as the independent reading) | no decision; no fallback to NONE | Unknown until completion; it requires all three AGENT runs of a variant to fail | Report the count in the Study 18 completeness report |
| D-10 | Study 18 validity flag (Amendment 2: H18.1 inconclusive if more than 10% of AGENT runs fail) | not in the analysis JSON reviewed here | not computed (outside the schema) | Must be checked at completion | Compute the AGENT failure rate in the Study 18 completeness report (technical count) before unblinding |

**Defect found in my own verification tooling (not frozen code):** `compare17.py` first lost its second command-line argument, so the independent comparison was skipped. Fixed and re-run.

## 5. Pending
1. **Done:** independent Study 18 scorer and comparison (§3).
2. **Completeness checks D-5, D-6 (Study 17) and D-9, D-10 (Study 18)** to be added to the Study 17 completeness report, before any unblinding. They are technical (counts only; no accuracy).
3. **Tables and figures:** no frozen table or figure script exists yet for Studies 17–18 (the frozen outputs are the analysis JSON files). Any formatting script will be new code, dry-run on these synthetic outputs before use.
4. Commit of `verification_scoring/` (new directory, outside workflow trigger paths), only after the trigger guard reports 0 workflows, and only with the author's approval.

## 6. Files (all new; frozen code unchanged)
- `verification_scoring/synth17.py`: synthetic Study 17 data and predetermined expectations; ambiguity probe.
- `verification_scoring/compare17.py`: three-way comparison. It refuses directories without `EXPECTED.json`.
- `verification_scoring/synth18.py`, `verification_scoring/dryrun18.py`: Study 18 synthetic source and stub-model dry run. Both refuse non-`/tmp` paths.
- Independent implementation (outside the repository, produced by the independent agent): `indep17/work/indep_score17.py`, `indep_score18.py`, `SPEC_NOTES.md`, `SPEC_NOTES18.md`, `selftest.py`, `selftest18.py`. To be copied into `verification_scoring/independent/` when committed, so the verification is reproducible.

## 7. Conclusion (pre-unblinding)
- No defect was found in the frozen Study 17 or Study 18 scoring or analysis code. Every difference is either an interpretation of a point the protocol leaves open, or cosmetic.
- The three interpretation points that the measurement data could resolve (D-1 to D-3) do not occur in the real data.
- Four checks remain for the completeness reports, all technical counts: duplicate rows, unmapped labels, the AAF-no-decision case, and the AGENT failure rate.
- With the analysis pipeline verified, the post-completion steps are:
  1. completeness report and these four checks;
  2. the author's unblinding authorisation;
  3. running the frozen analysis once;
  4. re-running the independent scorers on the real data as the independent check, and comparing.

## 8. Author conditions (13:19 IST) carried forward
- Missing-sample confidence intervals are reported as **N/A** in the reporting layer.
- The Study 18 verification is **two-way** (no predetermined expectations); this limitation is retained.
- All four completeness checks (D-5, D-6, D-9, D-10) are to be completed before unblinding.
- The registered Study 18 investigator-failure validity criterion (Study 18 Amendment 2: H18.1 is reported as inconclusive if more than 10% of AGENT runs fail) is applied **without modification**.
- No real accuracy or oracle-agreement result is to be inspected until explicitly authorised.
- **Study 18 applications:** its frozen protocol (§Material) states "Study 17's measured cases (replicate-1 snapshots; Study 17's outcomes and oracle)". The frozen Study 17 protocol defines Study 17 as **Studies 17a (Online Boutique) and 17b (Sock Shop)**. Study 18 therefore uses **both applications**, by reference; its own protocol does not name them separately. The frozen code's default sources (`S18_SOURCES = outcome_study17a outcome_study17b`) are consistent with this.

## 9. Synthetic data included
`verification_scoring/synthetic/` contains the generated synthetic inputs and every output used here:
- `synth17/` (with EXPECTED.json and the frozen analysis output);
- `synth17amb/`;
- `synth18src/`;
- `synth18out/` (variants, deterministic rows, stub-model AGENT rows, the frozen analysis output);
- `indep_outputs/`.

All of it is synthetic; none of it derives from real measurements or decisions.
