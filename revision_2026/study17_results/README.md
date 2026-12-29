# Study 17 results (unblinded 29 Dec 2026)

Everything here was produced after the author authorised unblinding (29 Dec 2026, 06:50 IST). No frozen file was changed.

**Frozen analysis outputs, written by the registered scripts:**
- `outcome_study17a/analysis17.json`, `outcome_study17b/analysis17.json`, `outcome_study17a/analysis17_pooled.json`: written by `outcome_study/analyze17.py`, unchanged since 2659ddd.
- `outcome_study17{a,b}/decisions/b3_derived.jsonl`: B3-14, derived by analyze17 as registered (Amendment 3 item 4).
- `revision_2026/results/oracle_sensitivity17.json`: written by `revision_2026/oracle_sensitivity17.py` (Amendment 22; SHA256 23b960ac…).
- `outcome_study17a/safeguard_b17.json`: written by `revision_2026/safeguard_b17.py` (Amendment 20; SHA256 6b02797e…).

**Contents of this folder:**
- `STUDY17_RESULTS.md`: the results report (revision 2).
- `STUDY17_FINAL_COMPLETENESS.md`: the blind completeness report (revision 2).
- `STUDY19_DETERMINATION_NOTE.md`: rules 6a/6b and Amendment 20. No decision is made in the note.
- `EXECUTION_CHRONOLOGY_snapshot_2026-12-29.md`: execution chronology as of unblinding.
- `independent_scorer/`: an independent re-scoring by a separate agent with no access to the frozen analysis code or results. `score.py` and `results.json` are kept exactly as produced, including its original absolute paths (`/home/claude/...`, `/tmp/indep17`). It agrees with the frozen output on every primary quantity. The one discrepancy (the failures-as-escalation tie-break) is explained in the report, §9.
- `supplementary/`, not registered scripts. Both import frozen analyze17 functions unchanged.
  - `sens_side_by_side.py`: primary vs the two registered majority-rule sensitivities, side by side.
  - `posthoc.py`: **post hoc, descriptive** comparisons (AAF-15 vs selected comparators; the AAF-14 error mechanism).
