# Study 19 results (unblinded 31 Dec 2026, 15:32 IST, by the author's authorisation; registration §11 step 8)

- `frozen_analysis_2026-12-31/`: frozen `outcome_study/analyze17.py` (sha256 39af967f…, unchanged), run on a copy of
  `outcome_study19/measure` (primary Study 19 analysis; file `analysis17_study19_alone_pooledformat.json` is the
  pooled-format output for the single folder) and, as the registered secondary analysis, pooled with 17a and 17b
  (`analysis17_pooled_3apps.json`; 17a/17b inputs include both GPT row files).
- `boundary_replication/`: registered replication of the Study 17 boundary analysis — frozen `boundary17.py`
  (a912994f…), `residuals17.py` (e06fd268…), `DEFINITIONS.md` (7c1f7222…), hash-checked by `run_boundary19.py`;
  the only change is the registered data-folder substitution (DIRS → outcome_study19/measure).
- Qwen coverage: 2,944 of 2,952 decisions (8 B6-AD single runs missing after 2 retry rounds; majority over the
  available runs, as the frozen analysis specifies; failures-as-escalation sensitivity reported).
- Independent verification: pending (separate scorer, own code).
