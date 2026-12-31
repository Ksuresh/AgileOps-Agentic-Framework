# Study 17 frozen analysis with the GPT rows: regenerated 31 Dec 2026 (13:31 IST)

**Why this folder exists (error disclosure).** The files committed on 29 Dec in
`with_gpt_2026-12-29/analysis17_*.json` (commit ca6ed846) do **not** contain the GPT
results: `analysis17_pooled.json` there is byte-identical to the pre-GPT output in
`outcome_study17a/` (written 06:51 IST, 29 Dec), and every GPT arm is marked
`"missing": true`. The GPT figures reported on 29 Dec were correct (they came from the
frozen run in the working directory and from the independent scorer), but the committed
copy of the frozen output was the stale pre-GPT file. Found 31 Dec 13:30 IST while
extracting unrounded p-values for the manuscript.

**What was done.** The frozen `outcome_study/analyze17.py` (sha256 39af967f…, unchanged)
was rerun on a temporary copy of `outcome_study17a/` and `outcome_study17b/`
(calibration, measurements, decisions incl. `gpt_rows.jsonl`: 17a 6055f5d7…, 17b f19a2d45…).
No code, data, scoring or setting was changed; no model call was made. The original
29 Dec files are left in place unchanged, per the amendment rule.

**Check.** The regenerated output reproduces exactly:
- the independent scorer (`with_gpt_2026-12-29/independent_scorer_results_gpt.json`)
  on H17.3 at design level (designs better/worse/tied, p, p_Holm) and on the bootstrap CIs;
- the reported registered failures-as-escalation sensitivity (execution-level McNemar):
  B6-14E-AD-GPT 36 vs 7 (p_Holm 5.4e-5), B6-AD-GPT 48 vs 15 (p_Holm 1.9e-4),
  B5-AD-GPT 26 vs 21 (p_Holm 0.97);
- the reasoning control: B5-ADR-GPT vs B5-AD-GPT 5 vs 28 (p 6.6e-5).

Non-GPT results are identical to the pre-GPT output.
