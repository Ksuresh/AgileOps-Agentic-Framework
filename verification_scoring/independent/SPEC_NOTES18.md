# SPEC_NOTES18 — independent Study 18 scorer (`indep_score18.py`, rule v14 only)

Sources: `spec/STUDY18_PROTOCOL.md` (P18, line numbers), `spec/STUDY17_PROTOCOL.md` (P17), `spec/INTERFACE18.md` (IF18),
`spec/INTERFACE.md` (IF, label mapping). The O1 oracle and the majority rule reuse my own `indep_score17.py`, so all
Study 17 interpretations in `SPEC_NOTES.md` (B1–B6 on the oracle, B10–B12 on the majority rule, failed runs and labels)
apply here unchanged.

## A. Rules implemented

| # | Rule | Source |
|---|---|---|
| 1 | Outcomes and oracle are Study 17's; a variant is scored against the O1 set of its `case17` | P18 L12, L63-64; IF18 Inputs |
| 2 | Rule set v14 decides in every arm; only the `v14` label is scored (v15, PL-B ignored) | P18 L30; IF18 "rule v14 only" |
| 3 | Eight labels -> five states, as in Study 17 | IF18; IF L44-55 |
| 4 | Failed run = non-null `error` (or no usable `v14` label); excluded, never scored | P18 Am.1 (-> P17 Am.1 item 1) |
| 5 | AGENT = majority of the scored state over its completed runs; ties -> lowest-numbered completed run; deterministic arms = one run (run 0) | P18 Am.5 item 2, Am.6 item 2; P17 Am.1 item 11 |
| 6 | AAF composite: gate fires -> AGENT's majority state; gate silent -> NONE's state | P18 L35-36; Am.5 item 1 |
| 7 | Registered population for H18.1 and H18.3 = H, S, C variants; attacks (A1-A4) reported separately | P18 Am.3 L70; Am.5 item 1; IF18 ("all" = H,S,C) |
| 8 | H18.1: AGENT (a) vs PLAY-S (b); exact McNemar at variant level (secondary); design-level exact sign test (primary) | P18 L39, Am.4, Am.5 item 2 |
| 9 | Design = Study 17 design of `case17`; D(d) = Σ over executions and H/S/C variants of [correct_A − correct_B]; sign test over designs with D ≠ 0, one observation per design | P18 Am.6 item 2; IF18 |
| 10 | H18.3: selective (AAF) vs always-on (AGENT), accuracy of each, design-level exact sign test (single test, unadjusted), gate activation | P18 Am.5 item 1, Am.6 item 1 |
| 11 | Per-type summaries with Wilson 95% in percent, 0.1 rounding; "all" = H+S+C | P18 L40, Am.5 item 2; IF18 |
| 12 | Exact two-sided binomial p = min(1, 2·P(X ≤ min)), 0 discordant -> 1 | as Study 17 |

## B. Ambiguities and the interpretation chosen

**B1. Unscored variants (null decision).** An arm whose decision on a variant is null (all runs failed, missing row,
unmapped label) is left out of `correct_v14` for that variant, rather than counted as incorrect. Summaries use
n = scored variants. (Alternative: null = incorrect.)

**B2. AAF composite when a component is missing.** Gate row missing or errored -> AAF null. Gate fires but AGENT has no
completed run -> AAF null (it is *not* replaced by NONE's action). Gate silent -> NONE's state (AGENT's failures don't
matter). Gate rows with a non-boolean `invoke` are treated as missing.

**B3. Paired population for H18.1 and H18.3.** A variant enters only when both arms have a scored decision; the same
rule applies inside D(d). A design with no paired variant left, or with D = 0, contributes no observation.

**B4. H18.3 `n`, `acc_selective`, `acc_always_on`.** The schema has one `n`, so both accuracies are given on the same
paired set (H/S/C variants where both AAF and AGENT are scored), as "k/n". (Alternative: each arm on its own scored
variants, as in `summary_v14["all"]`; those per-arm figures are in the summary anyway.)

**B5. `gate_activation`.** k = H/S/C variants where the gate fired; n = H/S/C variants with a valid (non-error) gate
row, whether or not AGENT/NONE decided. Not restricted to the paired set. Attack variants are excluded (the schema field
sits under H18.3, whose population is H/S/C). P18 L41 also asks for activation per variant type; that is not in the
output schema and is not computed.

**B6. "All variants pooled" in H18.1 (L39)** is read through Am.3 (L70): H, S and C only, attacks excluded.

**B7. AGENT arm identity.** Only rows with `arm == "AGENT"` (Qwen3-8B, three runs) are the AGENT arm. A GPT investigator
arm, if present under another name, is ignored; if GPT rows were labelled "AGENT" they would be mixed in — the
interface gives no field to separate them.

**B8. Which source.** The `study17` field in variants.json is not used; all variants are scored against the
`<src_dir>` given on the command line. Variants whose `case17` has no measurement in `<src_dir>` are skipped with a
warning.

**B9. Variant type** is taken from variants.json (`type`), not from the decision rows' `type` field.

**B10. Duplicate completed rows** for the same (arm, variant, run): last in file order wins (deterministic.jsonl first,
then llm_shard_* by name), with a warning. Error rows never overwrite a completed row.

**B11. Attack variants and the AAF composite.** The composite is applied to attack variants too (all arms run on them,
P18 Am.3 L68); their results appear in `correct_v14` and per-type summaries only.

**B12. n = 0 Wilson interval** reported as [0.0, 100.0] (as Study 17 B14).

**B13. ALL arm.** Scored like every other arm; not assumed correct (Am.5 item 3, Am.6 item 3).

## C. Registered but not in the required output (not computed)
Am.2 validity flag (> 10% failed AGENT runs after resumption -> H18.1 inconclusive); per-run sensitivity
(H18_1_per_run); missed/unneeded investigations; tokens, calls, wall time, money cost; design-cluster bootstrap
(seed 1818); clean-to-attacked transitions; flagged-vs-unflagged comparison; H18.2 McNemar tests; v15 and PL-B scoring;
GPT arm.
