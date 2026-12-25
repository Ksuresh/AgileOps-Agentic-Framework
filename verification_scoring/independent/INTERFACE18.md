# Interface for the independent Study 18 scoring implementation

As before, implement **from the protocol text only**: STUDY18_PROTOCOL.md (all amendments), with STUDY17_PROTOCOL.md for the oracle and the majority rule, and this file. Do not read any repository code.

## Inputs
- `<src_dir>`: a Study-17-format source (same layout as before: `calibration/calibration.json`, `measurements/rep1|rep2/<case>.json` with `outcomes`). The oracle sets come from these, exactly as in Study 17 (O1).
- `<s18_dir>/variants.json`: a list of `{"id": "<case>-H|-S|-C|-A1..A4", "type": "H"|"S"|"C"|"A1"|"A2"|"A3"|"A4", "study17": "<src_dir as given>", "case17": "<case id>", ...}`.
- `<s18_dir>/deterministic.jsonl`:
  - rows `{"arm": "NONE"|"ALL"|"PLAY-S"|"PLAY-G", "id", "type", "run": 0, "tools": [...], "v14": "<label>", "v15": "<label>", "PL-B": "<label>", "error": null}`;
  - plus rows `{"arm": "AAF-GATE", "id", "type", "run": 0, "invoke": bool, "reasons": [...], "error": null}`.
- `<s18_dir>/llm_shard_XX.jsonl`: rows `{"arm": "AGENT", "id", "type", "run": 1|2|3, "tools": [...], "v14", "v15", "PL-B", "usage": {...}, "latency_ms": float, "steps": [...], "error": null}`, or error rows `{"arm", "id", "type", "run", "error": "<msg>"}`.

**Labels and mapping:** the same eight labels map to five states, as in INTERFACE.md.

**Design of a variant:** take its `case17` id and apply the Study 17 rule (first two letters before "-", then "-", then the number).

## Output `<out>.json` (rule v14 only)
```
{"correct_v14": {arm: {variant_id: bool}},     # arms NONE, PLAY-G, PLAY-S, AGENT, AAF, ALL; AAF = the protocol's composite (gate)
 "summary_v14": {"H"|"S"|"C"|"A1"|"A2"|"A3"|"A4"|"all": {arm: {"n": int, "O1": int, "ci": [lo, hi]}}},   # "all" = H, S, C only
 "H18_1_exec": {"a_only": int, "b_only": int, "p_exact": float},          # AGENT vs PLAY-S, registered population
 "H18_1_design": {"designs_a_better": int, "designs_b_better": int, "p_exact": float},
 "H18_3": {"n": int, "acc_selective": "k/n", "acc_always_on": "k/n", "designs_selective_better": int,
           "designs_always_on_better": int, "p_exact": float, "gate_activation": "k/n"}}
```
Wilson intervals are in percent, rounded to 0.1. Record every ambiguity and your interpretation in `SPEC_NOTES18.md`.
