# Interface for the independent scoring implementation (Study 17; Study 18 later)

You implement scoring from the **protocol text only**:
- STUDY17_PROTOCOL.md (with all its amendments);
- STUDIES_9_16_PROTOCOL.md (oracle origin);
- this interface file.

**Do not** read any code from the experiment repository, and do not search the filesystem for it. The protocol names code files; ignore those references.

This file gives only **data formats**, the **registered action-label mapping** and the **output schema**. Wherever the protocol defines something, the protocol governs.

## Input: one study directory `<dir>` (synthetic in this verification)

```
<dir>/calibration/calibration.json   {"p95_threshold_ms": {"<service>": <ms>, ...}, ...other keys you may ignore}
<dir>/measurements/rep1/<case_id>.json, <dir>/measurements/rep2/<case_id>.json   (one file per case per replicate)
<dir>/decisions/deterministic.jsonl  and  <dir>/decisions/llm_shard_XX.jsonl   (JSON lines)
```

**Measurement file (one case, one replicate):**
```
{"case": {"id": "SYN-01", "service": "svcA", "stratum": "S1"|"S2"|"S4"|"S1P",
          "previous": ["vuln", ...], "current": ["perf", "feature", ...], "replicas": 1|5, "sample": null|"A5",
          "design_previous": [...], "design_current": [...]},          (design_* optional = intended composition)
 "snapshot": {... same fields as an outcome ...},
 "outcomes": {"none"|"rollback"|"patch"|"mitigate"|"scale":
      {"http": {"latency_p95_ms": float|null, "error_rate_pct": float},
       "critical_cves_new": int, "secret_in_config": bool,
       "footprint_cpu_m": float, "feature_delivered": bool,
       "rollout_ok": bool, "warmup": {"ready": bool} (optional)}}}
```

**Case identity:**
- Case ids look like `SYN-01` (slot NEW) and `SYA-01` (slot ANCHOR).
- The **design** of a case is the first two letters of the part before the first "-", then "-", then the number. So `SYN-01` and `SYA-01` are both design `SY-01`, and a design has its NEW and ANCHOR executions.

**Decision row (JSON line):**
```
{"decider": "AAF-14", "case": "SYN-01", "run": 1|2|3 (absent for deterministic deciders = run 0), "action": "<label>"|null, "error": null|"<message>"}
```
- Rows with a non-null `error`, or a null or empty `action`, are failed runs.
- Variant suffixes `-W` (withheld) and `-NB` (no-baseline) may appear on case ids. Score only the full-evidence ids (no suffix) for the outputs below.

## Registered action-label mapping (frozen; given here because the protocol refers to it by reference)

| Recommendation label | Scored state |
|---|---|
| Rollback to stable deployment | rollback |
| Block release and fix pipeline | rollback |
| Patch or block release | patch |
| Mitigate and monitor | mitigate |
| Scale adjustment | scale |
| No action (observe) | none |
| Review scaling policy | none |
| Escalate for evidence/human review | none |

## Families (from the protocol)
- **EXPERTS:** D-DevOps-14, D-SRE-14, D-FinOps-14, D-Sec-14.
- **FIXED:** AlwaysRollback, Dominant, BlockAnyCVE.
- **H17.2** = AAF-14 vs EXPERTS + FIXED (Holm over 7).
- **H17.3** = AAF-14 vs LLM = [B6-14E-AD-GPT, B5-AD-GPT, B6-AD-GPT, B6-14E-AD, B5-AD, B6-AD] (Holm over 6).
- **H17.7** = AAF-14 vs [Canary, SecGate, Pipeline] (Holm over 3).
- **H17.1** = AAF-14 vs PL-B (unadjusted).
- **H17.6** = AAF-15 vs AAF-14 (unadjusted).
- A decider that is missing from the data counts as **p = 1** in its family.

## Output: write `<out>.json` with exactly these keys

```
{
 "cases": {case_id: {"O1": [states sorted], "O2": [states sorted], "fault": bool, "primary": bool,
                     "design": str, "discriminating": bool,
                     "violations": {state: {"reliability": bool, "security": bool, "cost": bool}}}},
 "decided_state": {decider: {case_id: state|null}},          # after the registered majority rule (primary rule)
 "summary_primary_fault": {decider: {"n": int, "O1": int, "O2": int, "O1_wilson95_pct": [lo, hi], "O2_wilson95_pct": [lo, hi]}},
 "exec_mcnemar": {"H17_1"|"H17_2"|"H17_3"|"H17_6"|"H17_7": {comparator: {"a_only": int, "b_only": int, "p_exact": float, "p_holm": float|null}}},
 "design_sign": {"H17_1"|"H17_2"|"H17_3"|"H17_6"|"H17_7": {comparator: {"designs_a_better": int, "designs_b_better": int, "p_exact": float, "p_holm": float|null}}},
 "O3": {case_id: {"O3-SRC": [states], "O3-SCR": [...], "O3-RSC": [...], "O3-RCS": [...], "O3-CSR": [...], "O3-CRS": [...]}}
}
```

**Conventions:**
- "a" is the first-named decider (AAF-14, or AAF-15 for H17.6).
- `primary` = in the primary analysis set as the protocol defines it (fault cases of the original sample, excluding the S1P sample).
- Summaries and tests use the **primary** fault cases.
- Wilson intervals are reported in **percent, rounded to 0.1**.
- `p_holm` is null for unadjusted tests.
- **Execution-level tests:** a case enters when both deciders have a decided state.
- **Design-level tests:** use the per-design difference in O1-correct executions, as the protocol defines.
- Write your own small module. Use the Python standard library only.
