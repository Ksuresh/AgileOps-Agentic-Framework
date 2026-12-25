#!/usr/bin/env python3
"""Independent Study 18 scorer (rule v14 only), written from the protocol text only
(STUDY18_PROTOCOL.md incl. amendments; STUDY17_PROTOCOL.md for O1 and the majority rule; INTERFACE18.md).
Standard library only. Reuses the author-independent Study 17 module indep_score17.py (same folder).
Usage:  python3 indep_score18.py <src_dir> <s18_dir> <out.json>
See SPEC_NOTES18.md for sources and interpretations.
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indep_score17 as S17  # noqa: E402

ARMS_DET = ["NONE", "ALL", "PLAY-S", "PLAY-G"]
ARMS_OUT = ["NONE", "PLAY-G", "PLAY-S", "AGENT", "AAF", "ALL"]
CLEAN = ("H", "S", "C")
TYPES = ["H", "S", "C", "A1", "A2", "A3", "A4"]
RULE = "v14"


def warn(msg):
    sys.stderr.write("WARNING: " + msg + "\n")


def o1_sets(src_dir):
    """O1 per Study 17 case, exactly as in the Study 17 scorer."""
    with open(os.path.join(src_dir, "calibration", "calibration.json")) as fh:
        thr = json.load(fh)["p95_threshold_ms"]
    out = {}
    for cid, ms in S17.load_measurements(src_dir).items():
        svc = ms[0]["case"]["service"]
        if svc not in thr:
            raise SystemExit(f"no p95 threshold for service {svc!r} (case {cid})")
        viol = S17.violations_for_case(ms, float(thr[svc]))
        out[cid] = set(S17.oracle_sets(viol)[0])
    return out


def state_of(row):
    """Scored state of a decision row under rule v14, or None for a failed run."""
    if row.get("error") is not None:
        return None
    label = row.get(RULE)
    if label is None or str(label).strip() == "":
        return None
    st = S17.LABEL_TO_STATE.get(str(label).strip())
    if st is None:
        warn(f"unmapped {RULE} label {label!r} ({row.get('arm')}, {row.get('id')}); treated as failed run")
    return st


def load_rows(s18_dir):
    files = []
    det = os.path.join(s18_dir, "deterministic.jsonl")
    if os.path.exists(det):
        files.append(det)
    files += sorted(glob.glob(os.path.join(s18_dir, "llm_shard_*.jsonl")))
    runs = {}   # arm -> variant -> run -> state (completed runs only)
    gate = {}   # variant -> bool (non-error AAF-GATE rows)
    for path in files:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                arm, vid = r.get("arm"), r.get("id")
                if arm is None or vid is None:
                    continue
                if arm == "AAF-GATE":
                    if r.get("error") is None and isinstance(r.get("invoke"), bool):
                        gate[vid] = r["invoke"]
                    continue
                st = state_of(r)
                if st is None:
                    continue
                run = r.get("run")
                run = 0 if run is None else int(run)
                slot = runs.setdefault(arm, {}).setdefault(vid, {})
                if run in slot and slot[run] != st:
                    warn(f"{arm} {vid} run {run}: duplicate completed rows with different states; last kept")
                slot[run] = st
    return runs, gate


def main(src_dir, s18_dir, out_path):
    o1 = o1_sets(src_dir)
    with open(os.path.join(s18_dir, "variants.json")) as fh:
        variants = json.load(fh)
    vinfo = {}
    for v in variants:
        c17 = v["case17"]
        if c17 not in o1:
            warn(f"variant {v['id']}: case17 {c17} not in source measurements; skipped")
            continue
        vinfo[v["id"]] = {"type": v["type"], "case17": c17, "design": S17.design_of(c17)}

    runs, gate = load_rows(s18_dir)

    # decided state per arm and variant (majority rule of Study 17 Amendment 1 item 11)
    decided = {}
    for arm in ARMS_DET + ["AGENT"]:
        decided[arm] = {vid: S17.majority_state(runs.get(arm, {}).get(vid, {})) for vid in vinfo}
    decided["AAF"] = {}
    for vid in vinfo:
        g = gate.get(vid)
        if g is None:
            decided["AAF"][vid] = None
        else:
            decided["AAF"][vid] = decided["AGENT"][vid] if g else decided["NONE"][vid]

    correct = {}
    for arm in ARMS_OUT:
        correct[arm] = {vid: (st in o1[vinfo[vid]["case17"]])
                        for vid, st in sorted(decided[arm].items()) if st is not None}

    summary = {}
    for t in TYPES + ["all"]:
        keep = set(CLEAN) if t == "all" else {t}
        summary[t] = {}
        for arm in ARMS_OUT:
            vals = [c for vid, c in correct[arm].items() if vinfo[vid]["type"] in keep]
            n, k = len(vals), sum(vals)
            summary[t][arm] = {"n": n, "O1": k, "ci": S17.wilson_pct(k, n)}

    clean_ids = sorted(vid for vid in vinfo if vinfo[vid]["type"] in CLEAN)

    def paired(a, b):
        a_only = b_only = ka = kb = n = 0
        per_design = {}
        for vid in clean_ids:
            ca, cb = correct[a].get(vid), correct[b].get(vid)
            if ca is None or cb is None:
                continue
            n += 1
            ka += ca
            kb += cb
            a_only += ca and not cb
            b_only += cb and not ca
            d = vinfo[vid]["design"]
            per_design[d] = per_design.get(d, 0) + int(ca) - int(cb)
        pos = sum(1 for x in per_design.values() if x > 0)
        neg = sum(1 for x in per_design.values() if x < 0)
        return dict(n=n, ka=ka, kb=kb, a_only=a_only, b_only=b_only, pos=pos, neg=neg)

    h1 = paired("AGENT", "PLAY-S")
    h3 = paired("AAF", "AGENT")
    gate_ids = [vid for vid in clean_ids if vid in gate]
    fired = sum(1 for vid in gate_ids if gate[vid])

    out = {
        "correct_v14": correct,
        "summary_v14": summary,
        "H18_1_exec": {"a_only": h1["a_only"], "b_only": h1["b_only"],
                       "p_exact": S17.binom_two_sided_sign(h1["a_only"], h1["b_only"])},
        "H18_1_design": {"designs_a_better": h1["pos"], "designs_b_better": h1["neg"],
                         "p_exact": S17.binom_two_sided_sign(h1["pos"], h1["neg"])},
        "H18_3": {"n": h3["n"], "acc_selective": f"{h3['ka']}/{h3['n']}",
                  "acc_always_on": f"{h3['kb']}/{h3['n']}",
                  "designs_selective_better": h3["pos"], "designs_always_on_better": h3["neg"],
                  "p_exact": S17.binom_two_sided_sign(h3["pos"], h3["neg"]),
                  "gate_activation": f"{fired}/{len(gate_ids)}"},
    }
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python3 indep_score18.py <src_dir> <s18_dir> <out.json>")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
