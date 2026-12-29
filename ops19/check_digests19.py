"""Study 19: running OpenTelemetry Demo images must have the digests recorded at calibration (S19-A5 run 52503776951).
Usage: python ops19/check_digests19.py <current pod_image_ids file>. Exit 1 on any mismatch."""
import sys
from pathlib import Path

REF = Path(__file__).resolve().parents[1] / "outcome_study19" / "a5_logs" / "pod_image_ids_a5_52503776951.txt"


def load(p):
    m = {}
    for line in Path(p).read_text().splitlines():
        parts = line.split("\t")
        for i in range(1, len(parts) - 1, 2):
            if parts[i] and parts[i + 1]:
                m[parts[i]] = parts[i + 1].split("@")[-1]
    return m


ref, cur = load(REF), load(sys.argv[1])
bad = {k: (ref[k], v) for k, v in cur.items() if k in ref and ref[k] != v}
missing = sorted(k for k in cur if k not in ref)
print(f"digest check: {len(cur)} running images, {len(bad)} mismatched, not in reference: {missing}")
for k, (a, b) in bad.items():
    print(f"::error::digest mismatch {k}: calibration {a} now {b}")
sys.exit(1 if bad else 0)
