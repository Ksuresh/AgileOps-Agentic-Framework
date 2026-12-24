"""Freeze study artifacts: writes <dir>/MANIFEST.sha256 (sha256 of every measurement, calibration, decision and log file
under the given study folders). Run after each data commit; the manifest is committed with the data (Amendment 2).
Usage: python revision_2026/hash_manifest.py outcome_study17a outcome_study17b outcome_study18"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in sys.argv[1:]:
    base = ROOT / d
    lines = []
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}")
    (base / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")
    print(d, len(lines), "files")
