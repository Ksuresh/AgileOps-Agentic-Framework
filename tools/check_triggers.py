"""Guardrail: list every GitHub workflow that a push of the given commits would start, and whether it can use paid API
keys. Used by the local pre-push hook; exits 1 if any workflow would start that is not explicitly allowed via
ALLOW_WORKFLOWS="file1.yml file2.yml".
Usage: python tools/check_triggers.py <from_ref> <to_ref> <branch>"""
import fnmatch
import glob
import os
import subprocess
import sys

import yaml

frm, to, branch = sys.argv[1:4]
files = subprocess.run(["git", "diff", "--name-only", f"{frm}..{to}"], capture_output=True, text=True).stdout.split()
allowed = set((os.environ.get("ALLOW_WORKFLOWS") or "").split())
hits = []
for f in sorted(glob.glob(".github/workflows/*.yml")):
    text = open(f).read()
    y = yaml.safe_load(text)
    on = y.get(True) or y.get("on") or {}
    push = on.get("push") if isinstance(on, dict) else None
    if not push:
        continue
    branches = push.get("branches") or []
    if branches and not any(fnmatch.fnmatch(branch, b) for b in branches):
        continue
    paths, ignore = push.get("paths"), push.get("paths-ignore") or []
    matched = [c for c in files if (not paths or any(fnmatch.fnmatch(c, p) for p in paths))
               and not any(fnmatch.fnmatch(c, p) for p in ignore)]
    if matched:
        paid = "OPENAI_API_KEY" in text or "ANTHROPIC_API_KEY" in text
        hits.append((os.path.basename(f), paid, matched))
for name, paid, matched in hits:
    print(f"{'ALLOWED' if name in allowed else 'BLOCKED'}: {name}{' [uses paid API key]' if paid else ''} <- {matched[:5]}")
blocked = [h for h in hits if h[0] not in allowed]
print(f"files pushed: {len(files)}; workflows that would start: {len(hits)}; blocked: {len(blocked)}")
sys.exit(1 if blocked else 0)
