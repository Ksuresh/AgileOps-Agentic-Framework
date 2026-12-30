"""Infer the fixed jargon lexicon from raw answer rows (no access to analysis code).

Per row: jargon = 100 * count / len(answer.split()) (denominator confirmed: whitespace tokens give an
integer count for all 2,688 rows). Lexicon = minimal set of lowercase alphanumeric tokens whose
occurrence counts reproduce the per-row counts (MILP, L1 error). Tokens appearing in any zero-jargon
answer are excluded. Output: lexicon list + fit statistics.
Usage: python3 -I infer_jargon.py <answers.jsonl> <out.json>
"""
import json, re, sys
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

rows = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    n = len(r["answer"].split())
    rows.append((r["answer"], round(r["jargon"] * n / 100)))


def toks(t):
    return re.findall(r"[a-z0-9]+", t.lower())


zero = set()
for t, c in rows:
    if c == 0:
        zero |= set(toks(t))
cand = sorted({w for t, c in rows if c > 0 for w in toks(t)} - zero)
idx = {w: i for i, w in enumerate(cand)}
nr, nc = len(rows), len(cand)
X = np.zeros((nr, nc))
for i, (t, c) in enumerate(rows):
    for w in toks(t):
        if w in idx:
            X[i, idx[w]] += 1
y = np.array([c for _, c in rows], float)
A = np.hstack([X, -np.eye(nr), np.eye(nr)])
cost = np.concatenate([np.full(nc, 0.001), np.ones(2 * nr)])
integ = np.concatenate([np.ones(nc), np.zeros(2 * nr)])
b = Bounds(np.zeros(nc + 2 * nr), np.concatenate([np.ones(nc), np.full(2 * nr, np.inf)]))
res = milp(cost, constraints=LinearConstraint(A, y, y), integrality=integ, bounds=b,
           options={"time_limit": 500})
x = res.x[:nc] > 0.5
err = np.abs(X @ x - y)
out = {"lexicon": sorted(str(w) for w in np.array(cand)[x]),
       "rows_exact": int((err < 0.5).sum()), "rows": nr, "abs_err_total": float(err.sum())}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(out)
