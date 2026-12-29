"""EXPLORATORY (added after boundary17.py was first run, 29 Dec 2026): which unresolved violations each decider leaves, whether O1 counted the decision correct, and whether some action could have cleared that domain. Reuses boundary17.py definitions."""
import sys
from collections import Counter
from pathlib import Path
src=(Path(__file__).resolve().parent / 'boundary17.py').read_text().split("res = {")[0].replace("Path(__file__).resolve().parents[3]","Path(__file__).resolve().parents[3]")
exec(src)
for d in ["AAF-15","AAF-14","D-Sec-14"]:
    cs=Counter(); cr=Counter()
    for c in primary:
        st=A.STATE_OF.get(dec[d][c]); a=table[c]["actions"][st]; ok="O1ok" if st in table[c]["O1"] else "wrong"
        if a["violations"]["security"]:
            cs[(st, ok, "S-clearable" if any(not x["violations"]["security"] for x in table[c]["actions"].values()) else "S-not-clearable")]+=1
        if a["violations"]["reliability"]:
            cr[(ok, "R-clearable" if any(not x["violations"]["reliability"] for x in table[c]["actions"].values()) else "R-not-clearable")]+=1
    print(d, "S left:", dict(cs)); print(d, "R left:", dict(cr))
