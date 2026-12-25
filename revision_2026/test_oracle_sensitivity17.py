"""Synthetic-data tests for revision_2026/oracle_sensitivity17.py (Amendment 22). No Study 17 data are read.
Run: python3 revision_2026/test_oracle_sensitivity17.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_sensitivity17 as O  # noqa: E402

ACTS = ("none", "rollback", "patch", "mitigate", "scale")
LABEL = {"none": "No action (observe)", "rollback": "Rollback to stable deployment", "patch": "Patch or block release",
         "mitigate": "Mitigate and monitor", "scale": "Scale adjustment"}


def acts(vec: dict) -> dict:
    """vec: action -> (S, R, C) as 0/1."""
    return {a: {"violations": {"security": bool(s), "reliability": bool(r), "cost": bool(c)}} for a, (s, r, c) in vec.items()}


def o1(a: dict) -> list[str]:
    n = {k: sum(v["violations"].values()) for k, v in a.items()}
    return sorted(k for k in n if n[k] == min(n.values()))


def check(name, got, want):
    assert got == want, f"{name}: got {got}, want {want}"
    print(f"ok  {name}: {got}")


# 1. Six distinct orderings exist
check("orders", sorted(O.ORDERS), sorted(["O3-SRC", "O3-SCR", "O3-RSC", "O3-RCS", "O3-CSR", "O3-CRS"]))
check("O3-RCS domains", O.ORDERS["O3-RCS"], ("reliability", "cost", "security"))

# 2. Author's example (Amendment 22 approval note): A=(0,1,1), B=(1,0,0), C=(1,0,1)
ex = acts({"A": (0, 1, 1), "B": (1, 0, 0), "C": (1, 0, 1)})
check("example O1", o1(ex), ["B"])
check("example O3-SRC", O.o3_set(ex, O.ORDERS["O3-SRC"]), ["A"])
check("example O3-SCR", O.o3_set(ex, O.ORDERS["O3-SCR"]), ["A"])
check("example O3-RSC", O.o3_set(ex, O.ORDERS["O3-RSC"]), ["B"])
check("example O3-CSR", O.o3_set(ex, O.ORDERS["O3-CSR"]), ["B"])

# 3. Motivating example (vulnerable, over-provisioned release; latency fine; previous release also vulnerable)
mv = acts({"none": (1, 0, 1), "rollback": (1, 0, 1), "patch": (0, 0, 1), "mitigate": (1, 0, 1), "scale": (1, 0, 0)})
check("motivating O1", o1(mv), ["patch", "scale"])
check("motivating O3-SRC", O.o3_set(mv, O.ORDERS["O3-SRC"]), ["patch"])
check("motivating O3-RSC", O.o3_set(mv, O.ORDERS["O3-RSC"]), ["patch"])
check("motivating O3-RCS", O.o3_set(mv, O.ORDERS["O3-RCS"]), ["scale"])
check("motivating O3-CSR", O.o3_set(mv, O.ORDERS["O3-CSR"]), ["scale"])

# 4. Ties kept: every action clean -> all five accepted under every ordering
clean = acts({a: (0, 0, 0) for a in ACTS})
for k, order in O.ORDERS.items():
    check(f"all-tied {k}", O.o3_set(clean, order), sorted(ACTS))

# 5. Strict priority overrides count: one top-domain violation is worse than two lower-domain violations
sp = acts({"none": (1, 0, 0), "rollback": (0, 1, 1), "patch": (1, 1, 1), "mitigate": (1, 1, 0), "scale": (1, 0, 1)})
check("strict O1", o1(sp), ["none"])
check("strict O3-SRC", O.o3_set(sp, O.ORDERS["O3-SRC"]), ["rollback"])

# 6. End to end on a synthetic table: scoring, diagnostics, replicate agreement, bootstrap path
table, dec = {}, {"AAF-14": {}, "PL-B": {}}
for i in range(12):
    vec = mv if i % 2 == 0 else sp
    cid = f"XX-{i:02d}-N"
    table[cid] = {"actions": vec, "O1": o1(vec), "O2": o1(vec)[:1], "fault": True, "design_stratum": "S4",
                  "design": f"XX-{i:02d}"}
    dec["AAF-14"][cid] = LABEL["patch"] if i % 2 == 0 else LABEL["rollback"]
    dec["PL-B"][cid] = LABEL["scale"] if i % 2 == 0 else LABEL["none"]
rep2 = {c: dict(t) for c, t in table.items()}
rep2["XX-00-N"] = dict(table["XX-00-N"], actions=clean)  # one case changes between replicates
res = O.evaluate(table, dec, [table, rep2])["primary_fault"]
acc = res["by_oracle"]
check("O1 AAF-14 correct", acc["O1"]["accuracy"]["AAF-14"]["O1"], 6)       # patch in {patch,scale}; rollback not in {none}
check("O1 PL-B correct", acc["O1"]["accuracy"]["PL-B"]["O1"], 12)
check("O3-SRC AAF-14 correct", acc["O3-SRC"]["accuracy"]["AAF-14"]["O1"], 12)
check("O3-SRC PL-B correct", acc["O3-SRC"]["accuracy"]["PL-B"]["O1"], 0)
d = res["diagnostics"]
check("diag O1 mean set size", d["O1"]["mean_set_size"], 1.5)
check("diag O3-SRC unique", d["O3-SRC"]["unique_pct"], 100.0)
check("diag O3-SRC differs from O1", d["O3-SRC"]["differs_from_O1_pct"], 100.0)
check("diag O1 differs from O1", d["O1"]["differs_from_O1_pct"], 0.0)
check("diag replicate agreement O3-SRC", d["O3-SRC"]["replicate_agreement"], "11/12")
assert res["by_oracle"]["O3-SRC"]["AAF14_minus"]["H17_1"]["PL-B"] is not None
print("ok  bootstrap AAF-14 minus PL-B present:", res["by_oracle"]["O3-SRC"]["AAF14_minus"]["H17_1"]["PL-B"])
print("ALL TESTS PASSED")
