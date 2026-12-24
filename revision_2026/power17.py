"""Amendment 4: power of the design-level primary test (exact two-sided sign test over designs, Holm over m) by simulation.
Assumptions (stated, not estimated from Study 17): 37 fault designs, each executed on two services; the comparator is
correct with probability q per execution and AAF with probability q + delta; within a design the two executions of a
decider agree with probability rho beyond chance (rho = 0.8: executions of one design usually behave alike).
Writes revision_2026/power17.json."""
import json, random
from math import comb
from pathlib import Path

def sign_p(pos, neg):
    n = pos + neg
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(pos, neg) + 1)) / 2 ** n)

def draw(p, rho, rng):
    a = rng.random() < p
    b = a if rng.random() < rho else (rng.random() < p)
    return int(a) + int(b)

def power(delta, q=0.75, rho=0.8, designs=37, m=7, sims=4000, seed=17):
    rng = random.Random(seed)
    hit = 0
    for _ in range(sims):
        pos = neg = 0
        for _ in range(designs):
            d = draw(min(1, q + delta), rho, rng) - draw(q, rho, rng)
            pos += d > 0; neg += d < 0
        hit += sign_p(pos, neg) < 0.05 / m and pos > neg  # Holm's first step (the strictest), conservative
    return hit / sims

DESIGNS = 73  # Amendment 5 (was 37)
out = {"assumptions": {"designs": DESIGNS, "executions_per_design": 2, "comparator_accuracy": 0.75, "within_design_agreement": 0.8,
                       "test": "exact sign test over designs", "alpha": 0.05, "holm_first_step_m": [7, 6, 4, 3]}}
for m in (7, 6, 4, 3):
    out[f"m={m}"] = {f"delta={d}": round(power(d, designs=DESIGNS, m=m), 3) for d in (0.10, 0.15, 0.20, 0.25)}  # q + delta <= 1
Path(__file__).with_name("power17.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
