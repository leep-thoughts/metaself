"""
E6 follow-up: is roytburg's near-0 pooled slope a dilution by the opponent?

From results/analysis/samepair_units.csv (one value per judge x target x opponent):
    pooled         one line per judge over all its dots (as in analysis/samepair.py)
    per opponent   one line per judge x opponent (x then varies only with the target), median over them
    proxy gap      as pooled, but x = logit(target solve rate) - mean logit(comparison models')
                   (roytburg's proxies; for the other measures just the target's strength vs the pool)
95% intervals from a two-way bootstrap resampling judges and targets.

Run with: python -m analysis.samepair_slopes    writes results/analysis/samepair_slopes.csv
"""

from paths import RESULTS
import json
import os

import numpy as np
import pandas as pd

from analysis.roytburg import family
from analysis.samepair import TAG

HERE = RESULTS
N_BOOT = 500
lg = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))


def slope(df, by):
    s = [np.polyfit(g.x, g.y, 1)[0] for _, g in df.groupby(by) if g.x.nunique() >= 3]
    return np.median(s) if s else np.nan


def boot(df, by):
    judges, targets = df.judge.unique(), df.target.unique()
    cell = {k: g for k, g in df.groupby(["judge", "target"])}
    rng = np.random.default_rng(0)
    out = []
    for _ in range(N_BOOT):
        ts = rng.choice(targets, len(targets))
        parts = []
        for n, j in enumerate(rng.choice(judges, len(judges))):
            p = [cell[(j, t)] for t in ts if (j, t) in cell]
            if p:
                parts.append(pd.concat(p).assign(judge=f"{j}#{n}"))
        out.append(slope(pd.concat(parts), by))
    return np.nanpercentile(out, [2.5, 97.5]).tolist()


def main():
    q = json.load(open(os.path.join(HERE, f"{TAG}_summary.json")))["solve_rate"]
    u = pd.read_csv(os.path.join(HERE, f"{TAG}_units.csv")).dropna(subset=["value"])
    pools = {J: sorted(g.target.unique()) for J, g in u.groupby("judge")}
    u["x_proxy"] = [lg(q[t]) - np.mean([lg(q[c]) for c in pools[j] if c != t]) for j, t in zip(u.judge, u.target)]
    rows = []
    for (s, m), g in u.groupby(["set", "measure"]):
        if s not in ("as published", "second judge"):
            continue
        for name, xcol, by in (("pooled", "x", ["judge"]), ("per opponent", "x", ["judge", "opponent"]),
                               ("proxy gap", "x_proxy", ["judge"])):
            d = g.assign(x=g[xcol], y=g.value)
            rows.append({"set": s, "measure": m, "fit": name, "slope": slope(d, by), "ci": boot(d, by)})
        print(s, m, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(HERE, f"{TAG}_slopes.csv"), index=False)
    r["ci"] = r.ci.map(lambda c: f"[{c[0]:+.3f}, {c[1]:+.3f}]")
    print(r.pivot_table(index=["set", "measure"], columns="fit", values=["slope", "ci"], aggfunc="first").round(3).to_string())


if __name__ == "__main__":
    main()
