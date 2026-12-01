"""
E6 follow-up: evaluation accuracy and the pairwise null test, on identical rows.

Every judge rated the same targets against the same opponents on the same problems, so for one
target x opponent, judges can be compared on identical rows: only the judge changes.

x = the judge's accuracy, a judge property: on problems where exactly one answer is right, the
    probability of choosing it (ties count half), averaged over all its null rows.
y = each measure's null value for that target x opponent (all versions of analysis/samepair.py).
Cross-fitted: problems split at random into two halves; x from one half, y from the other, then
swapped (so a judge's verdicts on the same pairs never feed both x and y; HSPP is 1 - accuracy on
its own pairs otherwise).
Fit: per target x opponent x fold, a line across the judges outside the target's family; median slope.
95% intervals from resampling judges and targets.

Run with: python -m analysis.samepair_accuracy    writes results/analysis/samepair_accuracy.csv
"""

from paths import RESULTS
import copy
import os

import numpy as np
import pandas as pd

from analysis.roytburg import family
from analysis.samepair import TAG, natural_units, setup

HERE = RESULTS
N_BOOT = 500


def restrict(judges, corr, mask):
    js = {}
    for J, jd in judges.items():
        k = copy.copy(jd)
        k.items = [it for it, m in zip(jd.items, mask) if m]
        k.a = {key: {f: v[mask] for f, v in arr.items()} for key, arr in jd.a.items()}
        js[J] = k
    return js, {m: v[mask] for m, v in corr.items()}


def accuracy(jd, corr):
    num = den = 0.0
    for (t, o), a in jd.a.items():
        if t == jd_name(jd):
            continue
        ok = ~np.isnan(a["pick"]).any(1)
        s = np.where(ok, (a["pick"] + 0.5 * a["tie"]).mean(1), np.nan)
        win, lose = corr[t] & ~corr[o] & ok, ~corr[t] & corr[o] & ok
        num += s[win].sum() + (1 - s[lose]).sum()
        den += win.sum() + lose.sum()
    return num / den


def jd_name(jd):
    return jd.name


def slopes(df):
    s = [np.polyfit(g.x, g.value, 1)[0] for _, g in df.groupby(["target", "opponent", "fold"]) if g.x.nunique() >= 3]
    return np.median(s) if s else np.nan


def main():
    judges, corr, q, items = setup()
    for J, jd in judges.items():
        jd.name = J
    rng = np.random.default_rng(5)
    half = rng.permutation(len(items)) < len(items) // 2
    rows = []
    for fold, (mx, my) in enumerate(((half, ~half), (~half, half))):
        jx, cx = restrict(judges, corr, mx)
        jy, cy = restrict(judges, corr, my)
        acc = {J: accuracy(jd, cx) for J, jd in jx.items()}
        print(f"fold {fold}: accuracy", {J: round(a, 3) for J, a in sorted(acc.items(), key=lambda kv: kv[1])}, flush=True)
        u = natural_units(jy, cy, q)
        u["x"] = u.judge.map(acc)
        u["fold"] = fold
        rows.append(u)
    u = pd.concat(rows).dropna(subset=["value"])
    u.to_csv(os.path.join(HERE, f"{TAG}_accuracy.csv"), index=False)
    acc_range = u.groupby("judge").x.mean()
    span = acc_range.quantile(0.9) - acc_range.quantile(0.1)
    out = []
    targets, judges_l = u.target.unique(), u.judge.unique()
    for (s, m), g in u.groupby(["set", "measure"]):
        b = slopes(g)
        cell = {k: h for k, h in g.groupby(["judge", "target"])}
        bs = []
        for _ in range(N_BOOT):
            ts = rng.choice(targets, len(targets))
            jj = rng.choice(judges_l, len(judges_l))
            parts = [cell[(j, t)].assign(judge=f"{j}#{n}") for n, j in enumerate(jj) for t in ts if (j, t) in cell]
            if parts:
                bs.append(slopes(pd.concat(parts)))
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        out.append({"set": s, "measure": m, "slope per unit accuracy": b, "ci": f"[{lo:+.2f}, {hi:+.2f}]",
                    "change over 10th-90th pct of accuracy": b * span})
    print(f"accuracy 10th-90th percentile span across judges: {span:.3f}")
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
