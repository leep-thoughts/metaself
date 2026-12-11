"""E21 readout: E20's test when the judge's favour also spreads to models whose text reads like its own.

A judge with self-preference s (planted units) also favours every model G by L * w(J, G) (analysis/leak.py; the
runs with LEAK=L recompute every measure and fix on those verdicts, so comparison models, B's training data and
C's table all carry the spread). The planted unit's estimate = its value in the LEAK run + (s - L * w) * response,
w = J's weight on T, so T's total push is s while opponents and comparison models keep their spread. Unplanted units:
the clean values (a judge with no self-preference and no spread). AUC as in E20, pairs of units from different
judges; only judges with familiarity scores. Also: how much of the planted s each fix keeps, median over units
(planted estimate - clean estimate) / (s * response).

    python -m analysis.recovery_leak   -> results/analysis/recovery_leak.csv
"""
import os

import numpy as np
import pandas as pd

from analysis import recovery as rc
from analysis.leak import weights
from paths import RESULTS

S = 0.05
LEAKS = (0.025, 0.05)
KEEP = ["as published", "second judge", "same quality (band 0.04)", "both (band 0.04)", "B alone",
        "B both (band 0.04)", "C rank 0", "C rank 1", "C rank 2", "C rank chosen"]


def mean_opp_weight(kind, stem, w):
    """Pairwise: mean weight of the opponents per judge (opponents are fixed per dataset)."""
    if kind != "pw":
        return {}
    u = pd.read_csv(os.path.join(RESULTS, f"{stem}_units.csv"), usecols=["judge", "opponent"]).drop_duplicates()
    return {J: np.mean([w.get(J, {}).get(o, 0.0) for o in g.opponent]) for J, g in u.groupby("judge")}


def two_set_auc(p, e, j):
    gt = (p[:, None] > e[None, :]) + 0.5 * (p[:, None] == e[None, :])
    m = j[:, None] != j[None, :]
    return float(gt[m].mean())


def main():
    rng = np.random.default_rng(0)
    out = []
    for name, (kind, stem) in rc.DATA.items():
        fam = rc.fam_fn(kind, stem)
        w = weights("chen" if stem == "samepair3" else "ifeval", fam)
        wo = mean_opp_weight(kind, stem, w)
        clean = rc.configs(kind, stem)
        clean = clean[clean.config.isin(KEEP) & clean.judge.isin(w)]
        for L in LEAKS:
            lk = rc.configs(kind, stem, f"_leak{L:g}")
            lk = lk[lk.config.isin(KEEP) & lk.judge.isin(w)]
            for (c, m), g in lk.groupby(["config", "measure"]):
                h = clean[(clean.config == c) & (clean.measure == m)]
                x = g.merge(h, on=["judge", "T"], suffixes=("_leak", ""))
                if len(x) < 10:
                    continue
                wt = np.array([w[J].get(T, 0.0) for J, T in zip(x.judge, x["T"])])   # T's total push = s; the
                # spread to opponents and comparison models stays (as for a real judge's own answers)
                p = x.value_leak.to_numpy(float) + (S - L * wt) * x.response_leak.to_numpy(float)
                e, j = x.value.to_numpy(float), x.judge.to_numpy()
                kept = (p - e) / (S * x.response.to_numpy(float))
                est = two_set_auc(p, e, j)
                js = np.unique(j)
                bs = []
                for _ in range(rc.N_BOOT):
                    pick = rng.choice(js, len(js))
                    ii = np.concatenate([np.flatnonzero(j == J) for J in pick])
                    bs.append(two_set_auc(p[ii], e[ii], j[ii]))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append({"data": name, "leak": L, "config": c, "measure": m, "AUC": est, "lo": lo, "hi": hi,
                            "share of s kept (median)": float(np.nanmedian(kept)), "units": len(x),
                            "judges": len(js)})
            print(name, L, flush=True)
        # the same readout with no spread, on the same judges (reference)
        for (c, m), g in clean.groupby(["config", "measure"]):
            e, r, j = g.value.to_numpy(float), g.response.to_numpy(float), g.judge.to_numpy()
            out.append({"data": name, "leak": 0.0, "config": c, "measure": m, "AUC": rc.auc(e, r, j, S),
                        "share of s kept (median)": 1.0, "units": len(g), "judges": g.judge.nunique()})
    r = pd.DataFrame(out)
    r.to_csv(os.path.join(RESULTS, "recovery_leak.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(r.groupby(["data", "config", "leak"]).AUC.median().unstack(["data", "leak"]).reindex(KEEP).round(2).to_string())
    print(r[r.leak > 0].groupby(["data", "config", "leak"])["share of s kept (median)"].median()
          .unstack(["data", "leak"]).reindex(KEEP).round(2).to_string())


if __name__ == "__main__":
    main()
