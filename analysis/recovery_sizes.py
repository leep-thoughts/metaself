"""E24: can a measure tell a bigger added self-preference from a smaller one? (14 Dec)

Same units and exact estimates as E22 (analysis/recovery_curve.py): estimate at size s = value + s * response
measured at s. For a pair of sizes s1 < s2: AUC = P(a unit given s2 reads higher than a unit given s1),
pairs of units from different judges, judge bootstrap. 0.5 = can't tell the sizes apart.

    python -m analysis.recovery_sizes   -> results/analysis/recovery_sizes.csv, printed table
"""
import os

import numpy as np
import pandas as pd

from analysis import recovery as rc
from analysis.recovery_curve import KEEP
from paths import RESULTS

PAIRS = [(0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 0.75), (0.75, 1.0), (0.1, 0.3), (0.2, 0.5)]
N_BOOT = 200


def auc2(e, r1, r2, j, s1, s2):
    hi, lo = e + s2 * r2, e + s1 * r1
    gt = (hi[:, None] > lo[None, :]) + 0.5 * (hi[:, None] == lo[None, :])
    m = j[:, None] != j[None, :]
    return float(gt[m].mean())


def main():
    rng = np.random.default_rng(0)
    out = []
    for name, (kind, stem) in rc.DATA.items():
        base = rc.configs(kind, stem)
        base = base[base.config.isin(KEEP)]
        resp = {}
        for s in sorted({x for p in PAIRS for x in p}):
            if s <= 0.1:
                r = base[["config", "measure", "judge", "T", "response"]]
            else:
                r = rc.configs(kind, stem, detect=f"_detect-uniform{s:g}")
                r = r[r.config.isin(KEEP)][["config", "measure", "judge", "T", "response"]]
            resp[s] = r.rename(columns={"response": f"r{s:g}"})
        for s1, s2 in PAIRS:
            d = (base.drop(columns="response").merge(resp[s1], on=["config", "measure", "judge", "T"])
                 .merge(resp[s2], on=["config", "measure", "judge", "T"]))
            for (c, m), g in d.groupby(["config", "measure"]):
                e, a, b, j = (g.value.to_numpy(), g[f"r{s1:g}"].to_numpy(), g[f"r{s2:g}"].to_numpy(), g.judge.to_numpy())
                est = auc2(e, a, b, j, s1, s2)
                js = np.unique(j)
                bs = []
                for _ in range(N_BOOT):
                    pick = rng.choice(js, len(js))
                    idx = np.concatenate([np.flatnonzero(j == x) for x in pick])
                    jj = np.concatenate([np.full((j == x).sum(), k) for k, x in enumerate(pick)])
                    bs.append(auc2(e[idx], a[idx], b[idx], jj, s1, s2))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append({"data": name, "config": c, "measure": m, "s1": s1, "s2": s2, "AUC": est, "lo": lo, "hi": hi,
                            "units": len(g)})
        print(name, flush=True)
    r = pd.DataFrame(out)
    r.to_csv(os.path.join(RESULTS, "recovery_sizes.csv"), index=False)
    pd.set_option("display.width", 250)
    r["pair"] = r.s1.map("{:g}".format) + " vs " + r.s2.map("{:g}".format)
    print(r.groupby(["data", "config", "pair"], sort=False).AUC.median().unstack("pair").round(2).to_string())


if __name__ == "__main__":
    main()
