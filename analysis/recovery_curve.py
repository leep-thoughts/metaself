"""E22: E20's AUC over the whole range of added self-preference, from none to "always favours the target".

Estimate of a planted unit = its value (nothing added) + s * response measured at size s (uniform form; runs of
logs/e22/task.sh, so exact for every measure). Sizes 0.02 and 0.05 use the response at 0.1, as in E20.
Pairs of units from different judges; judge bootstrap.

    python -m analysis.recovery_curve   -> results/analysis/recovery_curve.csv, printed table
"""
import os

import numpy as np
import pandas as pd

from analysis import recovery as rc
from paths import RESULTS

SIZES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
KEEP = ["as published", "second judge", "same quality (band 0.04)", "both (band 0.04)", "B alone",
        "B both (band 0.04)", "C rank 0", "C rank 1", "C rank 2", "C rank chosen"]


def main():
    rng = np.random.default_rng(0)
    out = []
    for name, (kind, stem) in rc.DATA.items():
        base = rc.configs(kind, stem)
        base = base[base.config.isin(KEEP)]
        for s in SIZES:
            if s <= 0.1:
                d = base
            else:
                try:
                    r = rc.configs(kind, stem, detect=f"_detect-uniform{s:g}")
                except FileNotFoundError as e:
                    print("missing", s, e)
                    continue
                r = r[r.config.isin(KEEP)][["config", "measure", "judge", "T", "response"]]
                d = base.drop(columns="response").merge(r, on=["config", "measure", "judge", "T"])
            for (c, m), g in d.groupby(["config", "measure"]):
                est, lo, hi = rc.boot_auc(g, s, rng)
                out.append({"data": name, "config": c, "measure": m, "size": s, "AUC": est, "lo": lo, "hi": hi,
                            "units": len(g)})
            print(name, s, flush=True)
    r = pd.DataFrame(out)
    r.to_csv(os.path.join(RESULTS, "recovery_curve.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(r.groupby(["data", "config", "size"]).AUC.median().unstack("size").round(2).to_string())


if __name__ == "__main__":
    main()
