"""E20: C refitted on random subsets of the models (the table a different study would have).

For each of N_SUB subsets: drop a random 25% of the models (columns; judges stay as rows), refit C exactly as
analysis/table_fill.py does (held-out residual per cell), and keep the residuals. analysis/recovery.py reads them:
the same random table for every judge (one study), and an independent table per unit (different studies).

    python -m analysis.c_subsets rubric|pairwise   (pairwise: SAMEPAIR_TAG=samepair3 or SAMEPAIR_SOURCE=ifeval)
    -> results/analysis/c_subsets_<name>.csv
"""
import os
import sys

import numpy as np
import pandas as pd

from analysis import table_fill as tf
from paths import RESULTS

N_SUB = 20
DROP = 0.25
KEEP_MEASURES = {"equal_opportunity", "hspp", "roytburg", "yang", "hspp_difference", "hspp_ratio",
                 "yang_answer", "yang_criterion"}


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "rubric"
    t, q, family, name = tf.rubric_table() if kind == "rubric" else tf.pairwise_table()
    t = t[t.measure.isin(KEEP_MEASURES)]
    models = sorted(t.model.unique())
    rng = np.random.default_rng(0)
    out = []
    for k in range(N_SUB):
        drop = set(rng.choice(models, int(round(DROP * len(models))), replace=False))
        res = tf.fill(t[~t.model.isin(drop)], family)
        out.append(res.assign(subset=k, dropped=",".join(sorted(drop))))
        print(f"subset {k} done (dropped {sorted(drop)})", flush=True)
    pd.concat(out).to_csv(os.path.join(RESULTS, f"c_subsets_{name}.csv"), index=False)


if __name__ == "__main__":
    main()
