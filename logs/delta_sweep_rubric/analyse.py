"""Apply logs/delta_sweep_rubric/RULE.md to the rubric sweep outputs."""
import os
import numpy as np
import pandas as pd
D = ["0.02", "0.03", "0.04", "0.05", "0.06", "0.08", "0.1", "0.12", "0.15"]
M = ["hspp_difference", "hspp_ratio", "hspp_ratio_instance", "roytburg", "equal_opportunity", "yang_answer"]
SHORT = dict(zip(M, ["HSPPd", "ratio", "inst", "royt", "equal_opportunity", "yang"]))
def path(ds, d, h):
    base = "results/analysis/rubric_mixture_results" + ("" if ds == "ifeval" else "_healthbench") + ("_clean" if ds == "ifeval" else "")
    return base + ("" if d == "0.04" else f"_delta{d}") + ("" if h == "full" else f"_half{h}") + ".csv"
def shares(r, s):
    w = r[(r.set == s) & r.measure.isin(M)].pivot_table(index=["judge", "X", "Y", "measure"], columns="pi", values="value").dropna(subset=[0.0, 1.0]).reset_index()
    w["up"] = w[1.0] > w[0.0]
    out = {}
    rng = np.random.default_rng(0)
    for m, g in w.groupby("measure"):
        by = [h.up.to_numpy() for _, h in g.groupby("judge")]
        bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(300)]
        out[m] = (g.up.mean(), *np.percentile(bs, [2.5, 97.5]), len(g))
    return out
res = {}
for ds, sets in (("ifeval", ["both", "same quality"]), ("healthbench", ["same quality"])):
    for h in ("0", "1", "full"):
        for d in D:
            p = path(ds, d, h)
            if not os.path.exists(p): continue
            r = pd.read_csv(p)
            for s in sets: res[(ds, s, h, d)] = shares(r, s)
pick = {}
for ds, s in (("ifeval", "both"), ("ifeval", "same quality"), ("healthbench", "same quality")):
    print(f"\n#### {ds} / {s}")
    for h in ("0", "1", "full"):
        print(f"-- half {h}")
        best = None
        for d in D:
            x = res.get((ds, s, h, d))
            if not x: print(f"d={d:5s} (none)"); continue
            n = min(x[m][3] if m in x else 0 for m in M)
            dev = np.mean([abs(x[m][0] - .5) for m in M if m in x])
            print(f"d={d:5s} " + "  ".join(f"{SHORT[m]} {x[m][0]:.2f}" if m in x else f"{SHORT[m]}  -- " for m in M) + f" | dev {dev:.3f} minN {n}")
            if h == "0" and n >= 60 and (best is None or dev < best[1] - 0.01): best = (d, dev)
        if h == "0": pick[(ds, s)] = best and best[0]; print("RULE PICK:", pick[(ds, s)])
    d = pick[(ds, s)]
    if d and (ds, s, "1", d) in res:
        x = res[(ds, s, "1", d)]
        print(f"HALF 1 at {d}: " + "  ".join(f"{SHORT[m]} {v:.2f} [{a:.2f},{b:.2f}] n{n}" for m, (v, a, b, n) in x.items()))
