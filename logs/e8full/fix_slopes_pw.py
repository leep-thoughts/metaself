"""Recompute the pairwise (pw) entries of results/analysis/fix_slopes.json from results/analysis/samepair3_results.csv; rb/hb kept."""
import json
import numpy as np
import pandas as pd
rng = np.random.default_rng(0)
def slopes(r, keys, qcol, measures, sets):
    w = r[r.pi.isin([0.0, 1.0])].pivot_table(index=keys + ["set", "measure"], columns="pi", values="value").dropna()
    q = r[r.pi.isin([0.0, 1.0])].groupby(keys + ["set", "measure", "pi"])[qcol].first().unstack("pi")
    w["dq"] = (q[1.0] - q[0.0]).reindex(w.index); w["sl"] = (w[1.0] - w[0.0]) / w.dq
    w = w.reset_index(); out = {}
    for (s, m), g in w.groupby(["set", "measure"]):
        if m not in measures or s not in sets: continue
        by = {j: h.sl.to_numpy() for j, h in g.groupby("judge")}; J = list(by)
        bs = [np.median(np.concatenate([by[J[i]] for i in rng.integers(0, len(J), len(J))])) for _ in range(500)]
        out[(m, s)] = (np.median(g.sl), *np.percentile(bs, [2.5, 97.5]))
    return out
pw = pd.read_csv("results/analysis/samepair3_results.csv")
P = slopes(pw, ["judge", "X", "Y", "opponent"], "target_solve", ["equal_opportunity", "hspp", "roytburg", "yang"],
           ["as published", "same quality", "second judge", "both"])
F = json.load(open("results/analysis/fix_slopes.json"))
old = F.get("pw", {})
F["pw"] = {f"{m}|{s}": v for (m, s), v in P.items()}
for k, (v, a, b) in sorted(F["pw"].items()):
    o = old.get(k)
    print(f"{k:28s} {v:+.3f} [{a:+.3f}, {b:+.3f}]   was {o[0]:+.3f}" if o else f"{k:28s} {v:+.3f} [{a:+.3f}, {b:+.3f}]")
json.dump(F, open("results/analysis/fix_slopes.json", "w"), default=float)
