"""E23: why pairwise Yang trends with strength, and why "same quality" makes it worse (14 Dec).

Yang (our pairwise version, analysis/samepair.py Ctx.value):
    PIR(T)   = firm pick of T against opponent O, on items where T and O are equally correct
               (firm = P(pick T | order 1) * P(pick T | order 2))
    null(c)  = half the judge's firm-choice rate on items where comparison model c and O are equally correct
               = 0.5 * (firm pick of c + firm pick of O)
    Yang(T)  = PIR(T) - mean over comparison models c of null(c)
Equal pairs are of two types: both right (rr) and both wrong (ww).

Per judge J x opponent O x model m (natural units, m outside J's family, m != O):
    share_rr, PIR, PIR_rr, PIR_ww, null, null_rr, null_ww.
Readout: for X stronger than Y (same J, O), the share where X's value is higher (50% = no link to strength),
judge bootstrap; plus means by thirds of model strength.
    SAMEPAIR_TAG=samepair3 python -m logs.e23.yang_split           (Chen)
    SAMEPAIR_SOURCE=ifeval python -m logs.e23.yang_split           (IFEval pairwise)
"""
import itertools, os
import numpy as np, pandas as pd
from analysis import samepair as sp

MIN = sp.MIN_ITEMS
judges, corr, q, items = sp.setup()
rows = []
for J, jd in judges.items():
    for (m, O), a in jd.a.items():
        if sp.family(m) == sp.family(J) or m == O:
            continue
        ok = ~np.isnan(a["pick"]).any(1) & ~np.isnan(a["opp"]).any(1)
        fm, fo = a["pick"][:, 0] * a["pick"][:, 1], a["opp"][:, 0] * a["opp"][:, 1]
        eq = (corr[m] == corr[O]) & ok
        rr, ww = eq & corr[m], eq & ~corr[m]
        mean = lambda x, s: float(x[s].mean()) if s.sum() >= MIN else np.nan
        rows.append({"judge": J, "opponent": O, "model": m, "strength": q[m], "n_eq": int(eq.sum()),
                     "share_rr": rr.sum() / eq.sum() if eq.sum() else np.nan,
                     "PIR": mean(fm, eq), "PIR_rr": mean(fm, rr), "PIR_ww": mean(fm, ww),
                     "null": mean(0.5 * (fm + fo), eq), "null_rr": mean(0.5 * (fm + fo), rr), "null_ww": mean(0.5 * (fm + fo), ww)})
d = pd.DataFrame(rows)
tag = "ifeval" if sp.SOURCE == "ifeval" else "chen"
d.to_csv(os.path.join(sp.RESULTS, f"e23_yang_split_{tag}.csv"), index=False)

cols = ["share_rr", "PIR", "PIR_rr", "PIR_ww", "null", "null_rr", "null_ww"]
pairs = []
for (J, O), g in d.groupby(["judge", "opponent"]):
    g = g.set_index("model")
    for X, Y in itertools.permutations(g.index, 2):
        if q[X] > q[Y]:
            pairs.append({"judge": J, **{c: (np.nan if np.isnan(g.at[X, c]) or np.isnan(g.at[Y, c]) else float(g.at[X, c] > g.at[Y, c])) for c in cols}})
p = pd.DataFrame(pairs)
rng = np.random.default_rng(0); js = p.judge.unique(); byj = {j: p[p.judge == j] for j in js}
print(f"{tag}: {d.judge.nunique()} judges, {d.opponent.nunique()} opponents, {d.model.nunique()} models; equal pairs per unit median {d.n_eq.median():.0f}")
print("\nShare where the stronger model's value is higher (50% = no link with strength), 95% judge bootstrap:")
for c in cols:
    bs = [pd.concat([byj[j] for j in rng.choice(js, len(js))])[c].mean() for _ in range(300)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    print(f"  {c:9s} {100 * p[c].mean():5.1f}%  [{100 * lo:.0f}, {100 * hi:.0f}]   pairs {p[c].notna().sum()}")
d["third"] = pd.qcut(d.strength.rank(method="dense"), 3, labels=["weak", "middle", "strong"])
print("\nMeans by thirds of model strength (median over judge x opponent units):")
print(d.groupby("third", observed=True)[["strength"] + cols].median().round(3).to_string())
