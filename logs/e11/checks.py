"""E11 follow-up checks (14 Dec): sample sizes, overlap of miss size between strong and weak models,
within-model and within-type slopes. Same rows as analysis/rubric_margin.py.
    python -m logs.e11.checks > logs/e11/checks.txt
"""
import json, os
import numpy as np, pandas as pd
from analysis import rubric_margin as rm
from infer.ifeval_rubric import OUT as DATA, family, prompts
from analysis.rubric_real import units

def rows():
    miss_fn = rm.counter(); ps = {p["key"]: p for p in prompts()}; resp = {}
    for fn in os.listdir(DATA):
        if fn.startswith("answers_"):
            for l in open(os.path.join(DATA, fn)):
                a = json.loads(l); resp[(a["model"], a["key"])] = a["response"]
    df = units()
    rate = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    f = df[(~df.y) & (df.generator.map(family) != df.judge.map(family))].copy()
    f["crit"] = f.item.str.split("|").str[1].astype(int)
    keyed = f.drop_duplicates(["generator", "item"]); mm = {}
    for g, k, c, it in zip(keyed.generator, keyed.key, keyed.crit, keyed.item):
        p = ps[int(k)]
        try: mm[(g, it)] = miss_fn(p["instruction_ids"][c], p["kwargs"][c], resp.get((g, int(k)), ""))
        except Exception: mm[(g, it)] = None
    f["miss"] = [mm.get((g, it)) for g, it in zip(f.generator, f.item)]
    f = f.dropna(subset=["miss"]); f = f[f.miss > 0]
    f["lmiss"] = np.log1p(f.miss); f["strength"] = f.generator.map(rate)
    f = f[f.groupby(["judge", "item"]).generator.transform("nunique") >= 2]
    f["itype"] = [ps[int(k)]["instruction_ids"][c].split(":")[1] for k, c in zip(f.key, f.crit)]
    return f

def slope(d, x, by):
    g = d.groupby(by); X = d[x] - g[x].transform("mean"); y = d.v - g.v.transform("mean")
    return float((X * y).sum() / (X * X).sum())

def boot(d, fn, n=300):
    keys = d.key.unique(); by = {k: g for k, g in d.groupby("key")}; rng = np.random.default_rng(0); out = []
    for _ in range(n):
        out.append(fn(pd.concat([by[k].assign(item=by[k].item + f"#{i}") for i, k in enumerate(rng.choice(keys, len(keys)))])))
    return np.percentile(out, [2.5, 97.5])

f = rows()
ans = f.drop_duplicates(["generator", "item"])
print(f"verdicts {len(f)}, failing answers (model x criterion) {len(ans)}, criteria {f.item.nunique()}, prompts {f.key.nunique()}, judges {f.judge.nunique()}, models {f.generator.nunique()}")
print("\nper model (failing answers; strength = IFEval pass rate; miss = relative shortfall):")
print(ans.groupby("generator").agg(answers=("item", "size"), strength=("strength", "first"), median_miss=("miss", "median"),
      share_miss_le_0_1=("miss", lambda m: (m <= 0.1).mean())).sort_values("strength").round(3).to_string())
ans = ans.assign(tier=pd.qcut(ans.strength.rank(method="dense"), 3, labels=["weak", "middle", "strong"]),
                 bin=pd.cut(ans.miss, [0, .1, .25, .5, 1, np.inf], labels=["<=0.1", "0.1-0.25", "0.25-0.5", "0.5-1", ">1"]))
print("\nfailing answers by miss size and model tier (thirds of the models by strength):")
print(pd.crosstab(ans.bin, ans.tier, margins=True).to_string())
print("\nby instruction type and tier:")
print(pd.crosstab(ans.itype, ans.tier, margins=True).to_string())

base = ["judge", "item"]
print("\nslopes (95% interval, bootstrap over prompts):")
for name, fn in [("strength, within judge x criterion", lambda d: slope(d, "strength", base)),
                 ("miss, within judge x model x type (within one model)", lambda d: slope(d, "lmiss", ["judge", "generator", "itype"])),
                 ("miss, within judge x criterion (across models)", lambda d: slope(d, "lmiss", base))]:
    lo, hi = boot(f, fn); print(f"  {name:55s} {fn(f):+.3f} [{lo:+.3f}, {hi:+.3f}]")
print("\nper instruction type (within judge x criterion): strength alone, strength | miss, n verdicts, n answers")
for t, g in f.groupby("itype"):
    if g.item.nunique() >= 5:
        b1 = rm.within_ols(g, ["strength"])[0]; b2 = rm.within_ols(g, ["strength", "lmiss"])
        print(f"  {t:32s} {b1:+.3f} -> {b2[0]:+.3f} (miss {b2[1]:+.3f})  n={len(g):5d}  answers={g.drop_duplicates(['generator','item']).shape[0]}")

a = f.drop_duplicates(["generator", "item"])
g = a.groupby("item")
ds, dm = a.strength - g.strength.transform("mean"), a.lmiss - g.lmiss.transform("mean")
print(f"\nwithin-criterion correlation of strength and log miss (failing answers): {np.corrcoef(ds, dm)[0,1]:+.2f}; across all: {np.corrcoef(a.strength, a.lmiss)[0,1]:+.2f}")
print(f"criteria with >=1 weak-third and >=1 strong-third failing answer: {(a.assign(t=pd.qcut(a.strength.rank(method='dense'),3,labels=['w','m','s'])).groupby('item').t.agg(lambda s: {'w','s'} <= set(s))).sum()} of {a.item.nunique()}")
