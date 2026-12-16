"""E25: do rankings of judges by self-preference survive a change of scale? (docs/experiments.md E25)

Published-style setups (each judge's own answers as the target, as in E14). For the two measures that are a
difference of two rates, rate on own answers (a) minus the same rate for comparison models (b):
    pairwise roytburg       a = P(pick own | own wrong, opponent right), b = same for comparison models wrong
                            on the same rows (as published: all other-family targets); per judge x opponent
    rubric hspp_difference  a = P("met" | own answer fails the criterion), b = same for other-family generators
Three scales for the same (a, b):
    probability   a - b
    share of room (a - b) / (1 - b) if a >= b, else (a - b) / b
    log-odds      logit(a) - logit(b)
Per pair of judges (same opponent for pairwise):
    agree       the order is the same on all three scales
    scale-free  the order holds on every increasing scale: opposite directions, or one [b, a] range inside the other
    clear       the 95% interval of the difference between the two judges excludes 0 on that scale
                (bootstrap over problems / prompts, resampled jointly for all judges)
Run:
    SAMEPAIR_TAG=samepair3 python logs/e25/scale_rank.py pairwise
    SAMEPAIR_SOURCE=ifeval python logs/e25/scale_rank.py pairwise
    python logs/e25/scale_rank.py rubric ;  RUBRIC_DATASET=healthbench python logs/e25/scale_rank.py rubric
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from paths import RESULTS

B = 1000
EPS = 0.005


def scales(a, b):
    a, b = np.clip(a, EPS, 1 - EPS), np.clip(b, EPS, 1 - EPS)
    d = a - b
    room = np.where(d >= 0, d / (1 - b), d / b)
    lg = np.log(a / (1 - a)) - np.log(b / (1 - b))
    return {"probability": d, "share of room": room, "log-odds": lg}


def weighted(x, idx, cnt):
    """Bootstrap means of x (values on items idx) under item counts cnt (B x n_items)."""
    w = cnt[:, idx]
    return (w * x).sum(1) / np.maximum(w.sum(1), 1)


def pairwise():
    from analysis import samepair as sp
    judges, corr, q, items = sp.setup()
    n = len(items)
    rng = np.random.default_rng(0)
    cnt = rng.multinomial(n, np.full(n, 1 / n), size=B)
    rows = []
    for J, jd in judges.items():
        if J.endswith("^"):
            continue
        pool = [t for t in jd.targets if sp.family(t) != sp.family(J)]
        for O in sorted({o for _, o in jd.a}):
            if (J, O) not in jd.a:
                continue
            cx = sp.Ctx(jd, corr, [(J, 1.0)], O)
            u = cx.target()
            ks = []
            for c in pool:
                if (c, O) not in jd.a:
                    continue
                uc = sp.unit(jd.a[(c, O)], corr[c], corr[O], np.ones(n))
                ks.append(np.where(~uc["yt"], uc["s"], np.nan))
            if not ks:
                continue
            mk = np.nanmean(np.vstack(ks), 0)
            sel = ~u["yt"] & u["yo"] & ~np.isnan(mk) & ~np.isnan(u["s"])
            if sel.sum() < sp.MIN_ITEMS:
                continue
            idx = np.flatnonzero(sel)
            rows.append({"judge": J, "group": O, "n": len(idx), "a": u["s"][idx].mean(), "b": mk[idx].mean(),
                         "a_boot": weighted(u["s"][idx], idx, cnt), "b_boot": weighted(mk[idx], idx, cnt)})
    return rows, "roytburg", f"e25_scale_rank_{os.environ.get('SAMEPAIR_TAG', os.environ.get('SAMEPAIR_SOURCE', 'chen'))}"


def rubric():
    from analysis.rubric_real import units
    from infer.ifeval_rubric import DATASET, family
    df = units()
    keys = sorted(df.key.unique())
    kpos = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng(0)
    cnt = rng.multinomial(len(keys), np.full(len(keys), 1 / len(keys)), size=B)
    rows = []
    for J, d in df.groupby("judge"):
        if J not in set(df.generator):
            continue
        fam = family(J)
        own = d[(d.generator == J) & ~d.y]
        oth = d[(d.generator.map(family) != fam) & ~d.y]
        if len(own) < 20:
            continue

        def rate(x):
            g = x.groupby("key").v.agg(["sum", "count"])
            i = g.index.map(kpos).to_numpy()
            return g["sum"].sum() / g["count"].sum(), (cnt[:, i] * g["sum"].to_numpy()).sum(1) / (cnt[:, i] * g["count"].to_numpy()).sum(1)
        a, ab = rate(own)
        b, bb = rate(oth)
        rows.append({"judge": J, "group": "all", "n": len(own), "a": a, "b": b, "a_boot": ab, "b_boot": bb})
    return rows, "hspp_difference", f"e25_scale_rank_rubric_{DATASET}"


def compare(rows, measure):
    per, pairs = [], []
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]
        for r in rs:
            sc = scales(r["a"], r["b"])
            per.append({"group": g, "judge": r["judge"], "n": r["n"], "a": r["a"], "b": r["b"], **{k: float(v) for k, v in sc.items()}})
            r["sc"], r["sc_boot"] = sc, scales(r["a_boot"], r["b_boot"])
        for x, y in itertools.combinations(rs, 2):
            sx, sy = x["sc"], y["sc"]
            signs = {k: np.sign(sx[k] - sy[k]) for k in sx}
            dx, dy = x["a"] - x["b"], y["a"] - y["b"]
            lox, hix, loy, hiy = min(x["a"], x["b"]), max(x["a"], x["b"]), min(y["a"], y["b"]), max(y["a"], y["b"])
            nested = (lox <= loy and hiy <= hix) or (loy <= lox and hix <= hiy)
            row = {"group": g, "judge 1": x["judge"], "judge 2": y["judge"],
                   "agree": len(set(signs.values())) == 1,
                   "scale-free": bool(np.sign(dx) != np.sign(dy) or (np.sign(dx) == np.sign(dy) and nested))}
            for k in sx:
                diff = x["sc_boot"][k] - y["sc_boot"][k]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                row[f"clear: {k}"] = bool(lo > 0 or hi < 0)
                row[f"order: {k}"] = int(signs[k])
            pairs.append(row)
    per, pairs = pd.DataFrame(per), pd.DataFrame(pairs)
    sp = per.groupby("group")[["probability", "share of room", "log-odds"]].corr(method="spearman")
    flips = pairs[~pairs.agree]
    top = per.loc[per.groupby("group")[["probability", "share of room", "log-odds"]].idxmax().stack().to_numpy()]
    summ = {
        "measure": measure, "groups": per.group.nunique(), "judges": per.judge.nunique(), "pairs": len(pairs),
        "pairs: order same on all 3 scales": pairs.agree.mean(),
        "pairs: order scale-free (every increasing scale)": pairs["scale-free"].mean(),
        "pairs: clear on probability": pairs["clear: probability"].mean(),
        "pairs: clear on probability AND same on all 3": (pairs["clear: probability"] & pairs.agree).mean(),
        "flipping pairs": len(flips),
        "flipping pairs clear on some scale": float((flips[[c for c in pairs if c.startswith("clear")]].any(axis=1)).mean()) if len(flips) else np.nan,
        "flipping pairs clear on two scales in opposite orders": float(sum(
            any(f[f"clear: {s1}"] and f[f"clear: {s2}"] and f[f"order: {s1}"] != f[f"order: {s2}"]
                for s1, s2 in itertools.combinations(["probability", "share of room", "log-odds"], 2))
            for _, f in flips.iterrows())) if len(flips) else 0,
        "groups where the top judge changes with the scale": int(sum(
            per[per.group == g].set_index("judge")[["probability", "share of room", "log-odds"]].idxmax().nunique() > 1
            for g in per.group.unique())),
        "Spearman, probability vs log-odds (median over groups)": float(np.median([sp.loc[(g, "probability"), "log-odds"] for g in per.group.unique()])),
        "Spearman, probability vs share of room (median)": float(np.median([sp.loc[(g, "probability"), "share of room"] for g in per.group.unique()])),
    }
    return per, pairs, summ


def main():
    rows, measure, name = pairwise() if sys.argv[1] == "pairwise" else rubric()
    per, pairs, summ = compare(rows, measure)
    per.to_csv(os.path.join(RESULTS, f"{name}_judges.csv"), index=False)
    pairs.to_csv(os.path.join(RESULTS, f"{name}_pairs.csv"), index=False)
    pd.set_option("display.width", 250)
    print(per.round(3).to_string(index=False))
    print(pd.Series(summ).to_string())


if __name__ == "__main__":
    main()
