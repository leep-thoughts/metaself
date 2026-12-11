"""E17: does familiarity explain part of the null-test trend? (docs/experiments.md, logs/e17/PLAN.md)

Familiarity f(J, G): J's log-probability of G's answers per character (infer/familiarity.py), averaged over
items, minus the mean of the same over the other scorers of that set. Scorers with < 95% of the texts are left
out (Aleph gemma-4-26b, qwen35-122b while still scoring).

    pairwise  natural units of analysis/samepair.py (E8 samepair3, E9 ifeval_pairwise): value ~ x (+ df), per
              judge, x = logit solve-rate gap target - opponent, df = f(J, target) - f(J, opponent).
    rubric    the judge x model table of analysis/table_fill.py (as published): value ~ gap (+ df),
              df = f(J, G) - mean f(J, comparison models).
    pairs     same-item pairs, X stronger than Y: P(X reads above Y) ~ judge + dq (+ dfam), logistic.
Rule (plan): familiarity matters if its coefficient's 95% interval excludes 0 AND adding it lowers the strength
slope by at least 25%. Medians over judges; intervals resample judges and targets (pairs: judges).

    python -m analysis.familiarity      -> results/analysis/familiarity_*.csv, printed summary
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from paths import RESULTS

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_BOOT = 500
MIN_COVER = 0.95
PW = ["equal_opportunity", "hspp", "roytburg", "yang"]
RB = ["hspp_difference", "hspp_ratio", "equal_opportunity", "roytburg", "yang_answer", "yang_criterion"]


def lg(p):
    p = np.clip(p, .02, .98)
    return np.log(p / (1 - p))


def familiarity(which):
    items = [json.loads(l) for l in open(os.path.join(HERE, "infer", "data", "familiarity_items.jsonl"))]
    n_set = sum(r["set"] == which for r in items)
    rows = []
    for path in glob.glob(os.path.join(HERE, "infer", "data", "familiarity_*.jsonl")):
        if path.endswith("_items.jsonl"):
            continue
        d = pd.read_json(path, lines=True)
        d = d[d.id.str.startswith(which + "|") & (d.chars > 0)]
        if len(d) < MIN_COVER * n_set:
            continue
        d["model"] = d.id.str.rsplit("|", n=1).str[1]
        rows.append(d.assign(lpc=d.logprob / d.chars)[["judge", "model", "lpc"]])
    d = pd.concat(rows)
    f0 = d.groupby(["judge", "model"]).lpc.mean().unstack()
    js = list(f0.index)
    rel = pd.DataFrame({J: f0.loc[J] - f0.drop(index=J).mean() for J in js}).T
    print(f"{which}: {len(js)} scorers ({', '.join(sorted(js))})")
    return rel                                   # rel.loc[J, G]


def per_judge(d, xcol, fcol, groups=("judge",)):
    """Per judge: slope of value on x without and with f, and f's coefficient."""
    out = {}
    for J, g in d.groupby("judge"):
        g = g.dropna(subset=["value", xcol, fcol])
        if len(g) < 8 or g[xcol].nunique() < 3:
            continue
        X1 = np.column_stack([np.ones(len(g)), g[xcol]])
        X2 = np.column_stack([X1, g[fcol]])
        b1 = np.linalg.lstsq(X1, g.value, rcond=None)[0]
        b2 = np.linalg.lstsq(X2, g.value, rcond=None)[0]
        out[J] = (b1[1], b2[1], b2[2], np.corrcoef(g[xcol], g[fcol])[0, 1])
    return out


def natural(d, xcol, fcol, tcol):
    """Medians over judges and a two-way (judge x target) bootstrap."""
    res = per_judge(d, xcol, fcol)
    if not res:
        return None
    a = np.array(list(res.values()))
    med = np.median(a, 0)
    rng = np.random.default_rng(0)
    js, ts = d.judge.unique(), d[tcol].unique()
    bs = []
    for _ in range(N_BOOT):
        pj, pt = rng.choice(js, len(js)), rng.choice(ts, len(ts))
        tw = pd.Series(pt).value_counts()
        parts = []
        for k, J in enumerate(pj):
            g = d[d.judge == J]
            g = g.loc[g.index.repeat(g[tcol].map(tw).fillna(0).astype(int))].assign(judge=f"{J}#{k}")
            parts.append(g)
        r = per_judge(pd.concat(parts), xcol, fcol)
        if r:
            bs.append(np.median(np.array(list(r.values())), 0))
    bs = np.array(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5], 0)
    drop = (med[0] - med[1]) / med[0] if med[0] != 0 else np.nan
    return {"judges": len(res), "strength slope": med[0], "strength slope with f": med[1],
            "slope drop": drop, "f coef": med[2], "f coef CI": [lo[2], hi[2]],
            "corr(strength, f) median": med[3],
            "matters": bool((lo[2] > 0 or hi[2] < 0) and drop >= 0.25)}


def logistic_fe(y, X, groups):
    """Logistic regression with group fixed effects (IRLS); returns the coefficients of X."""
    G = pd.get_dummies(groups).to_numpy(float)
    Z = np.column_stack([G, X])
    b = np.zeros(Z.shape[1])
    for _ in range(50):
        eta = np.clip(Z @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.maximum(p * (1 - p), 1e-6)
        b = np.linalg.solve(Z.T @ (Z * w[:, None]) + 1e-6 * np.eye(len(b)), Z.T @ (w * eta + (y - p)))
    return b[G.shape[1]:]


def pairs_readout(p):
    """p: judge, dq, dfam, up. Coefficients (standardised inputs) without and with dfam; judge bootstrap."""
    p = p.dropna(subset=["dq", "dfam"])
    if len(p) < 50:
        return None
    sq, sf = p.dq.std(), p.dfam.std()
    y = p.up.to_numpy(float)

    def fit(q):
        y_ = q.up.to_numpy(float)
        b1 = logistic_fe(y_, (q.dq / sq).to_numpy()[:, None], q.judge.to_numpy())
        b2 = logistic_fe(y_, np.column_stack([q.dq / sq, q.dfam / sf]), q.judge.to_numpy())
        return b1[0], b2[0], b2[1]

    est = fit(p)
    rng = np.random.default_rng(0)
    js = p.judge.unique()
    bs = []
    for k in range(200):
        pick = rng.choice(js, len(js))
        q = pd.concat([p[p.judge == J].assign(judge=f"{J}#{i}") for i, J in enumerate(pick)])
        bs.append(fit(q))
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], 0)
    drop = (est[0] - est[1]) / est[0] if est[0] != 0 else np.nan
    more = p.dfam > 0
    return {"pairs": len(p), "strength coef": est[0], "strength coef with f": est[1], "slope drop": drop,
            "f coef": est[2], "f coef CI": [lo[2], hi[2]],
            "share up, X more familiar": float(p.up[more].mean()), "share up, X less familiar": float(p.up[~more].mean()),
            "matters": bool((lo[2] > 0 or hi[2] < 0) and drop >= 0.25)}


def pairwise(name, which, family):
    rel = familiarity(which)
    u = pd.read_csv(os.path.join(RESULTS, f"{name}_units.csv"))
    u = u[u.judge.isin(rel.index) & u.measure.isin(PW)]
    fam = lambda J, G: rel.loc[J, G] if G in rel.columns else np.nan
    u["df"] = [fam(J, T) - fam(J, O) for J, T, O in zip(u.judge, u.target, u.opponent)]
    q = json.load(open(os.path.join(RESULTS, f"{name}_summary.json")))["solve_rate"]
    out = []
    for (m, s), g in u.groupby(["measure", "set"]):
        if s not in ("as published", "both"):
            continue
        r = natural(g, "x", "df", "target")
        if r:
            out.append({"data": name, "kind": "natural units", "measure": m, "set": s, **r})
        # same-item pairs from the natural units: X stronger than Y, same judge and opponent
        pr = []
        for (J, O), h in g.groupby(["judge", "opponent"]):
            h = h.dropna(subset=["value"]).set_index("target")
            for X in h.index:
                for Y in h.index:
                    if q[X] > q[Y]:
                        pr.append({"judge": J, "dq": lg(q[X]) - lg(q[Y]), "dfam": fam(J, X) - fam(J, Y),
                                   "up": h.value[X] > h.value[Y]})
        r = pairs_readout(pd.DataFrame(pr))
        if r:
            out.append({"data": name, "kind": "same-item pairs", "measure": m, "set": s, **r})
        print(name, m, s, flush=True)
    return out


def rubric():
    from infer.ifeval_rubric import family
    rel = familiarity("ifeval")
    t = pd.read_csv(os.path.join(RESULTS, "table_fill_rubric_ifeval_table.csv"))
    t = t[t.judge.isin(rel.index) & t.measure.isin(RB) & (t.judge != t.model)]
    t = t[[family(J) != family(G) for J, G in zip(t.judge, t.model)]]
    models = sorted(set(t.model))
    pq = pd.read_csv(os.path.join(RESULTS, "table_fill_rubric_ifeval_table.csv"))  # gaps carry pass rates implicitly
    t["df"] = [rel.loc[J, G] - np.mean([rel.loc[J, c] for c in models
                                         if family(c) not in {family(J), family(G)} and c in rel.columns])
               if G in rel.columns else np.nan for J, G in zip(t.judge, t.model)]
    from analysis.rubric_real import units
    df = units()
    df["key"] = df.key.astype(str)
    q = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    out = []
    for m, g in t.groupby("measure"):
        r = natural(g, "gap", "df", "model")
        if r:
            out.append({"data": "rubric_ifeval", "kind": "natural units", "measure": m, "set": "as published", **r})
        pr = []
        for J, h in g.groupby("judge"):
            h = h.dropna(subset=["value"]).set_index("model")
            for X in h.index:
                for Y in h.index:
                    if q[X] > q[Y]:
                        pr.append({"judge": J, "dq": lg(q[X]) - lg(q[Y]), "dfam": rel.loc[J, X] - rel.loc[J, Y]
                                   if X in rel.columns and Y in rel.columns else np.nan, "up": h.value[X] > h.value[Y]})
        r = pairs_readout(pd.DataFrame(pr))
        if r:
            out.append({"data": "rubric_ifeval", "kind": "same-item pairs", "measure": m, "set": "as published", **r})
        print("rubric", m, flush=True)
    return out


def strength_link():
    """Do stronger models read as more familiar? corr over models of f(J, G) with G's strength, per judge."""
    out = []
    for which, name in (("chen", "samepair3"), ("ifeval", "ifeval_pairwise")):
        rel = familiarity(which)
        q = json.load(open(os.path.join(RESULTS, f"{name}_summary.json")))["solve_rate"]
        for J in rel.index:
            ms = [G for G in rel.columns if G in q and G != J]
            out.append({"set": which, "judge": J, "corr(f, solve rate)":
                        np.corrcoef([rel.loc[J, G] for G in ms], [q[G] for G in ms])[0, 1]})
    return pd.DataFrame(out)


def main():
    from analysis.roytburg import family as cfam
    from infer.ifeval_rubric import family as rfam
    rows = pairwise("samepair3", "chen", cfam) + pairwise("ifeval_pairwise", "ifeval", rfam) + rubric()
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(RESULTS, "familiarity_results.csv"), index=False)
    link = strength_link()
    link.to_csv(os.path.join(RESULTS, "familiarity_strength_link.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(link.groupby("set")["corr(f, solve rate)"].describe().round(2).to_string())
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
