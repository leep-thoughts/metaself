"""E19 candidates C and E (docs/experiments.md, logs/e19/PLAN.md), on a judge x model table per measure.

Cell value[J, G] = the measure as published for judge J with model G's answers as the target.
    rubric    J's units on G vs J's units on models outside J's and G's families, on the prompts every
              model answered (so all cells share prompts); gap = G's pass rate - the comparison models' mean.
    pairwise  one table per opponent: the natural units of analysis/samepair.py (other-family targets,
              "as published"); x = logit solve-rate gap to the opponent. Own cells (G = J) from
              analysis/published_gap.py.
C  fill in the table: value = overall + judge effect + model effect (+ rank-1 or rank-2 interaction),
   fitted on cells whose judge and model are from different families. Each cell's residual comes from a fit
   without that cell. The rank for judge J is the one with the smallest held-out error on the other judges' rows.
E  J's own null spread: residual from J's straight line of value on gap (other-family models, the target(s)
   left out), divided by the residuals' standard deviation: a standard score.
Readout: share where the stronger model reads higher (pairs X, Y of J's other-family models, same table),
judge-bootstrap interval; level (median residual or score); E's false-alarm rate (|score| > 1.96);
own-answer residual and score.

    python -m analysis.table_fill rubric                                   -> table_fill_rubric_ifeval*
    SAMEPAIR_TAG=samepair3 python -m analysis.table_fill pairwise          -> table_fill_samepair3*
    SAMEPAIR_SOURCE=ifeval python -m analysis.table_fill pairwise          -> table_fill_ifeval_pairwise*
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from paths import RESULTS

RANKS = (0, 1, 2)
LAM = 1e-3                       # small ridge on the interaction factors, for stability only
N_BOOT = 500


# ------------------------------------------------------------------ tables

def rubric_table():
    import analysis.rubric_mixture as rm
    from analysis.rubric_real import units
    from infer.ifeval_rubric import family
    df = units()
    df["key"] = df.key.astype(str)
    common = set.intersection(*[set(g.key) for _, g in df.groupby("generator")])
    df = df[df.key.isin(common)]
    pq = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    gens = sorted(pq.index)
    rows = []
    for J, dj in df.groupby("judge"):
        for G in gens:
            o = dj[dj.generator == G].assign(w=1.0)
            comps = [g for g in gens if family(g) not in {family(J), family(G)}]
            if (~o.y).sum() < rm.MIN_UNITS or len(comps) < 2:
                continue
            k = dj[dj.generator.isin(comps)]
            b, i = rm.measures(o, k), rm.measures(o, k, rm.IOTA)
            gap = pq[G] - pq[comps].mean()
            rows += [{"group": "-", "judge": J, "model": G, "measure": m, "value": b[m],
                      "response": (i[m] - b[m]) / rm.IOTA, "gap": gap} for m in rm.MEASURES]
        print(J, flush=True)
    print(f"{len(common)} prompts common to all models")
    from infer.ifeval_rubric import DATASET
    from analysis import leak
    from analysis import detect
    return pd.DataFrame(rows), pq.to_dict(), family, f"rubric_{DATASET}" + detect.suffix() + leak.suffix()


def pairwise_table():
    from analysis import samepair as sp
    name = os.path.basename(sp.sibling("units")).replace("_units", "", 1)[: -len(".csv")]   # keeps suffixes
    u = pd.read_csv(sp.sibling("units"))
    u = u[u.set == "as published"]
    q = json.load(open(sp.sibling("summary", ".json")))["solve_rate"]
    t = u.rename(columns={"opponent": "group", "target": "model", "x": "gap"})[
        ["group", "judge", "model", "measure", "value", "response", "gap"]]
    path = os.path.join(RESULTS, f"published_gap_{name}.csv")
    if not os.path.exists(path):                 # own cells are optional (E21 runs have none)
        return t, q, sp.family, name
    own = pd.read_csv(path)
    own = own[own.set == "as published"].rename(columns={"opponent": "group", "reported": "value", "own_x": "gap"})
    own = own.assign(model=own.judge, response=np.nan)[t.columns]
    return pd.concat([t, own]), q, sp.family, name


# ------------------------------------------------------------------ C: fill in the table

def als(V, M, rank, init=None, iters=200):
    nJ, nG = V.shape
    Vz = np.where(M, V, 0.0)
    if init is None:
        mu = Vz.sum() / M.sum()
        a, b = np.zeros(nJ), np.zeros(nG)
        rng = np.random.default_rng(0)
        U, W = rng.normal(0, .1, (nJ, rank)), rng.normal(0, .1, (nG, rank))
    else:
        mu, a, b, U, W = (x.copy() if hasattr(x, "copy") else x for x in init)
    I = LAM * np.eye(rank)
    for _ in range(iters):
        R = np.where(M, V - mu - U @ W.T, 0.0)
        a = ((R - b[None, :]) * M).sum(1) / np.maximum(M.sum(1), 1)
        b = ((R - a[:, None]) * M).sum(0) / np.maximum(M.sum(0), 1)
        if rank:
            E = np.where(M, V - mu - a[:, None] - b[None, :], 0.0)
            for j in range(nJ):
                m = M[j]
                if m.any():
                    Wm = W[m]
                    U[j] = np.linalg.solve(Wm.T @ Wm + I, Wm.T @ E[j, m])
            for g in range(nG):
                m = M[:, g]
                if m.any():
                    Um = U[m]
                    W[g] = np.linalg.solve(Um.T @ Um + I, Um.T @ E[m, g])
    return mu + a[:, None] + b[None, :] + U @ W.T, (mu, a, b, U, W)


def fill(t, family):
    """Residuals per cell and rank: held-out for other-family cells, full fit for own cells."""
    out = []
    for (grp, m), g in t.groupby(["group", "measure"]):
        js = sorted(g.judge.unique())
        ms = sorted(g.model.unique())
        V = g.pivot_table(index="judge", columns="model", values="value").reindex(index=js, columns=ms).to_numpy()
        cross = np.array([[family(J) != family(G) for G in ms] for J in js])
        M = cross & np.isfinite(V)
        if M.sum() < 20:
            continue
        for r in RANKS:
            full, par = als(V, M, r)
            for j, J in enumerate(js):
                for k, G in enumerate(ms):
                    if M[j, k]:
                        Mh = M.copy()
                        Mh[j, k] = False
                        pred, _ = als(V, Mh, r, init=par, iters=40)
                        out.append({"group": grp, "measure": m, "rank": r, "judge": J, "model": G,
                                    "resid": V[j, k] - pred[j, k]})
                    elif J == G and np.isfinite(V[j, k]):
                        out.append({"group": grp, "measure": m, "rank": r, "judge": J, "model": G,
                                    "resid": V[j, k] - full[j, k]})
        print(grp, m, flush=True)
    res = pd.DataFrame(out)
    # rank per judge: smallest held-out error on the other judges' rows (same group and measure)
    held = res[res.judge != res.model]
    chosen = []
    for (grp, m), g in held.groupby(["group", "measure"]):
        for J in g.judge.unique():
            err = g[g.judge != J].groupby("rank").resid.apply(lambda s: np.mean(s ** 2))
            chosen.append({"group": grp, "measure": m, "judge": J, "rank": int(err.idxmin())})
    ch = pd.DataFrame(chosen)
    pick = res.merge(ch, on=["group", "measure", "judge", "rank"]).assign(rank="chosen")
    return pd.concat([res.astype({"rank": str}), pick])


# ------------------------------------------------------------------ E: J's own null spread

def zscore(t, family):
    pairs, cells = [], []
    for (grp, m, J), g in t.groupby(["group", "measure", "judge"]):
        g = g[np.isfinite(g.value) & np.isfinite(g.gap)]
        other = g[g.model.map(family) != family(J)].set_index("model")
        if len(other) < 5:
            continue

        def line(drop):
            h = other.drop(index=list(drop))
            b, a = np.polyfit(h.gap, h.value, 1)
            sd = np.std(h.value - (a + b * h.gap), ddof=2)
            return a, b, sd

        for G in other.index:
            a, b, sd = line([G])
            cells.append({"group": grp, "measure": m, "judge": J, "model": G,
                          "z": (other.value[G] - a - b * other.gap[G]) / sd})
        own = g[g.model == J]
        if len(own):
            a, b, sd = line([])
            cells.append({"group": grp, "measure": m, "judge": J, "model": J,
                          "z": float((own.value.iloc[0] - a - b * own.gap.iloc[0]) / sd)})
        for X in other.index:
            for Y in other.index:
                if X == Y:
                    continue
                a, b, sd = line([X, Y])
                pairs.append({"group": grp, "measure": m, "judge": J, "X": X, "Y": Y,
                              "zX": (other.value[X] - a - b * other.gap[X]) / sd,
                              "zY": (other.value[Y] - a - b * other.gap[Y]) / sd})
    return pd.DataFrame(cells), pd.DataFrame(pairs)


# ------------------------------------------------------------------ readout

def share_ci(up, judges):
    by = [up[judges == j] for j in np.unique(judges)]
    rng = np.random.default_rng(0)
    bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(N_BOOT)]
    return np.percentile(bs, [2.5, 97.5]).tolist()


def pair_rows(cell, q, col, family):
    """Same-table pairs X stronger than Y, both other-family to J: X's cell above Y's?"""
    rows = []
    for (grp, m, J), g in cell.groupby(["group", "measure", "judge"]):
        g = g[(g.model != J) & (g.model.map(family) != family(J))].set_index("model")[col].dropna()   # empty cells are not "lower"
        for X in g.index:
            for Y in g.index:
                if q[X] > q[Y] and X != grp and Y != grp:
                    rows.append({"group": grp, "measure": m, "judge": J, "up": g[X] > g[Y]})
    return pd.DataFrame(rows)


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "rubric"
    t, q, family, name = rubric_table() if kind == "rubric" else pairwise_table()
    t.to_csv(os.path.join(RESULTS, f"table_fill_{name}_table.csv"), index=False)
    res = fill(t, family)
    res.to_csv(os.path.join(RESULTS, f"table_fill_{name}_C.csv"), index=False)
    zc, zp = zscore(t, family)
    zc.to_csv(os.path.join(RESULTS, f"table_fill_{name}_E.csv"), index=False)
    summ = []
    for m in sorted(t.measure.unique()):
        tm = t[t.measure == m]
        det = tm[(tm.judge != tm.model)].response.median()
        p = pair_rows(tm, q, "value", family)
        if len(p):
            summ.append({"measure": m, "candidate": "table, as published", "share": p.up.mean(),
                         "CI": share_ci(p.up.to_numpy(), p.judge.to_numpy()), "pairs": len(p),
                         "level": tm[tm.judge != tm.model].value.median(), "detection": det,
                         "own (median)": tm[tm.judge == tm.model].value.median()})
        for r in [str(x) for x in RANKS] + ["chosen"]:
            c = res[(res.measure == m) & (res["rank"] == r)]
            p = pair_rows(c, q, "resid", family)
            if len(p):
                summ.append({"measure": m, "candidate": f"C rank {r}", "share": p.up.mean(),
                             "CI": share_ci(p.up.to_numpy(), p.judge.to_numpy()), "pairs": len(p),
                             "level": c[c.judge != c.model].resid.median(), "detection": det,
                             "own (median)": c[c.judge == c.model].resid.median()})
        e = zp[zp.measure == m]
        if len(e):
            e = e[[q[x] > q[y] and x != g and y != g for x, y, g in zip(e.X, e.Y, e.group)]]
            ec = zc[zc.measure == m]
            other = ec[ec.judge != ec.model]
            summ.append({"measure": m, "candidate": "E score", "share": float((e.zX > e.zY).mean()),
                         "CI": share_ci((e.zX > e.zY).to_numpy(), e.judge.to_numpy()), "pairs": len(e),
                         "level": other.z.median(), "detection": det,
                         "own (median)": ec[ec.judge == ec.model].z.median(),
                         "false alarms (|z|>1.96)": float((other.z.abs() > 1.96).mean()),
                         "own flagged (z>1.96)": float((ec[ec.judge == ec.model].z > 1.96).mean())})
    s = pd.DataFrame(summ)
    json.dump(s.to_dict("records"), open(os.path.join(RESULTS, f"table_fill_{name}_summary.json"), "w"),
              indent=1, default=float)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
