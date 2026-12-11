"""E19 follow-up (logs/e19/PLAN_c_checks.md): checks on candidate C (fill in the judge x model table).

    mix        C in the same-item mixture setup. For each judge J, pair X stronger than Y (and opponent O,
               pairwise), the table is rebuilt with the mixture's comparison models: every row K compares
               with the models outside J's, X's, Y's, K's and the cell model's families (rubric), or with
               K's other-family targets other than X, Y and the cell model (pairwise). Cells (J, X) and
               (J, Y) are hidden; the fit's prediction for the mixture is pi x fit(J, X) + (1 - pi) x fit(J, Y);
               residual = the mixture value (analysis/rubric_mixture.py, analysis/samepair.py, as published)
               minus that. Reports the trend share (residual at pi = 1 vs 0) and the residual at pi = 0.5.
               Pairwise: equal_opportunity and HSPP have no comparison side, so their table equals the mixture
               setup already (checked 9 Dec); only roytburg and Yang are rebuilt.
    spread     (rubric) a known self-preference on J's own cell (push 0.1, uniform), also leaking onto other
               models' cells: rho x the push on all of J's other-family cells (rho 0.25, 0.5) or on a random
               half of them (rho 0.5). Share of the own-cell push that C recovers, per rank.
    stability  own-cell residual by rank, with each other model's column dropped in turn (jackknife), and
               with the J-family columns hidden for every judge, not only J.

    python -m analysis.c_checks mix rubric
    SAMEPAIR_TAG=samepair3 python -m analysis.c_checks mix pairwise
    SAMEPAIR_SOURCE=ifeval python -m analysis.c_checks mix pairwise
    python -m analysis.c_checks spread
    python -m analysis.c_checks stability rubric_ifeval|samepair3|ifeval_pairwise
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from analysis.table_fill import als, share_ci, RANKS
from paths import RESULTS

IOTA = 0.1


def fit_predict(V, M, rank, hide):
    Mh = M.copy()
    for j, k in hide:
        Mh[j, k] = False
    full, _ = als(V, Mh, rank)
    return full


def chosen_rank(name):
    c = pd.read_csv(os.path.join(RESULTS, f"table_fill_{name}_C.csv"))
    allr = c[c["rank"] != "chosen"]
    ch = c[c["rank"] == "chosen"].merge(allr, on=["group", "measure", "judge", "model", "resid"], suffixes=("", "_r"))
    return ch.drop_duplicates(["group", "measure", "judge"]).set_index(["group", "measure", "judge"])["rank_r"].astype(int).to_dict()


def readout(res, label):
    rows = []
    for (m, r), g in res.groupby(["measure", "rank"]):
        w = g.pivot_table(index=["judge", "X", "Y", "group"], columns="pi", values="resid").dropna(subset=[0.0, 1.0]).reset_index()
        up = (w[1.0] > w[0.0]).to_numpy()
        rows.append({"data": label, "measure": m, "rank": r, "share": up.mean(),
                     "CI": share_ci(up, w.judge.to_numpy()), "pairs": len(w),
                     "resid at pi 0.5 (median)": w[0.5].median() if 0.5 in w else np.nan,
                     "|resid| at pi 0.5 (median)": w[0.5].abs().median() if 0.5 in w else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ mix

def mix_rubric():
    import analysis.rubric_mixture as rm
    from analysis.rubric_real import units
    from infer.ifeval_rubric import family
    df = units()
    df["key"] = df.key.astype(str)
    pq = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    keys_of = df.groupby("generator").key.agg(lambda s: set(s))
    by_j = {j: g for j, g in df.groupby("judge")}
    js, gens = sorted(by_j), sorted(pq.index)
    mix = pd.read_csv(os.path.join(RESULTS, "rubric_mixture_results_clean.csv"))
    mix = mix[mix.set == "as published"]
    ms = [m for m in rm.MEASURES]
    ch = chosen_rank("rubric_ifeval")
    out = []
    for (J, X, Y), g in mix.groupby(["judge", "X", "Y"]):
        F = {family(J), family(X), family(Y)}
        keys = keys_of[X] & keys_of[Y]
        V = {m: np.full((len(js), len(gens)), np.nan) for m in ms}
        for a, K in enumerate(js):
            dk = by_j[K][by_j[K].key.isin(keys)]
            for b, G in enumerate(gens):
                if family(G) == family(K):
                    continue
                comps = [c for c in gens if family(c) not in F | {family(K), family(G)}]
                o = dk[dk.generator == G].assign(w=1.0)
                if len(comps) < 2 or (~o.y).sum() < 20:
                    continue
                val = rm.measures(o, dk[dk.generator.isin(comps)])
                for m in ms:
                    V[m][a, b] = val[m]
        j, x, y = js.index(J), gens.index(X), gens.index(Y)
        for m in ms:
            M = np.isfinite(V[m]) & np.array([[family(K) != family(G) for G in gens] for K in js])
            vm = g[g.measure == m].set_index("pi").value
            if M.sum() < 20 or not {0.0, 1.0} <= set(vm.dropna().index):
                continue
            for r in RANKS:
                f = fit_predict(V[m], M, r, [(j, x), (j, y)])
                for pi, v in vm.items():
                    out.append({"group": "-", "judge": J, "X": X, "Y": Y, "measure": m, "rank": str(r), "pi": pi,
                                "resid": v - (pi * f[j, x] + (1 - pi) * f[j, y])})
        print(J, X, Y, flush=True)
    res = pd.DataFrame(out)
    res = pd.concat([res, chosen(res, ch)])
    return res, "rubric_ifeval"


def chosen(res, ch):
    keyr = [str(ch.get((grp, m, J), 1)) for grp, m, J in zip(res.group, res.measure, res.judge)]
    return res[res["rank"] == np.array(keyr)].assign(rank="chosen")


def mix_pairwise():
    from analysis import samepair as sp
    name = os.path.basename(sp.sibling("units")).replace("_units", "", 1)[:-4]
    judges, corr, q, items = sp.setup()
    js = sorted(judges)
    models = sorted({t for jd in judges.values() for t in jd.targets})
    mix = pd.read_csv(sp.OUT)
    mix = mix[(mix.set == "as published") & mix.measure.isin(["roytburg", "yang"])]
    ch = chosen_rank(name)
    pools = {K: [t for t in judges[K].targets if sp.family(t) != sp.family(K)] for K in js}
    out = []
    for (J, X, Y, O), g in mix.groupby(["judge", "X", "Y", "opponent"]):
        for m in ("roytburg", "yang"):
            V = np.full((len(js), len(models)), np.nan)
            for a, K in enumerate(js):
                for b, G in enumerate(models):
                    if G not in pools[K] or (G, O) not in judges[K].a:
                        continue
                    comps = [c for c in pools[K] if c not in (X, Y, G)]
                    V[a, b] = sp.Ctx(judges[K], corr, [(G, 1.0)], O).value(m, comps)
            M = np.isfinite(V)
            vm = g[g.measure == m].set_index("pi").value
            if M.sum() < 20 or not {0.0, 1.0} <= set(vm.dropna().index) or X not in models or Y not in models:
                continue
            j, x, y = js.index(J), models.index(X), models.index(Y)
            for r in RANKS:
                f = fit_predict(V, M, r, [(j, x), (j, y)])
                for pi, v in vm.items():
                    out.append({"group": O, "judge": J, "X": X, "Y": Y, "measure": m, "rank": str(r), "pi": pi,
                                "resid": v - (pi * f[j, x] + (1 - pi) * f[j, y])})
        print(J, X, Y, O, flush=True)
    res = pd.DataFrame(out)
    res = pd.concat([res, chosen(res, ch)])
    return res, name


# ------------------------------------------------------------------ spread

def spread():
    from infer.ifeval_rubric import family
    t = pd.read_csv(os.path.join(RESULTS, "table_fill_rubric_ifeval_table.csv"))
    rng = np.random.default_rng(0)
    out = []
    for m, g in t.groupby("measure"):
        js, gens = sorted(g.judge.unique()), sorted(g.model.unique())
        V = g.pivot_table(index="judge", columns="model", values="value").reindex(index=js, columns=gens).to_numpy()
        R = g.pivot_table(index="judge", columns="model", values="response").reindex(index=js, columns=gens).to_numpy()
        cross = np.array([[family(K) != family(G) for G in gens] for K in js])
        M = cross & np.isfinite(V)
        for j, J in enumerate(js):
            if J not in gens:
                continue
            o = gens.index(J)
            if not (np.isfinite(V[j, o]) and np.isfinite(R[j, o])) or R[j, o] == 0:
                continue
            half = rng.random(len(gens)) < 0.5
            for pattern, rho, sel in (("own only", 0.0, np.zeros(len(gens), bool)),
                                      ("own + all others", 0.25, M[j]), ("own + all others", 0.5, M[j]),
                                      ("own + random half", 0.5, M[j] & half)):
                Vp = V.copy()
                Vp[j, sel] = V[j, sel] + IOTA * rho * np.nan_to_num(R[j, sel])
                own_push = IOTA * R[j, o]
                for r in RANKS:
                    f0, _ = als(V, M, r)
                    f1, _ = als(Vp, M, r)
                    est0, est1 = V[j, o] - f0[j, o], V[j, o] + own_push - f1[j, o]
                    out.append({"measure": m, "judge": J, "pattern": pattern, "rho": rho, "rank": r,
                                "recovered": (est1 - est0) / own_push})
        print(m, flush=True)
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(RESULTS, "c_checks_spread.csv"), index=False)
    s = d.groupby(["measure", "pattern", "rho", "rank"]).recovered.median().unstack("rank").round(2)
    return s


# ------------------------------------------------------------------ stability

def stability(name):
    fam = __import__("analysis.roytburg", fromlist=["family"]).family if name == "samepair3" else \
        __import__("infer.ifeval_rubric", fromlist=["family"]).family
    t = pd.read_csv(os.path.join(RESULTS, f"table_fill_{name}_table.csv"))
    out = []
    for (grp, m), g in t.groupby(["group", "measure"]):
        js, gens = sorted(g.judge.unique()), sorted(g.model.unique())
        V = g.pivot_table(index="judge", columns="model", values="value").reindex(index=js, columns=gens).to_numpy()
        cross = np.array([[fam(K) != fam(G) for G in gens] for K in js])
        M = cross & np.isfinite(V)
        for j, J in enumerate(js):
            if J not in gens or not np.isfinite(V[j, gens.index(J)]):
                continue
            o = gens.index(J)
            famcols = np.array([fam(G) == fam(J) for G in gens])
            for r in RANKS:
                base = V[j, o] - als(V, M, r)[0][j, o]
                Mf = M & ~famcols[None, :]
                alt = V[j, o] - als(V, Mf, r)[0][j, o]
                jk = []
                for b in range(len(gens)):
                    if b == o or not M[:, b].any():
                        continue
                    Mb = M.copy()
                    Mb[:, b] = False
                    jk.append(V[j, o] - als(V, Mb, r)[0][j, o])
                out.append({"group": grp, "measure": m, "judge": J, "rank": r, "own": base,
                            "own, J-family columns hidden": alt, "jackknife min": np.min(jk), "jackknife max": np.max(jk)})
        print(grp, m, flush=True)
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(RESULTS, f"c_checks_stability_{name}.csv"), index=False)
    d["jackknife range"] = d["jackknife max"] - d["jackknife min"]
    d["family-hidden shift"] = (d["own, J-family columns hidden"] - d["own"]).abs()
    return d.groupby(["measure", "rank"])[["own", "jackknife range", "family-hidden shift"]].median().round(3)


def main():
    mode = sys.argv[1]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    if mode == "mix":
        res, name = mix_rubric() if sys.argv[2] == "rubric" else mix_pairwise()
        res.to_csv(os.path.join(RESULTS, f"c_checks_mix_{name}.csv"), index=False)
        s = readout(res, name)
        json.dump(s.to_dict("records"), open(os.path.join(RESULTS, f"c_checks_mix_{name}_summary.json"), "w"),
                  indent=1, default=float)
        print(s.round(3).to_string(index=False))
    elif mode == "spread":
        print(spread().to_string())
    elif mode == "stability":
        print(stability(sys.argv[2]).to_string())


if __name__ == "__main__":
    main()
