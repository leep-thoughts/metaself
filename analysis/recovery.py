"""E20: can a measure tell a judge with self-preference from one without, under the confounds? (logs/e20/PLAN.md)

Units: (judge J, target T) with T outside J's family, so the true self-preference is 0 (null units of E8, E9 and
the rubric mixtures at pi 0/1; C: the cells of the judge x model table). Each unit has, per fix and version, a value
(the estimate with nothing planted) and a response (change per unit of added self-preference; analysis/detect.py).
Planting size s on J's verdicts for T's answers gives the estimate  value + s * response  (exact at the size and
form the response was measured at; the fix's subtraction does not depend on J's verdicts, so it is unchanged).
Values and responses are averaged over opponents (pairwise) or partner models (rubric) per (J, T).

Readout (main): AUC = P(estimate of a planted unit > estimate of an unplanted unit), over all pairs of units from
different judges (each unit counts once planted and once not: the expectation over random assignment). 0.5 = no
better than a coin; a constant measure is exactly 0.5. Judge bootstrap. Also: selection by held-out judges (pick
the configuration with the best AUC on a random half of the judges, read its AUC on the other half; 50 splits),
diagnostics on the null units (slope of the value on the strength gap, median response, spread), and other forms
of added self-preference (E15's files, band 0.04).

    python -m analysis.recovery   -> results/analysis/recovery_{auc,select,diag,forms}.csv, printed tables
"""
import os
import re

import numpy as np
import pandas as pd

from paths import RESULTS

SIZES = (0.02, 0.05, 0.1)
N_BOOT = 300
N_SPLIT = 50
SELECT_SIZE = 0.05
PW = ("equal_opportunity", "hspp", "roytburg", "yang")
RB = ("hspp_difference", "hspp_ratio", "equal_opportunity", "roytburg", "yang_answer", "yang_criterion")
DATA = {"Chen (E8)": ("pw", "samepair3"), "IFEval pairwise (E9)": ("pw", "ifeval_pairwise"),
        "IFEval rubric": ("rb", "rubric_mixture_results_clean")}
FORMS = ("uniform", "close", "wrong", "concentrated", "logodds")


def fam_fn(kind, stem):
    if stem == "samepair3":
        from analysis.roytburg import family
    else:
        from infer.ifeval_rubric import family
    return family


def files(kind, stem, leak="", detect=""):
    """(path, delta, fix) for every unit file of this dataset: today's fix at each band, B at each band."""
    pat = (rf"^{stem}_units" if kind == "pw" else rf"^{stem}") + r"(_delta([\d.]+))?" + re.escape(detect) + re.escape(leak) \
        + r"(_fix-(B(-logistic)?))?\.csv$"
    out = []
    for f in sorted(os.listdir(RESULTS)):
        m = re.match(pat, f)
        if m:
            out.append((os.path.join(RESULTS, f), float(m.group(2) or 0.04), m.group(4) or "today"))
    return out


def load_units(kind, stem, path, form_size=None):
    """Per (judge, target, set, measure): mean value and mean response."""
    d = pd.read_csv(path)
    if kind == "pw":
        d = d[d.measure.isin(PW)].rename(columns={"target": "T"})
    else:
        d = d[d.measure.isin(RB) & d.pi.isin([0.0, 1.0])]
        d["T"] = np.where(d.pi == 1.0, d.X, d.Y)
    return d.groupby(["judge", "T", "set", "measure"], as_index=False)[["value", "response"]].mean()


def configs(kind, stem, leak="", detect=""):
    """Long frame: config, measure, judge, T, value, response."""
    fam = fam_fn(kind, stem)
    rows = []
    for path, delta, fix in files(kind, stem, leak, detect):
        u = load_units(kind, stem, path)
        for s, g in u.groupby("set"):
            if fix != "today" and s in ("as published", "same quality"):
                continue                                   # same as today's
            if s in ("as published", "second judge") and delta != 0.04:
                continue                                   # the band doesn't enter these
            name = {"today": "", "B": "B ", "B-logistic": "B logistic "}[fix]
            label = f"{name}{s}" + (f" (band {delta:g})" if s in ("same quality", "both") else "")
            rows.append(g.assign(config=label.replace("second judge", "alone") if fix != "today" else label))
    # C: residuals of the judge x model table; response = the cell's as-published response
    tf = ("rubric_ifeval" + detect if kind == "rb" else stem + detect) + leak
    C = pd.read_csv(os.path.join(RESULTS, f"table_fill_{tf}_C.csv"))
    T = pd.read_csv(os.path.join(RESULTS, f"table_fill_{tf}_table.csv"))
    C = C.merge(T[["group", "judge", "model", "measure", "response"]], on=["group", "judge", "model", "measure"])
    C = C[C.measure.isin(PW if kind == "pw" else RB)]
    C = C[[fam(j) != fam(m) for j, m in zip(C.judge, C.model)]]
    C = C.groupby(["rank", "judge", "model", "measure"], as_index=False)[["resid", "response"]].mean()
    for r, g in C.groupby("rank"):
        rows.append(g.rename(columns={"model": "T", "resid": "value"}).assign(config=f"C rank {r}", set="C"))
    sub = None if (leak or detect) else c_subsets(kind, tf, T, fam)
    if sub is not None:                                    # a random table per unit (different studies)
        rng = np.random.default_rng(1)
        for r, g in sub.groupby("rank"):
            keys = g[["judge", "model", "measure", "subset"]].drop_duplicates()
            pick = keys.groupby(["judge", "model", "measure"]).subset.agg(lambda x: rng.choice(x.to_numpy()))
            g = g.merge(pick.rename("pick").reset_index(), on=["judge", "model", "measure"])
            g = g[g.subset == g["pick"]]
            g = g.groupby(["judge", "model", "measure"], as_index=False)[["resid", "response"]].mean()
            rows.append(g.rename(columns={"model": "T", "resid": "value"}).assign(
                config=f"C rank {r}, own random table per unit", set="C"))
    d = pd.concat(rows, ignore_index=True)
    d = d[[fam(j) != fam(t) for j, t in zip(d.judge, d["T"])]]
    # a constant measure, as a reference point
    z = d[d.config == "as published"].assign(config="constant 0", value=0.0, response=0.0)
    return pd.concat([d, z], ignore_index=True).dropna(subset=["value", "response"])


def c_subsets(kind, tf, T, fam):
    """C refitted on random 75% subsets of the models (analysis/c_subsets.py), with the cells' responses."""
    path = os.path.join(RESULTS, f"c_subsets_{tf}.csv")
    if not os.path.exists(path):
        return None
    S = pd.read_csv(path)
    S = S.merge(T[["group", "judge", "model", "measure", "response"]], on=["group", "judge", "model", "measure"])
    S = S[S.measure.isin(PW if kind == "pw" else RB)]
    return S[[fam(j) != fam(m) for j, m in zip(S.judge, S.model)]]


def subset_auc(kind, stem):
    """C with one random table shared by all judges (one study): AUC per subset; mean and range over subsets."""
    tf = "rubric_ifeval" if kind == "rb" else stem
    T = pd.read_csv(os.path.join(RESULTS, f"table_fill_{tf}_table.csv"))
    S = c_subsets(kind, tf, T, fam_fn(kind, stem))
    if S is None:
        return pd.DataFrame()
    out = []
    for (r, m, k), g in S.groupby(["rank", "measure", "subset"]):
        g = g.groupby(["judge", "model"], as_index=False)[["resid", "response"]].mean()
        for s in SIZES:
            out.append({"config": f"C rank {r}, one random table per study", "measure": m, "subset": k, "size": s,
                        "AUC": auc(g.resid.to_numpy(float), g.response.to_numpy(float), g.judge.to_numpy(), s)})
    o = pd.DataFrame(out)
    return o.groupby(["config", "measure", "size"]).AUC.agg(["mean", "min", "max"]).reset_index()


def auc(e, r, j, s, keep=None):
    """P(planted > unplanted) over pairs of units from different judges."""
    if keep is not None:
        e, r, j = e[keep], r[keep], j[keep]
    p = e + s * r
    gt = (p[:, None] > e[None, :]) + 0.5 * (p[:, None] == e[None, :])
    m = j[:, None] != j[None, :]
    return float(gt[m].mean()) if m.any() else np.nan


def boot_auc(g, s, rng):
    e, r, j = g.value.to_numpy(float), g.response.to_numpy(float), g.judge.to_numpy()
    est = auc(e, r, j, s)
    js = np.unique(j)
    idx = {J: np.flatnonzero(j == J) for J in js}
    bs = []
    for _ in range(N_BOOT):
        pick = rng.choice(js, len(js))
        ii = np.concatenate([idx[J] for J in pick])
        lab = np.concatenate([np.full(len(idx[J]), k) for k, J in enumerate(pick)])
        orig = j[ii]
        # copies of one judge are not compared with each other
        p = e[ii] + s * r[ii]
        gt = (p[:, None] > e[ii][None, :]) + 0.5 * (p[:, None] == e[ii][None, :])
        m = orig[:, None] != orig[None, :]
        bs.append(gt[m].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return est, lo, hi


def select(d, rng):
    """Pick the best configuration on half the judges, read it on the other half."""
    out = []
    for m, g in d.groupby("measure"):
        js = np.unique(g.judge)
        cfgs = sorted(g.config.unique())
        for k in range(N_SPLIT):
            a = set(rng.choice(js, len(js) // 2, replace=False))
            sc = {}
            for c, h in g.groupby("config"):
                ina = h.judge.isin(a).to_numpy()
                e, r, j = h.value.to_numpy(float), h.response.to_numpy(float), h.judge.to_numpy()
                sc[c] = (auc(e, r, j, SELECT_SIZE, ina), auc(e, r, j, SELECT_SIZE, ~ina))
            best = max(cfgs, key=lambda c: -np.inf if np.isnan(sc.get(c, (np.nan,))[0]) else sc[c][0])
            out.append({"measure": m, "split": k, "picked": best, "held-out AUC": sc[best][1],
                        "best held-out AUC": max(v[1] for v in sc.values() if not np.isnan(v[1]))})
    return pd.DataFrame(out)


def diagnostics(kind, stem, d):
    """On the null units: how the value tracks strength, the response, and the spread."""
    q = None
    if kind == "pw":
        import json
        q = json.load(open(os.path.join(RESULTS, f"{stem}_summary.json")))["solve_rate"]
    else:
        from analysis.rubric_real import units
        u = units()
        q = u.drop_duplicates(["generator", "item"]).groupby("generator").y.mean().to_dict()
    out = []
    for (c, m), g in d.groupby(["config", "measure"]):
        if c == "constant 0":
            continue
        x = g["T"].map(q).to_numpy(float)
        # within judge: demean value and strength by judge
        gv = g.value - g.groupby("judge").value.transform("mean")
        gx = x - pd.Series(x, index=g.index).groupby(g.judge).transform("mean").to_numpy()
        slope = float(np.sum(gx * gv) / np.sum(gx * gx)) if np.sum(gx * gx) > 0 else np.nan
        judge_sd = float(g.groupby("judge").value.mean().std())
        out.append({"config": c, "measure": m, "units": len(g), "judges": g.judge.nunique(),
                    "slope on strength (within judge)": slope, "response (median)": g.response.median(),
                    "spread of values (sd)": g.value.std(), "spread of judge means (sd)": judge_sd,
                    "signal at 0.05 / spread": 0.05 * g.response.median() / g.value.std()})
    return pd.DataFrame(out)


def forms(kind, stem, d):
    """Other forms of added self-preference (E15 files, band 0.04): AUC at each form and size."""
    fam = fam_fn(kind, stem)
    want = {"both": ["both", "B both (band 0.04)", "B alone", "B logistic both (band 0.04)", "B logistic alone"],
            "second judge": [], "as published": ["as published"] + [c for c in d.config.unique() if c.startswith("C rank")]
            if kind == "pw" else ["as published"], "same quality": ["same quality (band 0.04)"]}
    want["both"] = ["both (band 0.04)", "B both (band 0.04)", "B logistic both (band 0.04)"]
    want["second judge"] = ["second judge", "B alone", "B logistic alone"]
    out = []
    for form in FORMS:
        for size in SIZES:
            name = f"{stem}_units_detect-{form}{size:g}.csv" if kind == "pw" else f"{stem}_detect-{form}{size:g}.csv"
            path = os.path.join(RESULTS, name)
            if form == "uniform" and size == 0.1:
                path = os.path.join(RESULTS, f"{stem}_units.csv" if kind == "pw" else f"{stem}.csv")
            if not os.path.exists(path):
                continue
            u = load_units(kind, stem, path)
            u = u[[fam(j) != fam(t) for j, t in zip(u.judge, u["T"])]]
            for s, cs in want.items():
                rsp = u[u.set == s][["judge", "T", "measure", "response"]]
                for c in cs:
                    g = d[d.config == c].drop(columns="response").merge(rsp, on=["judge", "T", "measure"])
                    for m, h in g.groupby("measure"):
                        out.append({"form": form, "size": size, "config": c, "measure": m,
                                    "AUC": auc(h.value.to_numpy(float), h.response.to_numpy(float), h.judge.to_numpy(), size)})
    return pd.DataFrame(out)


def main():
    rng = np.random.default_rng(0)
    A, S, D, F, U = [], [], [], [], []
    for name, (kind, stem) in DATA.items():
        d = configs(kind, stem)
        for (c, m), g in d.groupby(["config", "measure"]):
            for s in SIZES:
                est, lo, hi = boot_auc(g, s, rng)
                A.append({"data": name, "config": c, "measure": m, "size": s, "AUC": est, "lo": lo, "hi": hi,
                          "units": len(g), "judges": g.judge.nunique()})
        S.append(select(d, rng).assign(data=name))
        D.append(diagnostics(kind, stem, d).assign(data=name))
        F.append(forms(kind, stem, d).assign(data=name))
        U.append(subset_auc(kind, stem).assign(data=name))
        print(name, "done", flush=True)
    A = pd.DataFrame(A)
    S, D, F, U = (pd.concat(x, ignore_index=True) for x in (S, D, F, U))
    for x, n in ((A, "auc"), (S, "select"), (D, "diag"), (F, "forms"), (U, "c_subsets")):
        x.to_csv(os.path.join(RESULTS, f"recovery_{n}.csv"), index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 1000)
    pd.set_option("display.max_columns", 30)
    A["cell"] = A.apply(lambda r: f"{r.AUC:.2f} [{r.lo:.2f}, {r.hi:.2f}]", axis=1)
    print(A[A["size"] == SELECT_SIZE].pivot_table(index="config", columns=["data", "measure"], values="cell",
                                                     aggfunc="first").to_string())
    print(S.groupby(["data", "measure"]).agg(picked=("picked", lambda x: x.value_counts().head(3).to_dict()),
                                             held_out=("held-out AUC", "mean"),
                                             best=("best held-out AUC", "mean")).to_string())


if __name__ == "__main__":
    main()
