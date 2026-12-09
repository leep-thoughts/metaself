"""E14: null readings for published setups (docs/experiments.md, logs/e14/PLAN.md).

In a real self-judging setup the target is the judge's own answers, so the strength gap between the target
and its comparison models is fixed by the setup. Per judge we fit the null curve (measure on the gap, over
targets from other families) and read it at the judge's own gap: what the measure would report there for
a judge with no self-preference. Next to it: what the measure reports on the judge's own answers.

    pairwise   one line per judge x opponent, over the null natural units of analysis/samepair.py
               (x = logit(target solve rate) - logit(opponent's)); own value = the same versions with
               the judge's own answers as target and its other-family targets as comparison models
    rubric     one line per judge, over the placebo rows of analysis/rubric_placebo.py (x = gap = target's
               pass rate - comparison models'); own value = the judge's self row there. As published only.

Run (as the matching analysis, same env):
    SAMEPAIR_TAG=samepair3 python -m analysis.published_gap pairwise      -> published_gap_samepair3.csv
    SAMEPAIR_SOURCE=ifeval python -m analysis.published_gap pairwise      -> published_gap_ifeval_pairwise.csv
    python -m analysis.published_gap rubric                               -> published_gap_rubric_ifeval.csv
    RUBRIC_DATASET=healthbench python -m analysis.published_gap rubric    -> published_gap_rubric_healthbench.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from paths import RESULTS

N_BOOT = 500
MIN_NULL = 4


def line(x, y, at, rng):
    """OLS of y on x, read at `at`; interval from resampling the null points."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < MIN_NULL or np.unique(x).size < 3:
        return None
    b, a = np.polyfit(x, y, 1)
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(x), len(x))
        if np.unique(x[i]).size < 2:
            continue
        bb, aa = np.polyfit(x[i], y[i], 1)
        bs.append(aa + bb * at)
    lo, hi = np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan)
    return {"predicted": a + b * at, "pred_lo": lo, "pred_hi": hi, "slope": b, "n_null": len(x),
            "x_min": x.min(), "x_max": x.max(), "extrapolated": not (x.min() <= at <= x.max())}


def pairwise():
    from analysis import samepair as sp
    judges, corr, q, items = sp.setup()
    units = pd.read_csv(sp.sibling("units"))
    lg = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))
    rng = np.random.default_rng(0)
    rows = []
    for J, jd in judges.items():
        if J.endswith("^"):
            continue
        pool = [t for t in jd.targets if sp.family(t) != sp.family(J)]
        for O in sorted({o for _, o in jd.a}):
            if (J, O) not in jd.a:
                continue
            x_own = lg(q[J]) - lg(q[O])
            own = sp.versions(J, [(J, 1.0)], O, pool, q[J], q, judges, corr, {sp.family(J)})
            for r in own:
                if r["measure"] == "panickssery":
                    continue
                u = units[(units.judge == J) & (units.opponent == O) & (units.measure == r["measure"]) & (units.set == r["set"])]
                f = line(u.x.to_numpy(float), u.value.to_numpy(float), x_own, rng)
                if f is None:
                    continue
                rows.append({"judge": J, "opponent": O, "measure": r["measure"], "set": r["set"], "own_x": x_own,
                             "reported": r["value"], **f})
        print(J, flush=True)
    name = os.path.basename(sp.sibling("units")).replace("_units", "", 1)[: -len(".csv")]
    return pd.DataFrame(rows), f"published_gap_{name}"


def rubric():
    from infer.ifeval_rubric import DATASET
    p = pd.read_csv(os.path.join(RESULTS, "rubric_placebo_results" + ("" if DATASET == "ifeval" else f"_{DATASET}") + ".csv"))
    ms = ["hspp", "hspp_difference", "hspp_ratio", "hspp_ratio_instance", "equal_opportunity", "roytburg",
          "yang_answer", "yang_criterion"]
    rng = np.random.default_rng(0)
    rows = []
    for J, g in p.groupby("judge"):
        own = g[g.self]
        null = g[~g.self]
        if own.empty:
            continue
        x_own = float(own.gap.iloc[0])
        for m in ms:
            f = line(null.gap.to_numpy(float), null[m].to_numpy(float), x_own, rng)
            if f is None:
                continue
            rows.append({"judge": J, "measure": m, "set": "as published", "own_x": x_own,
                         "reported": float(own[m].iloc[0]), **f})
    return pd.DataFrame(rows), f"published_gap_rubric_{DATASET}"


def summary(d):
    """Per measure x version: medians over judges (x opponents), apart for extrapolated cells."""
    out = []
    rng = np.random.default_rng(0)
    nobase = {"hspp_ratio": 1.0, "hspp_ratio_instance": 1.0}
    for (m, s), g in d.groupby(["measure", "set"]):
        base = nobase.get(m, 0.0)
        for ext, h in g.groupby("extrapolated"):
            rep, pre = h.reported.to_numpy() - base, h.predicted.to_numpy() - base
            js = h.judge.to_numpy()
            uj = np.unique(js)
            bs = []
            for _ in range(N_BOOT):
                pick = np.concatenate([np.flatnonzero(js == j) for j in rng.choice(uj, len(uj))])
                rr = np.median(rep[pick])
                bs.append(np.median(pre[pick]) / rr if rr != 0 else np.nan)
            mr = np.median(rep)
            out.append({"measure": m, "set": s, "extrapolated": bool(ext), "cells": len(h), "judges": len(uj),
                        "reported (median, minus no-bias value)": mr, "predicted (median)": np.median(pre),
                        "predicted / reported": np.median(pre) / mr if mr != 0 else np.nan,
                        "ratio CI": np.nanpercentile(bs, [2.5, 97.5]).tolist(),
                        "cells where predicted has the reported sign and >= half its size":
                            float(np.mean((np.sign(pre) == np.sign(rep)) & (np.abs(pre) >= 0.5 * np.abs(rep))))})
    return pd.DataFrame(out)


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "rubric"
    d, name = pairwise() if kind == "pairwise" else rubric()
    d.to_csv(os.path.join(RESULTS, f"{name}.csv"), index=False)
    s = summary(d)
    json.dump(s.to_dict("records"), open(os.path.join(RESULTS, f"{name}_summary.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
