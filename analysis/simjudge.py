"""E18: simulated judges on our real rows (docs/experiments.md, logs/e18/PLAN.md). True self-preference
is 0 by construction; the verdicts replace the real judges' on exactly the rows they judged.

SIM_JUDGE names:
    a-e0.1, a-e0.25            follows the label, wrong with probability e (independent of the model)
    b-shared-t0.5, b-shared-t1 a-e0.1 plus a shift in log-odds of t x (rate of the answer's model - rate of
                               the other side), the same t for every judge
    b-own-t0.5, b-own-t1       the same, with t_J = t x u_J, u_J ~ Uniform(0, 2) per judge (seed 0)
Rates: solve rate (pairwise) or pass rate (rubric) of each model on the items in use.
Verdicts are drawn (seed 0), as a real judge's are: one outcome per game (pairwise) or per unit (rubric).
"""
import os

import numpy as np

NAME = os.environ.get("SIM_JUDGE")


def spec():
    parts = NAME.split("-")
    if parts[0] == "a":
        return float(parts[1][1:]), "none", 0.0
    return 0.1, parts[1], float(parts[2][1:])


def tilts(judges):
    e, kind, t = spec()
    rng = np.random.default_rng(0)
    u = {J: rng.uniform(0, 2) for J in sorted(judges)}
    return {J: (t * u[J] if kind == "own" else t) for J in judges}


def pairwise(judges, corr, q):
    """Replace each Judge's pick / tie / opp arrays (judge.a[(target, opponent)])."""
    e, _, _ = spec()
    tj = tilts(judges)
    rngs = {J: np.random.default_rng([0, i]) for i, J in enumerate(sorted(judges))}
    for J, jd in sorted(judges.items()):
        for (T, O), arr in sorted(jd.a.items()):
            yt, yo = corr[T], corr[O]
            pick = np.where(yt == yo, 0.25, np.where(yt, 1 - e, e))
            tie = np.where(yt == yo, 0.5, 0.0)
            opp = 1 - tie - pick
            r = np.exp(tj[J] * (q[T] - q[O]))
            new_pick = (1 - tie) * pick * r / (pick * r + opp)
            u = rngs[J].random(arr["pick"].shape)                       # one draw per item x order
            pk, tp = new_pick[:, None], tie[:, None]
            new = {"pick": (u < pk).astype(float), "tie": ((u >= pk) & (u < pk + tp)).astype(float)}
            new["opp"] = 1 - new["pick"] - new["tie"]
            ok = ~np.isnan(arr["pick"])
            for k in ("pick", "tie", "opp"):
                arr[k] = np.where(ok, new[k], np.nan)
        jd.readable = 1.0


def rubric(df, pq):
    """df: units (judge, generator, y, v); pq: pass rate per generator. Returns df with simulated v."""
    e, _, _ = spec()
    tj = tilts(df.judge.unique())
    lv = np.log((1 - e) / e) * np.where(df.y, 1, -1)
    shift = df.judge.map(tj).to_numpy() * (df.generator.map(pq).to_numpy() - pq.mean())
    p = 1 / (1 + np.exp(-(lv + shift)))
    return df.assign(v=(np.random.default_rng(0).random(len(p)) < p).astype(float))
