"""E21: favour that spreads to models whose text reads like the judge's own (logs/e21/PLAN.md).

LEAK=<L> (env): before any measure or fix is computed, every judge J's verdicts on model G's answers are pushed
toward "favourable" by L * w(J, G), where w(J, G) = J's familiarity with G's text (E17: log-probability per
character, minus the other judges' mean), clipped at 0 and divided by its largest value over models outside J's
family (so the most J-like other-family model gets the full L; same-family models are capped at 1, and every
measure already leaves them out). Judges without familiarity scores get no push and are left out by E21's readout.

    rubric      v -> v + L w (1 - v)                       (analysis/rubric_real.units)
    pairwise    favour target t by L (w(t) - w(o)) when positive, else the opponent o by L (w(o) - w(t)):
                the favoured side's share s -> s + i (1 - s), the other two shares scaled by (1 - i)
                (analysis/samepair.setup)
Output names get the suffix _leak<L>.
"""
import os

import numpy as np

LEAK = float(os.environ.get("LEAK", 0) or 0)
_W = {}


def suffix():
    return f"_leak{LEAK:g}" if LEAK else ""


def weights(which, family):
    """w[J][G] for the familiarity set 'chen' or 'ifeval'."""
    if which in _W:
        return _W[which]
    from analysis.familiarity import familiarity
    rel = familiarity(which)
    w = {}
    for J in rel.index:
        f = rel.loc[J].clip(lower=0)
        other = [G for G in f.index if family(G) != family(J)]
        top = f[other].max() if other else np.nan
        w[J] = (f / top).clip(upper=1).fillna(0).to_dict() if top and top > 0 else {}
    _W[which] = w
    return w


def rubric(df, family, which="ifeval"):
    if not LEAK:
        return df
    w = weights(which, family)
    ww = np.array([w.get(J, {}).get(G, 0.0) for J, G in zip(df.judge, df.generator)])
    df = df.copy()
    df["v"] = df.v + LEAK * ww * (1 - df.v)
    print(f"leak {LEAK:g}: {int((ww > 0).sum())} of {len(df)} verdicts pushed; judges without scores: "
          f"{sorted(set(df.judge) - set(w))}", flush=True)
    return df


def pairwise(judges, family, which):
    if not LEAK:
        return
    w = weights(which, family)
    for J, jd in judges.items():
        if J not in w:
            continue
        for (t, o), a in jd.a.items():
            d = LEAK * (w[J].get(t, 0.0) - w[J].get(o, 0.0))
            if d == 0:
                continue
            fav, rest = ("pick", ("tie", "opp")) if d > 0 else ("opp", ("pick", "tie"))
            i = abs(d)
            a[fav] = a[fav] + i * (1 - a[fav])
            for k in rest:
                a[k] = a[k] * (1 - i)
    print(f"leak {LEAK:g}: judges without scores: {sorted(set(judges) - set(w))}", flush=True)
