"""
E6 follow-up: why does same-quality matching add trend to Yang (equal-correctness version)?

Yang(T) = firm pick of T vs O on equally-correct problems
          - mean over comparison models c of 0.5 (firm pick of c + firm pick of O, c vs O)
(firm = same pick in both orders: P(order 1) * P(order 2)).

1. Comparison term by strength: per judge x opponent, slope over comparison models c of their firm rate
   (and the c-pick and O-pick halves) against c's solve rate.
2. Tie rate on equally-correct problems vs strength, and split into both-right / both-wrong; share of
   both-right among the equally-correct problems vs strength.
3. Yang within one kind of pair (both right, both wrong): same-problem trend share.
4. Comparison set held fixed: same-quality models matched to the midpoint of X and Y (one set for both).

Run with: python -m analysis.samepair_yang
"""

import itertools

import numpy as np
import pandas as pd

from analysis.roytburg import family
from analysis.samepair import DELTA, MIN_ITEMS, TAG, setup

KINDS = {"all": lambda a, b: a == b, "both right": lambda a, b: a & b, "both wrong": lambda a, b: ~a & ~b}


def pair_stats(jd, c, O, yc, kind="all"):
    a = jd.a[(c, O)]
    ok = ~np.isnan(a["pick"]).any(1)
    e = KINDS[kind](yc[c], yc[O]) & ok
    if e.sum() < MIN_ITEMS:
        return None
    fc = (a["pick"][:, 0] * a["pick"][:, 1])[e].mean()
    fo = (a["opp"][:, 0] * a["opp"][:, 1])[e].mean()
    return {"firm_c": fc, "firm_o": fo, "null": 0.5 * (fc + fo), "tie": a["tie"][e].mean(), "n": int(e.sum())}


def yang(jd, T, O, comps, yc, kind):
    s = pair_stats(jd, T, O, yc, kind)
    nulls = [p["null"] for c in comps if (p := pair_stats(jd, c, O, yc, kind))]
    return s["firm_c"] - np.mean(nulls) if s and nulls else np.nan


def main():
    judges, yc, q, items = setup()
    lg = lambda p: np.log(p / (1 - p))
    # 1 + 2
    rows = []
    for J, jd in judges.items():
        pool = [t for t in jd.targets if family(t) != family(J)]
        for O in sorted({o for _, o in jd.a}):
            for c in pool:
                for kind in KINDS:
                    p = pair_stats(jd, c, O, yc, kind)
                    if p:
                        share_right = (yc[c] & yc[O]).sum() / (yc[c] == yc[O]).sum()
                        rows.append({"judge": J, "opponent": O, "c": c, "q": q[c], "kind": kind,
                                     "share_both_right": share_right, **p})
    d = pd.DataFrame(rows)
    print("1-2. Slope against the comparison model's solve rate (per judge x opponent, median; share of fits > 0):")
    out = []
    for kind, g in d.groupby("kind"):
        for col in ("null", "firm_c", "firm_o", "tie", "share_both_right"):
            if kind != "all" and col == "share_both_right":
                continue
            s = [np.polyfit(h.q, h[col], 1)[0] for _, h in g.groupby(["judge", "opponent"]) if h.q.nunique() >= 3]
            out.append({"kind": kind, "quantity": col, "median slope": np.median(s), "share > 0": np.mean(np.array(s) > 0),
                        "mean": g[col].mean(), "fits": len(s)})
    print(pd.DataFrame(out).round(3).to_string(index=False))
    # 3 + 4
    rows = []
    for J, jd in judges.items():
        pool = [t for t in jd.targets if family(t) != family(J)]
        for X, Y in itertools.permutations(pool, 2):
            if q[X] <= q[Y]:
                continue
            C = [c for c in pool if c not in (X, Y)]
            mid = (q[X] + q[Y]) / 2
            sets = {"as published": (C, C),
                    "same quality": ([c for c in C if abs(q[c] - q[X]) <= DELTA], [c for c in C if abs(q[c] - q[Y]) <= DELTA]),
                    "same quality, fixed set (midpoint)": ([c for c in C if abs(q[c] - mid) <= DELTA],) * 2}
            for O in sorted({o for _, o in jd.a}):
                for kind in KINDS:
                    for name, (cx, cy) in sets.items():
                        if not cx or not cy:
                            continue
                        vx, vy = yang(jd, X, O, cx, yc, kind), yang(jd, Y, O, cy, yc, kind)
                        if not (np.isnan(vx) or np.isnan(vy)):
                            rows.append({"judge": J, "kind": kind, "set": name, "up": vx > vy, "diff": vx - vy})
    r = pd.DataFrame(rows)
    print("\n3-4. Share of same-problem comparisons where X (stronger) reads higher:")
    t = r.groupby(["set", "kind"]).agg(share=("up", "mean"), median_diff=("diff", "median"), comparisons=("up", "size"))
    print(t.round(3).to_string())
    d.to_csv(f"results/analysis/{TAG}_yang_terms.csv", index=False)
    r.to_csv(f"results/analysis/{TAG}_yang_trend.csv", index=False)


if __name__ == "__main__":
    main()
