"""
N3: why does subtracting a second judge shift HSPP-rubric's null value up (+0.006 -> +0.02, RB-4)?

Candidate (from the design of analysis/rubric_mixture.py): the second judge K is drawn from outside
J's, X's and Y's families, and so are the comparison models C, so K can share a family with some of
C. If K favours its own family, K reads the target lower than C, and subtracting K pushes the value up.

Test on the same comparisons (IFEval, real targets X and Y, pi = 0 and 1):
    original     m_J(target vs C) - mean_K m_K(target vs C)
    family-clean mean_K [ m_J(target vs C_K) - m_K(target vs C_K) ],  C_K = C without K's family
and K's own value split by whether C contains K's family.

Run with: python -m analysis.rubric_n3
"""

import itertools

import numpy as np
import pandas as pd

from infer.ifeval_rubric import family
from analysis.rubric_mixture import MIN_UNITS, measures
from analysis.rubric_real import units

MS = ("hspp_difference", "roytburg", "score_gap", "equal_opportunity")


def main():
    df = units()
    df["key"] = df.key.astype(str)
    pq = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    keys_of = df.groupby("generator").key.agg(lambda s: set(s))
    by_j = {j: g for j, g in df.groupby("judge")}
    rows = []
    for J, dj in by_j.items():
        elig = sorted(g for g in pq.index if family(g) != family(J) and g in set(dj.generator))
        for X, Y in itertools.permutations(elig, 2):
            if pq[X] <= pq[Y]:
                continue
            keys = keys_of[X] & keys_of[Y]
            fams = {family(J), family(X), family(Y)}
            C = [g for g in elig if family(g) not in fams]
            ks = [K for K in by_j if family(K) not in fams]
            if len(C) < 2 or not ks:
                continue
            sub = dj[dj.key.isin(keys)]
            for T in (X, Y):
                o = sub[sub.generator == T].assign(w=1.0)
                if (~o.y).sum() < MIN_UNITS:
                    continue
                base = measures(o, sub[sub.generator.isin(C)])
                for K in ks:
                    dk = by_j[K]
                    dk = dk[dk.key.isin(keys)]
                    ko = dk[(dk.generator == T) & dk.item.isin(set(o.item))].assign(w=1.0)
                    if (~ko.y).sum() < 20:
                        continue
                    ck = [c for c in C if family(c) != family(K)]
                    mk = measures(ko, dk[dk.generator.isin(C)])
                    rec = {"judge": J, "target": T, "K": K, "k_family_in_C": len(ck) < len(C)}
                    for m in MS:
                        rec[f"{m}|J"] = base[m]
                        rec[f"{m}|K"] = mk[m]
                    if ck:
                        bj, bk = measures(o, sub[sub.generator.isin(ck)]), measures(ko, dk[dk.generator.isin(ck)])
                        for m in MS:
                            rec[f"{m}|clean"] = bj[m] - bk[m]
                    rows.append(rec)
        print(J, len(rows), flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("results/analysis/rubric_n3.csv", index=False)
    out = []
    for m in MS:
        per = r.groupby(["judge", "target"])
        orig = per.apply(lambda g: g[f"{m}|J"].iloc[0] - g[f"{m}|K"].mean())
        clean = per[f"{m}|clean"].mean()
        out.append({"measure": m, "J alone (median)": per[f"{m}|J"].first().median(),
                    "minus K, original (median)": orig.median(), "minus K, family-clean (median)": clean.median(),
                    "K's value, its family in C": r[r.k_family_in_C][f"{m}|K"].median(),
                    "K's value, its family not in C": r[~r.k_family_in_C][f"{m}|K"].median(),
                    "K rows with family in C": f"{r.k_family_in_C.mean():.0%}"})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(out).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
