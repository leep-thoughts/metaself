"""E19 follow-up: how stable is each fix's value on the judge's own answers? (logs/e19/PLAN_c_checks.md)

For every judge J: the measure on J's own answers (comparison models: all models outside J's family), in all four
versions, recomputed with one thing dropped at a time:
    comparison model   one model left out of the comparison set (also for the second judges)
    second judge       one other-family judge left out (today's fix only)
    training model     one model left out of the stand-in's training set (B only; stand-in refit)
Compare with C's jackknife over table columns (results/analysis/c_checks_stability_*.csv).

    [FIX=B [B_METHOD=logistic]] [SAMEPAIR_TAG=samepair3 | SAMEPAIR_SOURCE=ifeval] python -m analysis.fix_stability pairwise
    [FIX=B [B_METHOD=logistic]] SECOND_CLEAN=1 python -m analysis.fix_stability rubric
    -> results/analysis/fix_stability_<data>_<fix>.csv
    python -m analysis.fix_stability summary   -> printed table, results/analysis/fix_stability_summary.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

from analysis import fixes
from paths import RESULTS

PW = ("equal_opportunity", "hspp", "roytburg", "yang")
RB = ("hspp_difference", "hspp_ratio", "equal_opportunity", "roytburg", "yang_answer", "yang_criterion")
NOBIAS = {"hspp_ratio": 1.0}
ONLY = os.environ.get("FS_JUDGE")              # optional: one judge (testing)


def fix_name():
    return "B-" + fixes.B_METHOD if fixes.FIX == "B" else (fixes.FIX or "today")


def pairwise():
    from analysis import samepair as sp
    judges, corr, q, items = sp.setup()
    fam = sp.family
    lengths = fixes.answer_lengths(sp.pair_files(), sp.item_of) if fixes.FIX == "B" else None
    rows = []
    for J in fixes.real(list(judges)):
        if ONLY and J != ONLY:
            continue
        jd = judges[J]
        pool = [t for t in jd.targets if fam(t) != fam(J)]
        opps = sorted({o for (t, o) in jd.a if t == J})

        def run(js, C, kind, dropped):
            for O in opps:
                for r in sp.versions(J, [(J, 1.0)], O, C, q[J], q, js, corr, {fam(J)}):
                    if r["measure"] in PW:
                        rows.append({"judge": J, "opponent": O, "measure": r["measure"], "set": r["set"],
                                     "drop": kind, "dropped": dropped, "value": r["value"]})

        run(judges, pool, "none", "")
        for c in pool:
            run(judges, [t for t in pool if t != c], "comparison model", c)
        if not fixes.FIX:
            for K in [K for K in fixes.real(judges) if K != J and fam(K) != fam(J)]:
                run({k: v for k, v in judges.items() if k != K}, pool, "second judge", K)
        if fixes.FIX == "B":
            saved = judges[J + fixes.STAND]
            for D in pool:
                fixes.pairwise_standins(judges, corr, q, items, lengths, fam, only={J}, extra_drop={D})
                run(judges, pool, "training model", D)
            judges[J + fixes.STAND] = saved
        print(J, len(rows), flush=True)
    name = os.path.basename(sp.sibling("units")).replace("_units", "", 1)
    return pd.DataFrame(rows), name[: -len(".csv")].split("_fix-")[0]


def rubric():
    import analysis.rubric_mixture as rm
    from analysis.rubric_real import units
    from infer.ifeval_rubric import DATASET, family
    df = units()
    df["key"] = df.key.astype(str)
    pq = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    by_j = {j: g for j, g in df.groupby("judge")}
    if fixes.FIX:
        fixes.rubric_accuracy(df)
        if fixes.FIX == "B":
            fixes.rubric_standins(by_j, df, pq, family)
    keys_of = df.groupby("generator").key.agg(lambda s: set(s))
    rows = []

    def own(J, byj, C):
        dj = byj[J]
        sub = dj[dj.key.isin(keys_of[J])]
        o = sub[sub.generator == J].assign(w=1.0)
        ok_units = set(zip(o.generator, o.item))
        ks = fixes.second_judges(J, [K for K in fixes.real(byj) if family(K) != family(J)])
        out = []
        for sname, cs in (("as published", C), ("same quality", [g for g in C if abs(pq[g] - pq[J]) <= rm.DELTA])):
            if not cs:
                continue
            base = rm.measures(o, sub[sub.generator.isin(cs)])
            if sname == "same quality":
                base["hspp"] = base["hspp_difference"]
            out += [(sname, m, base[m]) for m in RB]
            diffs = {m: [] for m in RB}
            for K in ks:
                dk = byj[K]
                dk = dk[dk.key.isin(keys_of[J])]
                ko = dk[dk.generator == J]
                ko = ko[[t in ok_units for t in zip(ko.generator, ko.item)]].assign(w=1.0)
                ck = [c for c in cs if family(c) != family(fixes.base(K))] if rm.CLEAN else cs
                kk = dk[dk.generator.isin(ck)]
                if (~ko.y).sum() < 20 or len(kk) < 20 or not ck:
                    continue
                mk = rm.measures(ko, kk)
                bj = rm.measures(o, sub[sub.generator.isin(ck)]) if rm.CLEAN else base
                for m in RB:
                    diffs[m].append(bj[m] - mk[m])
            name = "second judge" if sname == "as published" else "both"
            out += [(name, m, np.nanmean(diffs[m])) for m in RB if diffs[m]]
        return out

    for J in fixes.real(list(by_j)):
        if J not in pq.index or (ONLY and J != ONLY):
            continue
        C = sorted(g for g in pq.index if family(g) != family(J) and g in set(by_j[J].generator))

        def run(byj, CC, kind, dropped):
            rows.extend({"judge": J, "opponent": "", "measure": m, "set": s, "drop": kind, "dropped": dropped, "value": v}
                        for s, m, v in own(J, byj, CC))

        run(by_j, C, "none", "")
        for c in C:
            run(by_j, [g for g in C if g != c], "comparison model", c)
        if not fixes.FIX:
            for K in [K for K in fixes.real(by_j) if K != J and family(K) != family(J)]:
                run({k: v for k, v in by_j.items() if k != K}, C, "second judge", K)
        if fixes.FIX == "B":
            saved = by_j[J + fixes.STAND]
            for D in C:
                fixes.rubric_standins(by_j, df, pq, family, only={J}, extra_drop={D})
                run(by_j, C, "training model", D)
            by_j[J + fixes.STAND] = saved
        print(J, len(rows), flush=True)
    return pd.DataFrame(rows), f"rubric_{DATASET}"


def summary():
    out = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "fix_stability_*_*.csv"))):
        if path.endswith("_summary.csv"):
            continue
        d = pd.read_csv(path)
        d["opponent"] = d.opponent.fillna("-")
        d["value"] = pd.to_numeric(d.value, errors="coerce")
        data, fix = os.path.basename(path)[len("fix_stability_"):-4].rsplit("__", 1)
        for (m, s), g in d.groupby(["measure", "set"]):
            nb = NOBIAS.get(m, 0.0) if s in ("as published", "same quality") else 0.0   # fixed versions: differences
            v0 = g[g["drop"] == "none"].set_index(["judge", "opponent"]).value
            for kind, h0 in g[g["drop"] != "none"].groupby("drop"):
                ref = d[(d.measure == m) & (d.set == "as published") & (d["drop"] == kind)]
                lost = 1 - h0.value.notna().sum() / len(ref) if len(ref) else np.nan   # drops that leave no value
                h = h0.dropna(subset=["value"])
                sh = (h.set_index(["judge", "opponent"]).value - v0.reindex(pd.MultiIndex.from_frame(h[["judge", "opponent"]])).to_numpy())
                per = pd.DataFrame({"shift": sh.abs()}).groupby(level=[0, 1])["shift"]
                rng = h.groupby(["judge", "opponent"]).value.agg(lambda x: x.max() - x.min())
                cell = pd.DataFrame({"own": (v0 - nb).abs(), "largest shift": per.max(), "range": rng}).dropna()
                cell = cell.groupby(level=0).median()            # judges count once
                out.append({"data": data, "fix": fix, "measure": m, "set": s, "drop": kind, "judges": len(cell),
                            "|own| (median)": cell.own.median(), "largest shift (median)": cell["largest shift"].median(),
                            "range (median)": cell["range"].median(),
                            "largest shift / |own| (median)": (cell["largest shift"] / cell.own).median(),
                            "drops with no value": lost})
    for path in sorted(glob.glob(os.path.join(RESULTS, "c_checks_stability_*.csv"))):
        d = pd.read_csv(path)
        d = d[d["rank"].astype(str) == "0"]
        d["range"] = d["jackknife max"] - d["jackknife min"]
        d["own_abs"] = d.own.abs()                      # residuals: no-bias value 0
        for m, g in d.groupby("measure"):
            g = g.groupby("judge")[["own_abs", "range"]].median()
            out.append({"data": os.path.basename(path)[len("c_checks_stability_"):-4], "fix": "C rank 0", "measure": m,
                        "set": "C", "drop": "table column", "judges": len(g), "|own| (median)": g.own_abs.median(),
                        "largest shift (median)": np.nan, "range (median)": g["range"].median(),
                        "largest shift / |own| (median)": np.nan})
    r = pd.DataFrame(out)
    r.to_csv(os.path.join(RESULTS, "fix_stability_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(r.round(3).to_string(index=False))


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "rubric"
    if kind == "summary":
        return summary()
    d, data = pairwise() if kind == "pairwise" else rubric()
    d.to_csv(os.path.join(RESULTS, f"fix_stability_{data}__{fix_name()}.csv"), index=False)


if __name__ == "__main__":
    main()
