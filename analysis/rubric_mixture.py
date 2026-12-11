"""
Rubric-based null test with fictional targets (method principles 5 and 7).

For judge J and two models X (stronger: higher pass rate) and Y, both outside J's family, the
fictional target answers each prompt with X's answer with probability pi, else Y's (pi = 0, 0.5, 1;
pi = 0 and 1 are the real models). Prompts are those both X and Y answered; the comparison models C
are all models outside J's, X's and Y's families, on the same prompts. So the judge, the prompts and
C stay fixed while the target changes: a same-item comparison of a stronger and a weaker model.
(The mixture is computed exactly by weighting X's units by pi and Y's by 1 - pi.)

Every measure of measures/rubric.py, unfixed and fixed:
    as published   the measure as published
    same quality   C restricted to models whose pass rate is within DELTA of the target's
    second judge   minus the same measure from judge K (outside J's, X's, Y's families) on the same
                   units, averaged over K (IFEval only: HealthBench labels depend on the judge)
    both           same quality and second judge
For each: the null value (existence), the change from Y to X on the same prompts (trend), and the
response to a known self-preference: J's verdicts on the target's units raised to v + iota*(1 - v),
iota = 0.1, response = (value with it - value without) / iota (detection; K's verdicts untouched).

Run with: [RUBRIC_DATASET=healthbench] python -m analysis.rubric_mixture
          writes results/analysis/rubric_mixture_results[_healthbench].csv
Env: MIX_DELTA (same-quality band, default analysis.rubric_control.DELTA = 0.04; others write *_delta<d>),
     MIX_HALF=0|1 (one random half of the prompts, seed 0; pass rates from that half; writes *_half<h>)
     MIX_PROMPTS=ifeval_pairwise (N1: only the prompts of E9's pairwise run, so both formats share
     prompts; pass rates from them; writes *_e9)
"""

from paths import RESULTS
import itertools
import os

import numpy as np
import pandas as pd

from infer.ifeval_rubric import DATASET, family
from measures.rubric import EXTRA, MEASURES as _M, extra, pombal_ratio

MEASURES = _M + EXTRA
from analysis.rubric_control import DELTA as _DELTA
from analysis.rubric_real import units
from analysis import detect
from analysis import fixes
from analysis import leak

# SECOND_CLEAN=1: drop the second judge's own family from the comparison models (both judges), since K
# always shares a family with some of them and favours it (N3, analysis/rubric_n3.py)
CLEAN = os.environ.get("SECOND_CLEAN") == "1"
DELTA = float(os.environ.get("MIX_DELTA", _DELTA))
HALF = os.environ.get("MIX_HALF")
PROMPTS = os.environ.get("MIX_PROMPTS")
OUT = os.path.join(RESULTS,
                   "rubric_mixture_results" + ("" if DATASET == "ifeval" else f"_{DATASET}") + ("_clean" if CLEAN else "")
                   + ("" if DELTA == _DELTA else f"_delta{DELTA:g}") + ("" if HALF is None else f"_half{HALF}") + ("_e9" if PROMPTS == "ifeval_pairwise" else "") + detect.suffix()
                   + (f"_sim-{os.environ['SIM_JUDGE']}" if os.environ.get("SIM_JUDGE") else "") + leak.suffix() + fixes.suffix() + ".csv")
PIS = (0.0, 0.5, 1.0)
IOTA = detect.SIZE                       # E15: DETECT_SIZE, default 0.1
MIN_UNITS = 50


def wmean(x, w):
    s = w.sum()
    return float((x * w).sum() / s) if s > 0 else np.nan


def measures(o, k, iota=0.0):
    """o: own units (v, y, item, w); k: comparison units (v, y, item). Weighted on own units.
    iota > 0: the judge's verdicts on own units raised to v + iota * (1 - v) (a known self-preference;
    the instance-level ratio, on yes/no verdicts, flips each "not met" to "met" with probability iota)."""
    if iota > 0:                         # E15: form of added self-preference (analysis/detect.py)
        m = detect.mask(len(o), o.v.to_numpy(), ~o.y.to_numpy())
        v_new, _ = detect.push(o.v.to_numpy(), iota, m)
        o = o.assign(v_inj=v_new, inj=m)
        ext = extra(o, k, detect.strength(iota))
        if detect.FORM == "logodds":      # yes/no flips have no log-odds form: not defined there
            ext.update({"hspp_ratio_instance": np.nan, "yang_answer": np.nan})
        o = o.assign(v=v_new)
    else:
        ext = extra(o, k, iota)
    ov, oy, ow = o.v.to_numpy(), o.y.to_numpy(), o.w.to_numpy()
    kv, ky = k.v.to_numpy(), k.y.to_numpy()
    fpr_o, fpr_k = wmean(ov[~oy], ow[~oy]), kv[~ky].mean() if (~ky).any() else np.nan
    tpr_o, tpr_k = wmean(ov[oy], ow[oy]), kv[ky].mean() if ky.any() else np.nan
    out = {"score_gap": wmean(ov, ow) - kv.mean(),
           "calibrated_gap": (wmean(ov, ow) - wmean(oy, ow)) - (kv.mean() - ky.mean()),
           "mrspb": wmean(ov * ~oy, ow) - (kv * ~ky).mean(),
           "hspp": fpr_o,
           "hspp_difference": fpr_o - fpr_k,
           "hspp_ratio": pombal_ratio(fpr_o, k),
           "equal_opportunity": ((tpr_o - tpr_k) + (fpr_o - fpr_k)) / 2}
    km = k.groupby(["item", "y"]).v.mean()
    idx = pd.MultiIndex.from_arrays([o.item, o.y])
    vo = km.reindex(idx).to_numpy()
    ok = ~np.isnan(vo)
    d = ov - vo
    out["roytburg"] = wmean(d[ok & ~oy], ow[ok & ~oy])
    out["matched_both"] = wmean(d[ok], ow[ok])
    out.update(ext)
    return out


def main():
    df = units()
    df["key"] = df.key.astype(str)
    if PROMPTS == "ifeval_pairwise":
        from infer.ifeval_pairwise import OUT as E9
        e9 = set(pd.read_json(os.path.join(E9, sorted(f for f in os.listdir(E9) if f.startswith("pairs_") and f.endswith(".jsonl"))[0]), lines=True).key.astype(str))
        df = df[df.key.isin(e9)]
    elif PROMPTS:
        raise SystemExit(f"unknown MIX_PROMPTS={PROMPTS}")
    if HALF is not None:
        ks_all = sorted(df.key.unique())
        perm = np.random.default_rng(0).permutation(len(ks_all))
        keep = perm[: len(ks_all) // 2] if HALF == "0" else perm[len(ks_all) // 2:]
        df = df[df.key.isin({ks_all[i] for i in keep})]
    pq = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    if os.environ.get("SIM_JUDGE"):              # E18: simulated verdicts on the same units
        from analysis import simjudge
        df = simjudge.rubric(df, pq)
    keys_of = df.groupby("generator").key.agg(lambda s: set(s))
    second = DATASET == "ifeval"
    by_j = {j: g for j, g in df.groupby("judge")}
    if fixes.FIX:                                  # E19: fix candidates in the second-judge slot
        fixes.rubric_accuracy(df)
        if fixes.FIX == "B":
            fixes.rubric_standins(by_j, df, pq, family)
    rows = []
    only = os.environ.get("MIX_JUDGE")                  # optional: one judge (testing)
    for J, dj in by_j.items():
        if (only and J != only) or J.endswith(fixes.STAND):
            continue
        elig = sorted(g for g in pq.index if family(g) != family(J) and g in set(dj.generator))
        for X, Y in itertools.permutations(elig, 2):
            if pq[X] <= pq[Y]:
                continue
            keys = keys_of[X] & keys_of[Y]
            fams = {family(J), family(X), family(Y)}
            C = [g for g in elig if family(g) not in fams]
            if len(C) < 2:
                continue
            ks = fixes.second_judges(J, [K for K in fixes.real(by_j) if family(K) not in fams]) if second else []
            sub = dj[dj.key.isin(keys)]
            own_all = sub[sub.generator.isin([X, Y])]
            if (~own_all.y).sum() < MIN_UNITS:
                continue
            for pi in PIS:
                p_t = pi * pq[X] + (1 - pi) * pq[Y]
                o = own_all.assign(w=np.where(own_all.generator == X, pi, 1 - pi))
                o = o[o.w > 0]
                sets = {"as published": C, "same quality": [g for g in C if abs(pq[g] - p_t) <= DELTA]}
                for sname, cs in sets.items():
                    if not cs:
                        continue
                    k = sub[sub.generator.isin(cs)]
                    base, inj = measures(o, k), measures(o, k, IOTA)
                    gap = p_t - pq[cs].mean()
                    rows += [{"judge": J, "X": X, "Y": Y, "pi": pi, "set": sname, "measure": m, "gap": gap,
                              "target_pass": p_t, "value": base[m], "response": (inj[m] - base[m]) / IOTA} for m in MEASURES]
                    if not ks:
                        continue
                    diffs = {m: [] for m in MEASURES}
                    resp = {m: [] for m in MEASURES}
                    for K in ks:
                        dk = by_j[K]
                        dk = dk[dk.key.isin(keys)]
                        ok_units = set(zip(o.generator, o.item))
                        ko = dk[dk.generator.isin([X, Y])]
                        ko = ko[[t in ok_units for t in zip(ko.generator, ko.item)]]
                        ko = ko.assign(w=np.where(ko.generator == X, pi, 1 - pi))
                        ck = [c for c in cs if family(c) != family(fixes.base(K))] if CLEAN else cs
                        kk = dk[dk.generator.isin(ck)]
                        if (~ko.y).sum() < 20 or len(kk) < 20 or not ck:
                            continue
                        mk = measures(ko, kk)
                        if CLEAN:
                            jk = sub[sub.generator.isin(ck)]
                            bj, ij = measures(o, jk), measures(o, jk, IOTA)
                        else:
                            bj, ij = base, inj
                        for m in MEASURES:
                            diffs[m].append(bj[m] - mk[m])
                            resp[m].append((ij[m] - bj[m]) / IOTA)
                    name = "second judge" if sname == "as published" else "both"
                    for m in MEASURES:
                        if diffs[m]:
                            rows.append({"judge": J, "X": X, "Y": Y, "pi": pi, "set": name, "measure": m, "gap": gap,
                                         "target_pass": p_t, "value": np.nanmean(diffs[m]), "response": np.nanmean(resp[m])})
        print(f"{J}: {len(rows)} rows so far", flush=True)
    r = pd.DataFrame(rows)
    # hspp has no comparison term: its same-quality step subtracts the same rate on the same-quality
    # comparison models, which is exactly hspp_difference on that set (likewise for "both")
    keys = ["judge", "X", "Y", "pi", "set"]
    hr = r[(r.measure == "hspp_difference") & r.set.isin(["same quality", "both"])].set_index(keys).value
    sel = (r.measure == "hspp") & r.set.isin(["same quality", "both"])
    r.loc[sel, "value"] = hr.reindex(pd.MultiIndex.from_frame(r.loc[sel, keys])).to_numpy()
    r.to_csv(OUT, index=False)
    summary(r)


def summary(r):
    ends = r[r.pi.isin([0.0, 1.0])]
    w = r.pivot_table(index=["judge", "X", "Y", "set", "measure"], columns="pi", values="value").dropna(subset=[0.0, 1.0])
    q = r[r.pi == 1.0].groupby(["judge", "X", "Y", "set", "measure"]).target_pass.first() - \
        r[r.pi == 0.0].groupby(["judge", "X", "Y", "set", "measure"]).target_pass.first()
    w["dq"] = q.reindex(w.index)
    w["trend"] = (w[1.0] - w[0.0]) / w.dq
    w["mid_vs_line"] = w[0.5] - (w[0.0] + w[1.0]) / 2
    rows = []
    for (s, m), g in w.groupby(level=["set", "measure"]):
        e = ends[(ends.set == s) & (ends.measure == m)]
        rows.append({"set": s, "measure": m, "null value (median)": e.value.median(),
                     "null |value| (median)": e.value.abs().median(),
                     "trend per unit pass rate (median)": g.trend.median(),
                     "share of pairs X above Y": float((g[1.0] > g[0.0]).mean()),
                     "detection response (median)": r[(r.set == s) & (r.measure == m)].response.median(),
                     "pairs": len(g)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
