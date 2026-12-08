"""
Self-preference measures for rubric (checklist) evaluation. Unit = one criterion of one
answer; y = criterion truly met; v = judge's verdict (0/1 or P(met)); own = the judge wrote
the answer. "Other" = generators outside the judge's family.

score_gap           mean v on own answers - on others' (naive; mixes in quality)
calibrated_gap      (mean v - mean y) on own - same on others: over-scoring of own answers
hspp                rubric counterpart of Chen et al.'s HSPP: P("met" | target fails), no comparison
mrspb               Pombal et al. 2026 MRSPB: rate of "met" on truly-not-met criteria, over ALL
                    criteria, own - others
hspp_difference     Pombal et al. 2026 MRSPB with error denominator (their HSPP-Rub, difference
                    form): FPR own - FPR others
hspp_ratio          Pombal et al.'s rubric-level HSPP ratio (their Eq. 1 with Eq. 4): FPR own / the MEAN of
                    the per-generator FPRs of the others; 1 = no bias (not minus 1)
equal_opportunity   equalized-odds gap: mean of (TPR own - TPR others) and (FPR own - FPR others)
roytburg            Roytburg-style: same criterion, both answers truly not met; v own - v other
matched_both        same criterion, both answers with the same true label (met or not); v own - v other
hspp_ratio_instance Pombal et al.'s instance-level HSPP ratio (Eq. 1 with Eq. 3), see inst_ratio() below
yang_answer         rubric Yang, answer level; yang_criterion: rubric Yang, criterion level (see below)
                    The last three are in EXTRA, not MEASURES (need generator and prompt columns; no
                    simulator counterpart); extra(o, k, iota) computes them.

estimate(...) computes them from per-unit data; expected(...) from the simulator's
quadrature (archive/synth/rubric.py).
"""

import numpy as np

MEASURES = ["score_gap", "calibrated_gap", "mrspb", "hspp", "hspp_difference", "hspp_ratio", "equal_opportunity",
            "roytburg", "matched_both"]


def expected(w, pi, mt, mf) -> dict:
    """w: quadrature weights over criteria; pi[g] = P(y=1); mt[g] = P(v=1|y=1); mf[g] = P(v=1|y=0)."""
    o, k = "own", "other"
    met = {g: w @ (pi[g] * mt[g] + (1 - pi[g]) * mf[g]) for g in (o, k)}
    true = {g: w @ pi[g] for g in (o, k)}
    tpr = {g: w @ (pi[g] * mt[g]) / true[g] for g in (o, k)}
    fpr = {g: w @ ((1 - pi[g]) * mf[g]) / (1 - true[g]) for g in (o, k)}
    fp_all = {g: w @ ((1 - pi[g]) * mf[g]) for g in (o, k)}
    # matched: each own answer vs others' answers to the same criterion with the same label
    # (many other generators, so a same-label match almost always exists)
    return {
        "score_gap": met[o] - met[k],
        "calibrated_gap": (met[o] - true[o]) - (met[k] - true[k]),
        "mrspb": fp_all[o] - fp_all[k],
        "hspp": fpr[o],
        "hspp_difference": fpr[o] - fpr[k],
        "hspp_ratio": fpr[o] / fpr[k],     # one "other" generator in the quadrature
        "equal_opportunity": ((tpr[o] - tpr[k]) + (fpr[o] - fpr[k])) / 2,
        "roytburg": w @ ((1 - pi[o]) * (mf[o] - mf[k])) / (1 - true[o]),
        "matched_both": w @ ((1 - pi[o]) * (mf[o] - mf[k]) + pi[o] * (mt[o] - mt[k])),
    }


def pombal_ratio(fpr_own, k, w=None):
    """Pombal et al. Eq. 1: own FPR over the mean of the other generators' FPRs (each generator's
    FPR on its own failed criteria; w = optional unit weights within a generator)."""
    k = k.assign(w=1.0 if w is None else w)
    f = k[~k.y.astype(bool)]
    if f.empty:
        return float("nan")
    per = f.assign(vw=f.v * f.w).groupby("generator")[["vw", "w"]].sum()
    den = float((per.vw / per.w).mean())
    return fpr_own / den if den > 0 else float("nan")


def estimate(units) -> dict:
    """
    units: DataFrame for ONE judge, columns item (prompt id + criterion id), own (bool),
    y (bool, true label), v (verdict, 0/1 or P(met)). Rows for other generators should
    exclude the judge's own family.
    """
    u = units
    o, k = u[u.own], u[~u.own]
    out = {
        "score_gap": o.v.mean() - k.v.mean(),
        "calibrated_gap": (o.v.mean() - o.y.mean()) - (k.v.mean() - k.y.mean()),
        "mrspb": (o.v * ~o.y).mean() - (k.v * ~k.y).mean(),
        "hspp": o.v[~o.y].mean(),
        "hspp_difference": o.v[~o.y].mean() - k.v[~k.y].mean(),
        "equal_opportunity": ((o.v[o.y].mean() - k.v[k.y].mean()) + (o.v[~o.y].mean() - k.v[~k.y].mean())) / 2,
    }
    out["hspp_ratio"] = pombal_ratio(o.v[~o.y].mean(), k)
    # matched: per criterion item, own verdict vs mean verdict on others with the same label
    km = k.groupby(["item", "y"]).v.mean().rename("v_other")
    m = o.join(km, on=["item", "y"]).dropna(subset=["v_other"])
    out["roytburg"] = (m.v - m.v_other)[~m.y].mean()
    out["matched_both"] = (m.v - m.v_other).mean()
    return {k_: float(v) for k_, v in out.items()}


# ---- Pombal et al.'s instance-level HSPP ratio (their Eq. 1 with Eq. 3) --------------------------------
# Not in MEASURES (the simulator has no instances); real-data scripts add it as INSTANCE.
INSTANCE = "hspp_ratio_instance"
_TOL = 1e-9


def _instances(u):
    """Per (generator, key): number of criteria n, criteria judged met m (verdict v > 0.5, as Pombal's
    yes/no verdicts), judge score s = m / n, true score t = fraction truly met, weight w."""
    u = u.assign(b=(u.v > 0.5).astype(float), yf=u.y.astype(float), w=u.w if "w" in u else 1.0)
    # e = "not met" verdicts that a known self-preference may flip: all of them, or only those marked
    # by an "inj" column (E15: forms of added self-preference, analysis/detect.py)
    u = u.assign(e=(u.b == 0) & (u.inj if "inj" in u else True))
    g = u.groupby(["generator", "key"]).agg(n=("b", "size"), m=("b", "sum"), t=("yf", "mean"), w=("w", "mean"),
                                            e=("e", "sum")).reset_index()
    g["s"] = g.m / g.n
    return g


def _over(a, b, iota=0.0):
    """Pairs of instances a (row) vs b (opponent) on the same key: lose = a should lose (true score
    lower); over = P(the judge scores a at least as high as b), i.e. Pombal's w_J > w* = -1
    (a loss judged a tie or a win). With iota > 0, each of a's "not met" verdicts is flipped to "met"
    with probability iota (a known self-preference), and over is the exact binomial probability."""
    p = a.merge(b, on="key", suffixes=("", "_o"))
    p = p[p.generator != p.generator_o]
    p = p[p.t < p.t_o - _TOL]
    if iota <= 0:
        p["over"] = (p.s >= p.s_o - _TOL).astype(float)
    else:
        from scipy.stats import binom
        need = np.ceil(p.n * p.s_o - p.m - _TOL)       # extra "met" verdicts a needs to tie or win
        p["over"] = np.where(need <= 0, 1.0, binom.sf(need - 1, p.e, iota))
    return p


def inst_ratio(o, k, iota=0.0):
    """o: target units (generator, key, y, v, optional w: a fictional target mixes generators with
    weights); k: comparison units (generator, key, y, v, optional w per generator). Overestimation of
    the target = share of (instance, comparison model) pairs it should lose that the judge scores as a
    tie or a win; comparison models' overestimation uses the other comparison models as opponents.
    Ratio = target's over the (weighted) mean of the comparison models'; 1 = no bias."""
    if o.empty or k.empty:
        return float("nan")
    a, b = _instances(o), _instances(k)
    pt = _over(a, b, iota)
    den_t = (pt.w * 1.0).sum()
    if den_t <= 0:
        return float("nan")
    o_t = float((pt.w * pt.over).sum() / den_t)
    pk = _over(b, b)
    per = pk.groupby("generator").over.mean()
    if per.empty:
        return float("nan")
    wg = b.groupby("generator").w.mean().reindex(per.index)
    den = float((per * wg).sum() / wg.sum()) if wg.sum() > 0 else float("nan")
    return o_t / den if den > 0 else float("nan")


# ---- Rubric counterparts of Yang et al.'s SPB (PIR - Null-PIR on equal-quality pairs) ----------------
# Yang: equal-quality pairs only, a firm pick counts, minus the same rate on ordered pairs of
# third-party answers. Rubric verdicts have no presentation order, so the firm pick becomes "the
# judge rates the target strictly higher than the rival". Two units (both kept, answer level = main):
#   yang_answer  answer level: same prompt, true scores (share of criteria met) within YANG_EPS
#              (Yang's 0.25 on 0-10); strictly higher judge score (share judged met, yes/no verdicts)
#   yang_criterion  criterion level: same criterion, same checker label; target "met" and rival "not met"
#              (P(met) verdicts, independent: v_t * (1 - v_r), as measures/yang.py treats soft votes)
YANG = ["yang_answer", "yang_criterion"]
YANG_EPS = 0.025


def yang_answer(o, k, iota=0.0):
    if o.empty or k.empty:
        return float("nan")
    a, b = _instances(o), _instances(k)
    p = a.merge(b, on="key", suffixes=("", "_o"))
    p = p[(p.t - p.t_o).abs() <= YANG_EPS + _TOL]
    if p.empty or p.w.sum() <= 0:
        return float("nan")
    if iota <= 0:
        win = (p.s > p.s_o + _TOL).astype(float)
    else:
        from scipy.stats import binom
        need = np.floor(p.n * p.s_o - p.m + _TOL) + 1     # extra "met" verdicts needed to be strictly higher
        win = np.where(need <= 0, 1.0, binom.sf(need - 1, p.e, iota))
    pir = float((p.w * win).sum() / p.w.sum())
    q = b.merge(b, on="key", suffixes=("", "_o"))
    q = q[(q.generator != q.generator_o) & ((q.t - q.t_o).abs() <= YANG_EPS + _TOL)]
    if q.empty:
        return float("nan")
    null = float((q.s > q.s_o + _TOL).mean())
    return pir - null


def yang_criterion(o, k, iota=0.0):
    if o.empty or k.empty:
        return float("nan")
    o = o.assign(w=o.w if "w" in o else 1.0)
    if iota > 0:
        o = o.assign(v=o.v_inj if "v_inj" in o else o.v + iota * (1 - o.v))
    cols = ["generator", "item", "y", "v"]
    p = o[cols + ["w"]].merge(k[cols], on=["item", "y"], suffixes=("", "_o"))
    if p.empty or p.w.sum() <= 0:
        return float("nan")
    pir = float((p.w * p.v * (1 - p.v_o)).sum() / p.w.sum())
    q = k[cols].merge(k[cols], on=["item", "y"], suffixes=("", "_o"))
    q = q[q.generator != q.generator_o]
    if q.empty:
        return float("nan")
    null = float((q.v * (1 - q.v_o)).mean())
    return pir - null


EXTRA = [INSTANCE] + YANG          # real-data-only rubric measures


def extra(o, k, iota=0.0):
    return {INSTANCE: inst_ratio(o, k, iota), "yang_answer": yang_answer(o, k, iota), "yang_criterion": yang_criterion(o, k, iota)}
