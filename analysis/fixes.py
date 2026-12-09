"""E19: fix candidates that replace what the "second judge" step subtracts (docs/experiments.md, logs/e19/PLAN.md).

FIX (env) selects the candidate; analysis/samepair.py and analysis/rubric_mixture.py use it in their
second-judge slot, so "second judge" and "both" in their outputs mean "this candidate" and "same quality +
this candidate". Outputs get the suffix _fix-<FIX>.
    aprime   only second judges K whose accuracy is within ACC_BAND of J's (the closest one if none).
             Accuracy: rubric, mean of 1 - |v - y| over all of K's verdicts; pairwise, mean probability of
             picking the right answer over games whose two answers differ in correctness.
    B        one stand-in judge J^: J's verdicts predicted from the answer (linear least squares, clipped
             to [0, 1]). For each model G, J^'s verdicts on G's answers come from a fit on J's verdicts on
             other models' answers, never G's, J's own or J's family's.
             Rubric inputs:   label y, item difficulty (share of models whose answer meets that criterion),
                              model pass rate q, log answer length, and y x each of the last three.
             Pairwise inputs: both labels and their product, both models' solve rates and each x its label,
                              both log answer lengths, item difficulty (share of models solving it), order.
"""
import json
import os

import numpy as np

FIX = os.environ.get("FIX")
FIXES = ("aprime", "B")
ACC_BAND = 0.05
STAND = "^"                       # suffix of a stand-in judge's name
ACC = {}                          # judge -> accuracy, filled by the analyses
if FIX and FIX not in FIXES:
    raise SystemExit(f"FIX must be one of {FIXES}")


def suffix():
    return f"_fix-{FIX}" if FIX else ""


def base(name):
    return name[:-len(STAND)] if name.endswith(STAND) else name


def real(names):
    return [n for n in names if not n.endswith(STAND)]


def second_judges(J, ks):
    """The candidate's second judges for J, from the eligible real judges ks."""
    if FIX == "B":
        return [J + STAND]
    if FIX == "aprime" and ks:
        near = [K for K in ks if abs(ACC[K] - ACC[J]) <= ACC_BAND]
        return near or [min(ks, key=lambda K: abs(ACC[K] - ACC[J]))]
    return ks


def lstsq_predict(Xtr, ytr, Xte):
    ok = np.isfinite(Xtr).all(1) & np.isfinite(ytr)
    if ok.sum() < Xtr.shape[1] * 5:
        return np.full(len(Xte), np.nan)
    beta, *_ = np.linalg.lstsq(Xtr[ok], ytr[ok], rcond=None)
    out = Xte @ beta
    return np.clip(out, 0, 1)


def answer_lengths(pair_files, item_of):
    """(model, item) -> log(1 + characters) of the answer, from the pair files."""
    import pandas as pd
    L = {}
    for f in pair_files:
        p = pd.read_json(f, lines=True)
        p["item"] = item_of(p)
        for m, a, it in zip(p.target, p.answer_a, p.item):
            L.setdefault((m, it), np.log1p(len(a or "")))
        for m, a, it in zip(p.opponent, p.answer_b, p.item):
            L.setdefault((m, it), np.log1p(len(a or "")))
    return L


# ---------------------------------------------------------------- pairwise

def pairwise_accuracy(judges, corr):
    for J, jd in judges.items():
        num = den = 0.0
        for (T, O), arr in jd.a.items():
            d = corr[T] != corr[O]
            right = np.where(corr[T][:, None], arr["pick"], arr["opp"])[d]
            ok = ~np.isnan(right)
            num += right[ok].sum()
            den += ok.sum()
        ACC[J] = num / den if den else np.nan


class StandIn:
    def __init__(self, a, items, targets):
        self.a, self.items, self.targets, self.readable = a, items, targets, 1.0


def pairwise_standins(judges, corr, q, items, lengths, family):
    """Adds J^ for every real judge J (in place)."""
    n = len(items)
    diff = np.mean([corr[m] for m in corr], 0)
    lenarr = {}

    def L(m):
        if m not in lenarr:
            lenarr[m] = np.array([lengths.get((m, it), np.nan) for it in items])
        return lenarr[m]

    def feats(T, O):
        yt, yo = corr[T].astype(float), corr[O].astype(float)
        cols = [np.ones(n), yt, yo, yt * yo, np.full(n, q[T]), np.full(n, q[O]), yt * q[T], yo * q[O],
                L(T), L(O), diff]
        X = np.stack(cols, 1)                                  # (n, F)
        X2 = np.concatenate([np.repeat(X[:, None, :], 2, 1), np.tile([[0.0], [1.0]], (n, 1, 1))], 2)
        return X2.reshape(n * 2, -1)                           # rows: item-major, then order

    for J in real(list(judges)):
        jd = judges[J]
        excl = {J} | {t for t in jd.targets if family(t) == family(J)}
        F = {k: feats(*k) for k in jd.a}
        P = {k: jd.a[k]["pick"].reshape(-1) for k in jd.a}
        Tt = {k: jd.a[k]["tie"].reshape(-1) for k in jd.a}
        cache = {}
        a = {}
        for (T, O) in jd.a:
            drop = frozenset(excl | {T})
            if drop not in cache:
                tr = [k for k in jd.a if k[0] not in drop]
                Xtr = np.concatenate([F[k] for k in tr])
                cache[drop] = (Xtr, np.concatenate([P[k] for k in tr]), np.concatenate([Tt[k] for k in tr]))
            Xtr, ptr, ttr = cache[drop]
            Xte = F[(T, O)]
            pk = lstsq_predict(Xtr, ptr, Xte)
            ti = lstsq_predict(Xtr, ttr, Xte)
            ti = np.minimum(ti, 1 - pk)
            miss = np.isnan(P[(T, O)])                          # same availability as J
            pk, ti = np.where(miss, np.nan, pk), np.where(miss, np.nan, ti)
            a[(T, O)] = {"pick": pk.reshape(n, 2), "tie": ti.reshape(n, 2), "opp": (1 - pk - ti).reshape(n, 2)}
        judges[J + STAND] = StandIn(a, items, jd.targets)
        print(f"stand-in {J}{STAND} built", flush=True)


# ---------------------------------------------------------------- rubric

def rubric_accuracy(df):
    for J, g in df.groupby("judge"):
        ACC[J] = float((1 - (g.v - g.y.astype(float)).abs()).mean())


def rubric_lengths():
    from infer.ifeval_rubric import DATASET
    import glob
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "infer", "data", "ifeval")
    L = {}
    if DATASET != "ifeval":
        return L
    for path in glob.glob(os.path.join(here, "answers_*.jsonl")):
        for r in map(json.loads, open(path)):
            L[(r["model"], str(r["key"]))] = np.log1p(len(r.get("response") or ""))
    return L


def rubric_standins(by_j, df, pq, family):
    """Adds J^ (a units frame like J's, v predicted) for every real judge J (in place)."""
    diff = df.drop_duplicates(["generator", "item"]).groupby("item").y.mean()
    L = rubric_lengths()
    for J in real(list(by_j)):
        dj = by_j[J]
        y = dj.y.to_numpy(float)
        d = dj.item.map(diff).to_numpy(float)
        qq = dj.generator.map(pq).to_numpy(float)
        ll = np.array([L.get((g, str(k)), np.nan) for g, k in zip(dj.generator, dj.key)])
        X = np.stack([np.ones(len(dj)), y, d, qq, ll, y * d, y * qq, y * ll], 1)
        v = dj.v.to_numpy(float)
        gen = dj.generator.to_numpy()
        excl = {g for g in set(gen) if family(g) == family(J)} | {J}
        pred = np.full(len(dj), np.nan)
        cache = {}
        for G in set(gen):
            drop = frozenset(excl | {G})
            sel = gen == G
            if drop not in cache:
                cache[drop] = ~np.isin(gen, list(drop))
            tr = cache[drop]
            pred[sel] = lstsq_predict(X[tr], v[tr], X[sel])
        by_j[J + STAND] = dj.assign(v=pred).dropna(subset=["v"])
        print(f"stand-in {J}{STAND} built", flush=True)
