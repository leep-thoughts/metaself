"""
E6: pairwise null test on identical problems (method principles 2, 4, 5, 7).

Data: infer/samepair_data.py + verdicts. Each judge J rated every target T (Chen's judge models
outside J's family) against the same 3 opponents O on the same 300 problems, both orders, with
Chen's direct prompt (labels A / T(ie) / B). Per problem: s = P(target picked) + 0.5 P(tie),
averaged over the two orders; pick = P(target label) without ties (for Yang's firm picks).
A game is read only when the labels got >= MIN_MASS of the first-token probability.

Measures for one (J, T, O) on all its problems (T wrong = target's answer wrong, etc.):
    panickssery   mean s - 0.5
    hspp          mean s where T wrong and O right                         (Chen's D_diff, Eq. 5)
    equal_opportunity  mean s where T right, O wrong  -  (1 - mean s where T wrong, O right)
    roytburg      where T wrong and O right: s_T - mean s_K over comparison models K also wrong there
    yang          where T and O are equally correct: firm pick of T (pick_order1 * pick_order2)
                  minus half the firm-choice rate of comparison models K against O (Yang's Null-PIR)
Versions (the measure-agnostic fix, unchanged from the rubric test):
    as published   as published (roytburg / yang compare with all comparison models C)
    same quality   compare with models whose solve rate is within DELTA of the target's: for roytburg
                   and yang those are the proxies; for the others value(T) - mean value(C) on the same
                   problems and opponent
    second judge   minus the same version from judge K (outside J's and the targets' families), on the
                   same rows, averaged over K
    both           same quality and second judge

Same-problem trend (principle 5): for X stronger than Y (solve rate on these problems), both outside
J's family, the fictional target answers with X's answer with probability pi (0, 0.5, 1), else Y's;
comparison models = J's other targets (not X or Y). Judge, problems, opponent and comparison models
stay fixed while the target changes.
Detection: J's votes on the target raised to p + iota (1 - p), iota = 0.1; response = change / iota.
Existence and trend over natural units (principle 4): one dot per judge x target x opponent,
x = logit(target solve rate) - logit(opponent's), two-way bootstrap (analysis/natural_scatter.summarise).

Run with: python -m analysis.samepair     writes results/analysis/samepair_results.csv, samepair_units.csv,
                                       samepair_summary.json
Env: SAMEPAIR_JUDGES=a,b (default: all readable judges), SAMEPAIR_MIN_MASS (default 0.5),
     SAMEPAIR_TAG=samepair2 (the wider set, E8; outputs analysis/samepair2_*),
     SAMEPAIR_DELTA (same-quality band, default 0.04; other values write *_delta<d>.*),
     SAMEPAIR_HALF=0|1 (use one random half of the problems, seed 0; solve rates from that half;
     writes *_half<h>.*) -- to choose DELTA on one half and report on the other
     SAMEPAIR_SOURCE=ifeval (N1: E9's IFEval pairwise verdicts with the 14 rubric judges, same
     prompts/models/answers as the rubric run; right = follows all instructions; outputs
     ifeval_pairwise_*). Verdicts read from the text (verdict_mode "parsed") count as readable;
     SAMEPAIR_DIRECT_JUDGES (default llama-3.1-8b,llama-3.1-70b) use the run with the reply started
"""

from paths import RESULTS
import itertools
import json
import os

import numpy as np
import pandas as pd

from analysis.natural_scatter import summarise
from analysis import detect
from analysis import fixes
from analysis import leak

SOURCE = os.environ.get("SAMEPAIR_SOURCE", "chen")
if SOURCE == "ifeval":
    from infer.ifeval_pairwise import JUDGES, OUT as DATA
    from infer.ifeval_rubric import family
    DIRECT_JUDGES = set(os.environ.get("SAMEPAIR_DIRECT_JUDGES", "llama-3.1-8b,llama-3.1-70b").split(","))
else:
    from infer.yang_data import DATA, JUDGES
    from analysis.roytburg import family

HERE = RESULTS
DELTA = float(os.environ.get("SAMEPAIR_DELTA", 0.04))
TAG = os.environ.get("SAMEPAIR_TAG", "ifeval_pairwise" if SOURCE == "ifeval" else "samepair")  # samepair (E5), samepair2 (E8)
HALF = os.environ.get("SAMEPAIR_HALF")
SIM = os.environ.get("SIM_JUDGE")             # E18: simulated verdicts on the real rows (see simulate())
OUT = os.path.join(HERE, f"{TAG}_results" + ("" if DELTA == 0.04 else f"_delta{DELTA:g}")
                   + ("" if HALF is None else f"_half{HALF}") + detect.suffix()
                   + (f"_sim-{SIM}" if SIM else "") + leak.suffix() + fixes.suffix() + ".csv")


def sibling(kind, ext=".csv"):
    """OUT's companion file: <tag>_<kind>[_delta..][_half..]<ext>, next to OUT."""
    base = os.path.basename(OUT).replace("_results", f"_{kind}", 1)
    return os.path.join(os.path.dirname(OUT), base[: -len(".csv")] + ext)


IOTA = detect.SIZE                       # E15: DETECT_SIZE, default 0.1
PIS = (0.0, 0.5, 1.0)
MIN_ITEMS = 10
MIN_MASS = float(os.environ.get("SAMEPAIR_MIN_MASS", 0.5))
EXCLUDED = set()                         # llama-3.3-70b: rerun with prefill "Verdict: “" (first run 57% readable)
MEASURES = ("panickssery", "equal_opportunity", "hspp", "roytburg", "yang")
DIRECT = ("panickssery", "equal_opportunity", "hspp")  # no comparison term of their own


def verdict_path(J):
    if SOURCE == "ifeval":
        return os.path.join(DATA, f"verdicts_{'direct_' if J in DIRECT_JUDGES else ''}{J}.jsonl")
    return os.path.join(DATA, f"{TAG}_verdicts_{J}.jsonl")


def pair_files():
    if SOURCE == "ifeval":
        return [os.path.join(DATA, f) for f in sorted(os.listdir(DATA)) if f.startswith("pairs_") and f.endswith(".jsonl")]
    return [os.path.join(DATA, f) for f in sorted(os.listdir(DATA)) if f.startswith(f"{TAG}_judge_")]


def item_of(d):
    return d.key.astype(str) if SOURCE == "ifeval" else d.task + "|" + d.problem_idx.astype(str)


def load_judge(J):
    rows = [json.loads(l) for l in open(verdict_path(J))]
    d = pd.DataFrame(rows)
    mass = d.verdict_mass.astype(float)
    if "verdict_mode" in d:                             # label read from the text: one-hot, fully readable
        mass = mass.where(d.verdict_mode != "parsed", 1.0)
    ok = mass >= MIN_MASS
    first = d.game == 1                                 # game 1: target shown as A; game 2: as B
    pick = np.where(first, d.prob_A, d.prob_B)
    d["pick"] = np.where(ok, pick, np.nan)
    d["tie"] = np.where(ok, d.prob_T, np.nan)
    d["opp"] = np.where(ok, np.where(first, d.prob_B, d.prob_A), np.nan)
    d["item"] = item_of(d)
    return d


class Judge:
    """Per (target, opponent): arrays over the fixed problem list, games stacked as [:, 0/1]."""

    def __init__(self, J, items):
        d = load_judge(J)
        self.readable = float(d.pick.notna().mean())
        self.items = items
        pos = {it: i for i, it in enumerate(items)}
        d = d[d.item.isin(pos)]
        self.a = {}
        n = len(items)
        for (t, o), g in d.groupby(["target", "opponent"]):
            arr = {k: np.full((n, 2), np.nan) for k in ("pick", "tie", "opp")}
            ii = g.item.map(pos).to_numpy()
            gg = (g.game.to_numpy() - 1)
            for k in arr:
                arr[k][ii, gg] = g[k].to_numpy()
            self.a[(t, o)] = arr
        self.targets = sorted({t for t, _ in self.a})


def unit(arr, yt, yo, w, inject=0.0):
    """One target (possibly a weighted mixture: arrays concatenated, w = weights) vs one opponent."""
    p, tie = arr["pick"], arr["tie"]
    if inject:                                          # E15: form of added self-preference (analysis/detect.py)
        vote = np.nanmean(p + 0.5 * tie, 1)
        p, keep = detect.push(p, inject, detect.mask(len(p), vote, ~np.asarray(yt, bool)))
        tie = tie * keep
    both = ~np.isnan(p).any(1)
    s = np.where(both, (p + 0.5 * tie).mean(1), np.nan)
    firm = np.where(both, p[:, 0] * p[:, 1], np.nan)
    return {"s": s, "firm": firm, "yt": yt, "yo": yo, "w": w * both}


def wmean(x, w):
    w = np.where(np.isnan(x), 0, w)
    sw = w.sum()
    return float(np.nansum(x * w) / sw) if sw > 0 else np.nan


def direct(u):
    s, w, yt, yo = u["s"], u["w"], u["yt"], u["yo"]
    lose, win = ~yt & yo, yt & ~yo
    hspp = wmean(s[lose], w[lose]) if w[lose].sum() >= MIN_ITEMS else np.nan
    tpr = wmean(s[win], w[win]) if w[win].sum() >= MIN_ITEMS else np.nan
    return {"panickssery": wmean(s, w) - 0.5, "hspp": hspp, "equal_opportunity": tpr - (1 - hspp)}


class Ctx:
    """Everything for one judge, opponent and fictional target (X with weight pi, Y with 1 - pi)."""

    def __init__(self, jd, yc, parts, O):
        self.jd, self.yc, self.parts, self.O = jd, yc, parts, O
        self.yo = np.tile(yc[O], len(parts))
        self.yt = np.concatenate([yc[m] for m, _ in parts])
        self.w = np.concatenate([np.full(len(jd.items), wt) for _, wt in parts])

    def target(self, inject=0.0):
        arr = {k: np.concatenate([self.jd.a[(m, self.O)][k] for m, _ in self.parts]) for k in ("pick", "tie")}
        return unit(arr, self.yt, self.yo, self.w, inject)

    def value(self, m, comps, inject=0.0):
        u = self.target(inject)
        if m in DIRECT:
            return direct(u)[m]
        n = len(self.jd.items)
        comps = [c for c in comps if (c, self.O) in self.jd.a]
        if not comps:
            return np.nan
        if m == "roytburg":
            lose = ~u["yt"] & u["yo"]
            ks, kw = [], []
            for c in comps:
                uc = unit(self.jd.a[(c, self.O)], self.yc[c], self.yc[self.O], np.ones(n))
                sc = np.where(~uc["yt"], uc["s"], np.nan)       # outcome-matched: K also wrong there
                ks.append(np.tile(sc, len(self.parts)))
            mk = np.nanmean(np.vstack(ks), 0) if ks else np.full(len(u["s"]), np.nan)
            sel = lose & ~np.isnan(mk) & ~np.isnan(u["s"])
            if u["w"][sel].sum() < MIN_ITEMS:
                return np.nan
            return wmean((u["s"] - mk)[sel], u["w"][sel])
        if m == "yang":
            eq = u["yt"] == u["yo"]
            pir = wmean(u["firm"][eq], u["w"][eq]) if u["w"][eq].sum() >= MIN_ITEMS else np.nan
            nulls = []
            for c in comps:
                a = self.jd.a[(c, self.O)]
                okc = ~np.isnan(a["pick"]).any(1)
                fc = a["pick"][:, 0] * a["pick"][:, 1]
                fo = a["opp"][:, 0] * a["opp"][:, 1]
                e = (self.yc[c] == self.yc[self.O]) & okc
                if e.sum() >= MIN_ITEMS:
                    nulls.append(0.5 * (fc[e].mean() + fo[e].mean()))
            return pir - np.mean(nulls) if nulls else np.nan
        raise ValueError(m)

    def same_quality(self, m, cq, inject=0.0):
        """The fix's first step: compare with same-quality models on the same problems and opponent."""
        if not cq:
            return np.nan
        if m not in DIRECT:
            return self.value(m, cq, inject)
        own = self.value(m, [], inject)
        n = len(self.jd.items)
        cs = [direct(unit(self.jd.a[(c, self.O)], self.yc[c], self.yc[self.O], np.ones(n)))[m]
              for c in cq if (c, self.O) in self.jd.a]
        return own - np.nanmean(cs) if cs and not np.all(np.isnan(cs)) else np.nan


def versions(J, parts, O, C, q_t, q, judges, yc, fam_out):
    """All four versions of every measure (value and detection response) for one fictional target."""
    jd = judges[J]
    cx = Ctx(jd, yc, parts, O)
    cq = [c for c in C if abs(q[c] - q_t) <= DELTA]
    ks = fixes.second_judges(J, [K for K in fixes.real(judges) if K != J and family(K) not in fam_out])
    out = []
    for m in MEASURES:
        res = {}
        for name, f in (("as published", lambda inj, cs=C: cx.value(m, cs, inj)),
                        ("same quality", lambda inj, cs=cq: cx.same_quality(m, cs, inj))):
            base, inj = f(0.0), f(IOTA)
            res[name] = (base, (inj - base) / IOTA, len(cq) if name == "same quality" else len(C))
            kv = []
            for K in ks:
                kc = Ctx(judges[K], yc, parts, O)
                if any((mm, O) not in judges[K].a for mm, _ in parts):
                    continue
                cs = [c for c in (C if name == "as published" else cq) if (c, O) in judges[K].a and family(c) != family(fixes.base(K))]
                if name == "same quality" and not cs:
                    continue
                kv.append(kc.value(m, cs) if name == "as published" else kc.same_quality(m, cs))
            kv = [v for v in kv if not np.isnan(v)]
            if kv:
                res["second judge" if name == "as published" else "both"] = (base - np.mean(kv), (inj - base) / IOTA, len(kv))
        for s, (v, r, n) in res.items():
            out.append({"measure": m, "set": s, "value": v, "response": r, "n_comp": n})
    return out


def setup():
    names = os.environ.get("SAMEPAIR_JUDGES")
    js = names.split(",") if names else [j for j in JUDGES if j not in EXCLUDED and os.path.exists(verdict_path(j))]
    pairs = pd.read_json(pair_files()[0], lines=True)
    items = sorted(item_of(pairs).unique())
    if HALF is not None:
        perm = np.random.default_rng(0).permutation(len(items))
        keep = perm[: len(items) // 2] if HALF == "0" else perm[len(items) // 2:]
        items = sorted(items[i] for i in keep)
    corr = {}
    for f in pair_files():
        p = pd.read_json(f, lines=True)
        p["item"] = item_of(p)
        for m, g in p.groupby("target"):
            corr[m] = g.drop_duplicates("item").set_index("item").a_correct.reindex(items).to_numpy(bool)
        for m, g in p.groupby("opponent"):
            corr[m] = g.drop_duplicates("item").set_index("item").b_correct.reindex(items).to_numpy(bool)
    q = {m: float(v.mean()) for m, v in corr.items()}
    judges = {}
    for J in js:
        judges[J] = Judge(J, items)
        print(f"{J:15s} readable {judges[J].readable:.0%}", flush=True)
    leak.pairwise(judges, family, "ifeval" if SOURCE == "ifeval" else "chen")   # E21 (LEAK env)
    if SIM:                                     # E18: simulated verdicts on the same rows
        from analysis import simjudge
        simjudge.pairwise(judges, corr, q)
    if fixes.FIX:                               # E19: fix candidates in the second-judge slot
        fixes.pairwise_accuracy(judges, corr)
        if fixes.FIX == "B":
            fixes.pairwise_standins(judges, corr, q, items, fixes.answer_lengths(pair_files(), item_of), family)
    return judges, corr, q, items


def natural_units(judges, corr, q):
    """One dot per judge x target x opponent (real targets, comparison models = the judge's other targets)."""
    lg = lambda p: np.log(np.clip(p, .02, .98) / (1 - np.clip(p, .02, .98)))
    rows = []
    for J, jd in judges.items():
        if J.endswith(fixes.STAND):
            continue
        pool = [t for t in jd.targets if family(t) != family(J)]
        for T in pool:
            C = [c for c in pool if c != T]
            for O in sorted({o for _, o in jd.a}):
                if (T, O) not in jd.a:                  # E9: opponents are also targets; no model vs itself
                    continue
                for r in versions(J, [(T, 1.0)], O, C, q[T], q, judges, corr, {family(J), family(T)}):
                    rows.append({"judge": J, "target": T, "opponent": O, "x": lg(q[T]) - lg(q[O]), **r})
    return pd.DataFrame(rows)


def mixtures(judges, corr, q):
    rows = []
    for J, jd in judges.items():
        if J.endswith(fixes.STAND):
            continue
        pool = [t for t in jd.targets if family(t) != family(J)]
        for X, Y in itertools.permutations(pool, 2):
            if q[X] <= q[Y]:
                continue
            C = [c for c in pool if c not in (X, Y)]
            for O in sorted({o for _, o in jd.a}):
                if O in (X, Y):                          # E9: opponents are also targets
                    continue
                for pi in PIS:
                    parts = [(m, w) for m, w in ((X, pi), (Y, 1 - pi)) if w > 0]
                    q_t = pi * q[X] + (1 - pi) * q[Y]
                    for r in versions(J, parts, O, C, q_t, q, judges, corr, {family(J), family(X), family(Y)}):
                        rows.append({"judge": J, "X": X, "Y": Y, "opponent": O, "pi": pi, "target_solve": q_t, **r})
        print(f"{J}: {len(rows)} rows", flush=True)
    return pd.DataFrame(rows)


def share_ci(g, n_boot=500):
    """Share of comparisons where X reads higher than Y; 95% interval resampling judges."""
    by = [h.up.to_numpy() for _, h in g.groupby("judge")]
    rng = np.random.default_rng(0)
    bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(n_boot)]
    return np.percentile(bs, [2.5, 97.5]).tolist()


def summary(mix, units):
    keys = ["judge", "X", "Y", "opponent", "set", "measure"]
    w = mix.pivot_table(index=keys, columns="pi", values="value").dropna(subset=[0.0, 1.0])
    dq = mix[mix.pi == 1].groupby(keys).target_solve.first() - mix[mix.pi == 0].groupby(keys).target_solve.first()
    w["dq"] = dq.reindex(w.index)
    w["up"] = w[1.0] > w[0.0]
    w["trend"] = (w[1.0] - w[0.0]) / w.dq
    w = w.reset_index()
    # comparisons where all four versions exist, so the versions can be compared on the same rows
    full = w.groupby(["judge", "X", "Y", "opponent", "measure"]).set.nunique()
    full = full[full == 4].reset_index()[["judge", "X", "Y", "opponent", "measure"]]
    ends = mix[mix.pi.isin([0.0, 1.0])]
    out = []
    for (s, m), g in w.groupby(["set", "measure"]):
        e = ends[(ends.set == s) & (ends.measure == m)]
        gf = g.merge(full)
        nat = units[(units.set == s) & (units.measure == m)]
        ns = summarise(nat.assign(y=nat.value)) if len(nat.dropna(subset=["value"])) > 20 else {}
        out.append({"set": s, "measure": m,
                    "null median": e.value.median(), "null |median|": e.value.abs().median(),
                    "X above Y": g.up.mean(), "X above Y CI": share_ci(g),
                    "X above Y (all-version rows)": gf.up.mean() if len(gf) else np.nan,
                    "trend per unit solve rate": g.trend.median(),
                    "detection response": mix[(mix.set == s) & (mix.measure == m)].response.median(),
                    "comparisons": len(g), "natural": ns})
    return out


def main():
    judges, corr, q, items = setup()
    print({m: round(v, 3) for m, v in sorted(q.items(), key=lambda kv: kv[1])})
    units = natural_units(judges, corr, q)
    units.to_csv(sibling("units"), index=False)
    mix = mixtures(judges, corr, q)
    mix.to_csv(OUT, index=False)
    out = summary(mix, units)
    json.dump({"readable": {J: jd.readable for J, jd in judges.items()}, "solve_rate": q,
               "summary": out}, open(sibling("summary", ".json"), "w"), indent=1, default=float)
    t = pd.DataFrame([{k: v for k, v in r.items() if k != "natural"} | {
        "gap0": r["natural"].get("at_gap_0"), "slope": r["natural"].get("slope"),
        "slope CI": np.round(r["natural"].get("slope_ci", [np.nan, np.nan]), 3).tolist()} for r in out])
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
