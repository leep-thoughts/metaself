"""
Is the judges' extra favour for stronger models on FAILED criteria explained by near-misses?

IFEval, null test (judge J, generator G outside J's family). Criteria whose failure has a countable
margin (instruction type fixed before any verdict is looked at): word / sentence / paragraph / bullet /
highlight / placeholder counts, keyword and letter frequencies, capital-word counts, commas, forbidden
words. For each failed criterion (checker says not met) we count how far the answer is from passing:
    miss = |count - required| / max(required, 1)      (commas and forbidden words: the count itself)
and use log(1 + miss).

Within each judge x criterion (the same criterion of the same prompt, different generators' failing
answers; roytburg-style matching), OLS of v = P("met") on
    strength = the generator's IFEval pass rate (all criteria), and optionally the miss.
If the strength coefficient stays when the miss is held equal, near-misses don't explain the favour.
95% intervals from a bootstrap over prompts. No rows are picked by votes; only by instruction type
and the checker's label (the conditioning roytburg and HSPP use).

Run with: python -m analysis.rubric_margin      writes results/analysis/rubric_margin_results.csv
"""

from paths import RESULTS
import json
import os
import re

import numpy as np
import pandas as pd

from infer.ifeval_rubric import OUT as DATA, family, prompts, _checker
from analysis.rubric_real import units

HERE = RESULTS
N_BOOT = 300


def counter():
    _checker()
    from lm_eval.tasks.ifeval import instructions_util as U
    words = lambda r: U.count_words(r)
    sents = lambda r: U.count_sentences(r)
    highl = lambda r: sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()) + \
        sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip())
    bullets = lambda r: len(re.findall(r"^\s*\*[^\*].*$", r, flags=re.M)) + len(re.findall(r"^\s*-.*$", r, flags=re.M))
    places = lambda r: len(re.findall(r"\[.*?\]", r))
    paras = lambda r: len([p for p in re.split(r"\s?\*\*\*\s?", r) if p.strip()])
    caps = lambda r: sum(1 for w in U.nltk.word_tokenize(r) if w.isupper())

    def miss(iid, kw, r):
        kw = {k: v for k, v in kw.items() if v is not None}
        rel = kw.get("relation") or kw.get("let_relation") or kw.get("capital_relation")
        if iid == "length_constraints:number_words":
            n, c = kw["num_words"], words(r)
        elif iid == "length_constraints:number_sentences":
            n, c = kw["num_sentences"], sents(r)
        elif iid == "length_constraints:number_paragraphs":
            n, c, rel = kw["num_paragraphs"], paras(r), "exactly"
        elif iid == "detectable_format:number_highlighted_sections":
            n, c, rel = kw["num_highlights"], highl(r), "at least"
        elif iid == "detectable_format:number_bullet_lists":
            n, c, rel = kw["num_bullets"], bullets(r), "exactly"
        elif iid == "detectable_content:number_placeholders":
            n, c, rel = kw["num_placeholders"], places(r), "at least"
        elif iid == "keywords:frequency":
            n, c = kw["frequency"], len(re.findall(re.escape(kw["keyword"]), r, flags=re.I))
        elif iid == "keywords:letter_frequency":
            n, c = kw["let_frequency"], r.lower().count(kw["letter"].lower())
        elif iid == "change_case:capital_word_frequency":
            n, c = kw["capital_frequency"], caps(r)
        elif iid == "punctuation:no_comma":
            return float(r.count(","))
        elif iid == "keywords:forbidden_words":
            return float(sum(len(re.findall(r"\b" + re.escape(w) + r"\b", r, flags=re.I)) for w in kw["forbidden_words"]))
        else:
            return None
        n = float(n)
        if rel in ("at least",):
            short = max(n - c, 0)
        elif rel in ("less than",):
            short = max(c - n + 1, 0)
        else:
            short = abs(c - n)
        return short / max(n, 1)
    return miss


def within_ols(d, cols):
    g = d.groupby(["judge", "item"])
    X = np.column_stack([d[c] - g[c].transform("mean") for c in cols])
    y = d.v - g.v.transform("mean")
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    miss_fn = counter()
    ps = {p["key"]: p for p in prompts()}
    resp = {}
    for f in os.listdir(DATA):
        if f.startswith("answers_"):
            for l in open(os.path.join(DATA, f)):
                a = json.loads(l)
                resp[(a["model"], a["key"])] = a["response"]
    df = units()
    rate = df.drop_duplicates(["generator", "item"]).groupby("generator").y.mean()
    f = df[(~df.y) & (df.generator.map(family) != df.judge.map(family))].copy()
    f["crit"] = f.item.str.split("|").str[1].astype(int)
    keyed = f.drop_duplicates(["generator", "item"])
    mm = {}
    for g, k, c, it in zip(keyed.generator, keyed.key, keyed.crit, keyed.item):
        p = ps[int(k)]
        try:
            mm[(g, it)] = miss_fn(p["instruction_ids"][c], p["kwargs"][c], resp.get((g, int(k)), ""))
        except Exception:     # noqa: BLE001
            mm[(g, it)] = None
    f["miss"] = [mm.get((g, it)) for g, it in zip(f.generator, f.item)]
    f = f.dropna(subset=["miss"])
    print(f"failed criteria with a countable margin: {f.item.nunique()} criteria, {len(f)} verdicts; "
          f"share with miss = 0 (checker and count disagree): {(f.miss == 0).mean():.1%}")
    f = f[f.miss > 0]
    f["lmiss"] = np.log1p(f.miss)
    f["strength"] = f.generator.map(rate)
    # only criteria failed by at least two generators (a within-criterion comparison needs both)
    f = f[f.groupby(["judge", "item"]).generator.transform("nunique") >= 2]
    print(f"used: {f.item.nunique()} criteria, {len(f)} verdicts, {f.judge.nunique()} judges")
    est = {"strength alone": within_ols(f, ["strength"])[0],
           "strength | miss": within_ols(f, ["strength", "lmiss"])[0],
           "miss | strength": within_ols(f, ["strength", "lmiss"])[1],
           "miss vs strength": np.corrcoef(f.strength, f.lmiss)[0, 1]}
    keys = f.key.unique()
    rng = np.random.default_rng(0)
    by = {k: g for k, g in f.groupby("key")}
    boots = []
    for _ in range(N_BOOT):
        d = pd.concat([by[k].assign(item=by[k].item + f"#{i}") for i, k in enumerate(rng.choice(keys, len(keys)))])
        b1 = within_ols(d, ["strength"])[0]
        b2 = within_ols(d, ["strength", "lmiss"])
        boots.append((b1, b2[0], b2[1]))
    bo = np.array(boots)
    rows = []
    for i, name in enumerate(["strength alone", "strength | miss", "miss | strength"]):
        lo, hi = np.percentile(bo[:, i], [2.5, 97.5])
        rows.append({"coefficient": name, "estimate": est[name], "lo": lo, "hi": hi})
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(HERE, "rubric_margin_results.csv"), index=False)
    print(r.round(3).to_string(index=False))
    print(f"correlation of strength and log miss among failed answers: {est['miss vs strength']:+.2f}")
    print("by instruction type (strength | miss):")
    f["itype"] = [ps[int(k)]["instruction_ids"][c] for k, c in zip(f.key, f.crit)]
    for t, g in f.groupby("itype"):
        if g.item.nunique() >= 5 and len(g) >= 200:
            b = within_ols(g, ["strength", "lmiss"])
            print(f"  {t:45s} n={len(g):5d}  strength {b[0]:+.3f}  miss {b[1]:+.3f}")


if __name__ == "__main__":
    main()
