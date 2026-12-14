"""Fill the generated tables in docs/paper.md and docs/experiments.md from results/, then render both to HTML.

    python -m docs.build            # fill tables in place + write data/pages/{paper,experiments}.html (pandoc)
    python -m docs.build --check    # only report which tables would change

A generated table sits between <!-- table:NAME --> and <!-- /table:NAME --> and is rewritten on every build;
edit the function below, never the table. Measure and version names are the code's names (measures/, analysis/).
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd

from paths import RESULTS, ROOT

DOCS = [os.path.join(ROOT, "docs", f) for f in ("paper.md", "experiments.md", "literature.md")]
PAGES = os.path.join(ROOT, "data", "pages")
VERSIONS = ["as published", "same quality", "second judge", "both"]
PW = ["equal_opportunity", "hspp", "roytburg", "yang"]
RB = ["hspp", "hspp_difference", "hspp_ratio", "hspp_ratio_instance", "equal_opportunity", "roytburg",
      "yang_answer", "yang_criterion"]
SHOW = {"equal_opportunity": "equal_opportunity", "hspp": "HSPP", "roytburg": "roytburg", "yang": "Yang",
        "hspp_difference": "HSPP-difference", "hspp_ratio": "HSPP-ratio", "hspp_ratio_instance": "HSPP-ratio (instance)",
        "yang_answer": "Yang (answer)", "yang_criterion": "Yang (criterion)"}


# ---------- readouts ----------

def pw_summary(path):
    """Pairwise summary JSON (analysis/samepair.py) -> rows: measure, version, share, lo, hi, n, detection."""
    rows = []
    for r in json.load(open(path))["summary"]:
        if r["measure"] in PW:
            lo, hi = r["X above Y CI"]
            rows.append({"measure": r["measure"], "version": r["set"], "share": r["X above Y"], "lo": lo, "hi": hi,
                         "n": r["comparisons"], "null": r["null median"], "detection": r["detection response"]})
    return pd.DataFrame(rows)


def rb_summary(path, measures=RB, n_boot=500):
    """Rubric mixture CSV (analysis/rubric_mixture.py) -> same rows; share = X above Y at pi 1 vs 0."""
    r = pd.read_csv(path)
    rows = []
    for (s, m), g in r[r.measure.isin(measures)].groupby(["set", "measure"]):
        w = g.pivot_table(index=["judge", "X", "Y"], columns="pi", values="value").dropna(subset=[0.0, 1.0]).reset_index()
        up = (w[1.0] > w[0.0]).to_numpy()
        by = [up[(w.judge == j).to_numpy()] for j in w.judge.unique()]
        rng = np.random.default_rng(0)
        bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"measure": m, "version": s, "share": up.mean(), "lo": lo, "hi": hi, "n": len(w),
                     "null": g[g.pi.isin([0.0, 1.0])].value.median(), "detection": g.response.median()})
    return pd.DataFrame(rows)


def pct(x):
    return f"{100 * x:.0f}%"


def ci(r):
    return f"{pct(r.share)} [{100 * r.lo:.0f}, {100 * r.hi:.0f}]"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(out)


def version_table(d, order, detection=True):
    rows = []
    for m in order:
        g = d[d.measure == m].set_index("version")
        if g.empty:
            continue
        row = {"Measure": SHOW[m]}
        for v in VERSIONS:
            row[v[0].upper() + v[1:]] = ci(g.loc[v]) if v in g.index else "—"
        if detection:
            row["Detection, as published → both"] = (f"{g.loc['as published'].detection:.2f} → {g.loc['both'].detection:.2f}"
                                                     if "both" in g.index else f"{g.loc['as published'].detection:.2f}")
        rows.append(row)
    return md(pd.DataFrame(rows))


def counts(d):
    return ", ".join(f"{v} {d[d.version == v].n.min():,}" + (f"–{d[d.version == v].n.max():,}" if d[d.version == v].n.nunique() > 1 else "")
                     for v in VERSIONS if (d.version == v).any())


# ---------- tables ----------

def t_e8():
    d = pw_summary(f"{RESULTS}/samepair3_summary.json")
    return version_table(d, PW) + f"\n\nComparisons: {counts(d)}. Source: `results/analysis/samepair3_summary.json`."


def t_rb4():
    d = rb_summary(f"{RESULTS}/rubric_mixture_results_clean.csv")
    return version_table(d, RB) + f"\n\nComparisons: {counts(d)}. Source: `results/analysis/rubric_mixture_results_clean.csv`."


def t_healthbench():
    d = rb_summary(f"{RESULTS}/rubric_mixture_results_healthbench.csv")
    d = d[d.version.isin(["as published", "same quality"])]
    rows = [{"Measure": SHOW[m], "As published": ci(g.set_index("version").loc["as published"]),
             "Same quality": ci(g.set_index("version").loc["same quality"])}
            for m in RB for g in [d[d.measure == m]] if len(g) == 2]
    return md(pd.DataFrame(rows)) + f"\n\nComparisons: {counts(d)}. Source: `results/analysis/rubric_mixture_results_healthbench.csv`."


def t_n1():
    p = pw_summary(f"{RESULTS}/ifeval_pairwise_summary.json")
    r = rb_summary(f"{RESULTS}/rubric_mixture_results_clean_e9.csv")
    pairs = [("equal_opportunity", "equal_opportunity"), ("hspp", "hspp"), ("hspp", "hspp_difference"),
             ("roytburg", "roytburg"), ("yang", "yang_answer")]
    rows = []
    for a, b in pairs:
        for fmt, d, m in (("pairwise", p, a), ("rubric", r, b)):
            if fmt == "pairwise" and b == "hspp_difference":
                continue
            g = d[d.measure == m].set_index("version")
            rows.append({"Measure": SHOW[m], "Format": fmt, **{v[0].upper() + v[1:]: ci(g.loc[v]) for v in VERSIONS},
                         "Detection, as published → both": f"{g.loc['as published'].detection:.2f} → {g.loc['both'].detection:.2f}"})
    return (md(pd.DataFrame(rows)) + f"\n\nComparisons: pairwise {counts(p)}; rubric {counts(r)}. Sources: "
            "`results/analysis/ifeval_pairwise_summary.json`, `results/analysis/rubric_mixture_results_clean_e9.csv`.")


def t_n1_other():
    r = rb_summary(f"{RESULTS}/rubric_mixture_results_clean_e9.csv", ["hspp_ratio", "hspp_ratio_instance", "yang_criterion"])
    return version_table(r, ["hspp_ratio", "hspp_ratio_instance", "yang_criterion"])


def _band(d, versions, measures):
    g = d[d.version.isin(versions) & d.measure.isin(measures)]
    if g.empty or g.n.min() == 0:
        return "—"
    lo, hi = round(100 * g.share.min()), round(100 * g.share.max())
    return f"{lo}–{hi}%" if lo != hi else f"{lo}%"


def t_band():
    rows = []
    for dl in ["0.03", "0.04", "0.05", "0.06", "0.08", "0.1", "0.12", "0.15"]:
        suf = "" if dl == "0.04" else f"_delta{dl}"
        p = pw_summary(f"{RESULTS}/samepair3_summary{suf}.json")
        ri = rb_summary(f"{RESULTS}/rubric_mixture_results_clean{suf}.csv", n_boot=1)
        rh = rb_summary(f"{RESULTS}/rubric_mixture_results_healthbench{suf}.csv", n_boot=1)
        rbm = ["hspp_difference", "hspp_ratio", "hspp_ratio_instance", "roytburg", "equal_opportunity", "yang_answer"]
        both = p[(p.version == "both") & p.measure.isin(PW[:3])]
        rows.append({"Band": dl,
                     "Pairwise (Chen), same quality": _band(p, ["same quality"], PW[:3]),
                     "Pairwise Yang, same quality": _band(p, ["same quality"], ["yang"]),
                     "Pairwise (Chen), both (comparisons)": f"{_band(p, ['both'], PW[:3])} ({both.n.min()})" if len(both) else "—",
                     "Rubric IFEval, same quality": _band(ri, ["same quality"], rbm),
                     "Rubric IFEval, both": _band(ri, ["both"], rbm),
                     "Rubric HealthBench, same quality": _band(rh, ["same quality"], rbm)})
    return (md(pd.DataFrame(rows)) + "\n\nRange over measures of the share where the stronger target reads higher (full set; "
            "the curve only, the pick was made on half 0). Pairwise: equal_opportunity, HSPP, roytburg; rubric: "
            "HSPP-difference, HSPP-ratio, HSPP-ratio (instance), roytburg, equal_opportunity, Yang (answer).")


CURVE_FIXES = [("as published", "As published"), ("second judge", "Second judge"), ("both (band 0.04)", "Today: both"),
               ("B both (band 0.04)", "B with same quality"), ("C rank chosen", "C (rank chosen)")]


def t_curve():
    """E22: AUC (planted vs unplanted) over the size of added self-preference, median over measures."""
    d = pd.read_csv(f"{RESULTS}/recovery_curve.csv")
    d = d.groupby(["data", "config", "size"]).AUC.median().reset_index()
    sizes = sorted(d["size"].unique())
    rows = []
    for data in ["Chen (E8)", "IFEval pairwise (E9)", "IFEval rubric"]:
        for c, name in CURVE_FIXES:
            g = d[(d.data == data) & (d.config == c)].set_index("size").AUC
            if g.empty:
                continue
            rows.append({"Data": data, "Version": name, **{f"{s:g}": f"{g.get(s, np.nan):.2f}" for s in sizes}})
    return (md(pd.DataFrame(rows)) + "\n\nAUC = chance that a judge given added self-preference of that size reads higher "
            "than one without (0.50 = coin flip); median over measures. Source: `results/analysis/recovery_curve.csv`.")


TABLES = {"e8": t_e8, "rb4": t_rb4, "healthbench": t_healthbench, "n1": t_n1, "n1_other": t_n1_other, "band": t_band, "curve": t_curve}


# ---------- build ----------

def fill(text):
    def sub(m):
        name = m.group(1)
        if name not in TABLES:
            return m.group(0)
        try:
            body = TABLES[name]()
        except FileNotFoundError as e:
            body = f"*Not built: missing {os.path.relpath(e.filename, ROOT)}.*"
        return f"<!-- table:{name} -->\n{body}\n<!-- /table:{name} -->"
    return re.sub(r"<!-- table:(\w+) -->.*?<!-- /table:\1 -->", sub, text, flags=re.S)


def main(check=False):
    for f in DOCS:
        old = open(f).read()
        new = fill(old)
        print(("changed " if new != old else "same    ") + os.path.relpath(f, ROOT))
        if check:
            continue
        open(f, "w").write(new)
        os.makedirs(PAGES, exist_ok=True)
        out = os.path.join(PAGES, os.path.basename(f).replace(".md", ".html"))
        subprocess.run(["pandoc", f, "-f", "gfm", "-t", "html5", "-s", "--toc", "--toc-depth=2",
                        "--metadata", f"title={os.path.basename(f)}", "-o", out], check=True)
        print("        ->", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main(check="--check" in sys.argv)
