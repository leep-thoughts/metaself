"""E19 readout (logs/e19/PLAN.md). Writes results/analysis/e19_fixes.csv and prints, per dataset x measure:
the trend share [95% interval] for today's fix and each candidate, level, detection response; then C and E;
then own-answer values (pairwise)."""
import json
import os

import numpy as np
import pandas as pd

from docs.build import pw_summary, rb_summary, PW, RB

R = "results/analysis"
RBM = [m for m in RB if m != "hspp_ratio_instance"]
DS = {"Chen (E8)": ("pw", "samepair3"), "IFEval pairwise (E9)": ("pw", "ifeval_pairwise"),
      "IFEval rubric": ("rb", "rubric_mixture_results_clean")}
rows = []
for d, (kind, stem) in DS.items():
    for fx, suf in (("today", ""), ("A′", "_fix-aprime"), ("B", "_fix-B"), ("B logistic", "_fix-B-logistic"),
                    ("B neighbours", "_fix-B-neighbours"), ("B boosting", "_fix-B-boosting"), ("B forest", "_fix-B-forest")):
        path = f"{R}/{stem}_summary{suf}.json" if kind == "pw" else f"{R}/{stem}{suf}.csv"
        if not os.path.exists(path):
            print("missing", path); continue
        s = pw_summary(path) if kind == "pw" else rb_summary(path, measures=RBM)
        for r in s.to_dict("records"):
            if fx != "today" and r["version"] in ("as published", "same quality"):
                continue
            rows.append({"dataset": d, "candidate": fx if r["version"] in ("second judge", "both") else "—",
                         "version": r["version"], **{k: r[k] for k in ("measure", "share", "lo", "hi", "n", "null", "detection")}})
t = pd.DataFrame(rows)
t.to_csv(f"{R}/e19_fixes.csv", index=False)
t["cell"] = t.apply(lambda r: f"{100 * r.share:.0f} [{100 * r.lo:.0f}, {100 * r.hi:.0f}]", axis=1)
t["col"] = np.where(t.candidate == "—", t.version, t.candidate + ": " + t.version.replace({"second judge": "alone", "both": "+ same quality"}))
pd.set_option("display.width", 300); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 20)
order = ["as published", "same quality", "today: alone", "today: + same quality", "A′: alone", "A′: + same quality",
         "B: alone", "B: + same quality"] + [f"B {m}: {v}" for m in ("logistic", "neighbours", "boosting", "forest")
                                                   for v in ("alone", "+ same quality")]
w = t.pivot_table(index=["dataset", "measure"], columns="col", values="cell", aggfunc="first")
print(w[[c for c in order if c in w]].to_string())
print("\nLevel (median value at pi 0/1) and detection response:")
w2 = t.pivot_table(index=["dataset", "measure"], columns="col", values=["null", "detection"], aggfunc="first").round(3)
print(w2.to_string())
print("\nC and E (table):")
for name in ("rubric_ifeval", "samepair3", "ifeval_pairwise"):
    p = f"{R}/table_fill_{name}_summary.json"
    if os.path.exists(p):
        s = pd.DataFrame(json.load(open(p)))
        s["cell"] = s.apply(lambda r: f"{100 * r.share:.0f} [{100 * r.CI[0]:.0f}, {100 * r.CI[1]:.0f}]", axis=1)
        print("##", name)
        cols = ["measure", "candidate", "cell", "pairs", "level", "own (median)"] + \
               [c for c in ("false alarms (|z|>1.96)", "own flagged (z>1.96)") if c in s]
        print(s[cols].round(3).to_string(index=False))
print("\nOwn answers, pairwise (median over judge x opponent):")
for name in ("samepair3", "ifeval_pairwise"):
    for fx in ("", "_fix-aprime", "_fix-B"):
        p = f"{R}/published_gap_{name}{fx}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            print(name, fx or "today", d.groupby(["measure", "set"]).reported.median().round(3).unstack().to_string())
