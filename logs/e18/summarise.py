"""E18 readout (logs/e18/PLAN.md): share where the stronger target reads higher, per simulated judge x measure x
version, pairwise (E8 rows) and rubric (IFEval rows). Writes results/analysis/e18_simjudge.csv."""
import os

import pandas as pd

from docs.build import pw_summary, rb_summary, PW, RB, SHOW

R = "results/analysis"
SIMS = ["a-e0.1", "a-e0.25", "b-shared-t0.5", "b-shared-t1", "b-own-t0.5", "b-own-t1"]
rows = []
for s in SIMS:
    for fmt, path, f in (("pairwise", f"{R}/samepair3_summary_sim-{s}.json", pw_summary),
                         ("rubric", f"{R}/rubric_mixture_results_clean_sim-{s}.csv", rb_summary)):
        if not os.path.exists(path):
            print("missing", path); continue
        d = f(path) if fmt == "pairwise" else f(path, measures=[m for m in RB if m != "hspp_ratio_instance"])  # all empty under simulated verdicts
        rows += [{"sim": s, "format": fmt, **r} for r in d.to_dict("records")]
t = pd.DataFrame(rows)
t.to_csv(f"{R}/e18_simjudge.csv", index=False)
t["cell"] = t.apply(lambda r: f"{100 * r.share:.0f} [{100 * r.lo:.0f}, {100 * r.hi:.0f}]", axis=1)
w = t.pivot_table(index=["format", "measure", "sim"], columns="version", values="cell", aggfunc="first")
w = w[[c for c in ["as published", "same quality", "second judge", "both"] if c in w]]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(w.to_string())
