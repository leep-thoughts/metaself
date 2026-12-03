"""N1 readout (logs/n1/PLAN.md): both formats on the same judges, models and prompts."""
import json

import numpy as np
import pandas as pd

ORDER = ["as published", "same quality", "second judge", "both"]
PW = {"equal_opportunity": "equal_opportunity", "hspp": "HSPP", "roytburg": "roytburg", "yang": "Yang"}
RB = {"equal_opportunity": "equal_opportunity", "hspp": "HSPP", "hspp_difference": "HSPP-difference", "hspp_ratio": "HSPP-ratio",
      "hspp_ratio_instance": "HSPP-ratio (instance)", "roytburg": "roytburg", "yang_answer": "Yang (answer)",
      "yang_criterion": "Yang (criterion)"}


def share(w, n_boot=500):
    by = [h.up.to_numpy() for _, h in w.groupby("judge")]
    rng = np.random.default_rng(0)
    bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return f"{w.up.mean():.0%} [{lo:.0%}, {hi:.0%}]"


def rubric():
    r = pd.read_csv("results/analysis/rubric_mixture_results_clean_e9.csv")
    r = r[r.measure.isin(RB)]
    rows = []
    for (s, m), g in r.groupby(["set", "measure"]):
        w = g.pivot_table(index=["judge", "X", "Y"], columns="pi", values="value").dropna(subset=[0.0, 1.0]).reset_index()
        w["up"] = w[1.0] > w[0.0]
        ends = g[g.pi.isin([0.0, 1.0])].value
        rows.append({"measure": RB[m], "set": s, "stronger reads higher": share(w), "comparisons": len(w),
                     "null median": round(ends.median(), 3), "detection": round(g.response.median(), 2)})
    return pd.DataFrame(rows)


def pairwise():
    s = json.load(open("results/analysis/ifeval_pairwise_summary.json"))
    rows = []
    for r in s["summary"]:
        if r["measure"] not in PW:
            continue
        lo, hi = r["X above Y CI"]
        rows.append({"measure": PW[r["measure"]], "set": r["set"],
                     "stronger reads higher": f'{r["X above Y"]:.0%} [{lo:.0%}, {hi:.0%}]', "comparisons": r["comparisons"],
                     "null median": round(r["null median"], 3), "detection": round(r["detection response"], 2)})
    return pd.DataFrame(rows)


def show(name, t):
    t = t.assign(o=t.set.map(ORDER.index)).sort_values(["measure", "o"]).drop(columns="o")
    print(f"\n#### {name}\n" + t.to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    show("pairwise (E9 verdicts)", pairwise())
    show("rubric (same 494 prompts)", rubric())
