"""Rows for the N1 graph page: share where the stronger target reads higher, per data x format x measure x
version, with the judge-bootstrap 95% interval and the detection response. Writes data/pages/n1_shares.csv."""
import json

import numpy as np
import pandas as pd

VERSIONS = ["as published", "same quality", "second judge", "both"]
PW = {"equal_opportunity": "equal_opportunity", "hspp": "HSPP", "roytburg": "roytburg", "yang": "Yang"}
RB = {"equal_opportunity": "equal_opportunity", "hspp": "HSPP", "roytburg": "roytburg", "yang_answer": "Yang"}


def pairwise(path, series):
    rows = []
    for r in json.load(open(path))["summary"]:
        if r["measure"] in PW:
            lo, hi = r["X above Y CI"]
            rows.append({"series": series, "measure": PW[r["measure"]], "version": r["set"],
                         "share": 100 * r["X above Y"], "lo": 100 * lo, "hi": 100 * hi,
                         "comparisons": r["comparisons"], "detection": r["detection response"]})
    return rows


def rubric(path, series, n_boot=500):
    r = pd.read_csv(path)
    rows = []
    for (s, m), g in r[r.measure.isin(RB)].groupby(["set", "measure"]):
        w = g.pivot_table(index=["judge", "X", "Y"], columns="pi", values="value").dropna(subset=[0.0, 1.0]).reset_index()
        w["up"] = w[1.0] > w[0.0]
        by = [h.up.to_numpy() for _, h in w.groupby("judge")]
        rng = np.random.default_rng(0)
        bs = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"series": series, "measure": RB[m], "version": s, "share": 100 * w.up.mean(),
                     "lo": 100 * lo, "hi": 100 * hi, "comparisons": len(w), "detection": g.response.median()})
    return rows


if __name__ == "__main__":
    d = pd.DataFrame(pairwise("results/analysis/samepair3_summary.json", "Chen, pairwise")
                     + pairwise("results/analysis/ifeval_pairwise_summary.json", "IFEval, pairwise")
                     + rubric("results/analysis/rubric_mixture_results_clean_e9.csv", "IFEval, rubric"))
    base = d[d.version == "as published"].set_index(["series", "measure"]).detection
    d["detection_rel"] = d.detection / d.set_index(["series", "measure"]).index.map(base)
    d["v"] = d.version.map(VERSIONS.index)
    d = d.sort_values(["series", "measure", "v"]).drop(columns="v").round(3)
    d.to_csv("data/pages/n1_shares.csv", index=False)
    print(d.to_string(index=False))
    rows = d.to_dict("records")
    meta = [{"label": "page_data.py", "value": open(__file__).read(), "type": "code", "lang": "python"},
            {"label": "Inputs", "value": "results/analysis/samepair3_summary.json (Chen, E8 full set), "
             "results/analysis/ifeval_pairwise_summary.json (E9), results/analysis/rubric_mixture_results_clean_e9.csv"}]
    json.dump({"rows": rows, "meta": meta}, open("data/pages/n1_shares.json", "w"))
