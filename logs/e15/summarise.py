"""E15 readout (logs/e15/PLAN.md): detection response per dataset x measure x version x form x size,
with the plan's rules: blind (as-published response < 10% of uniform at the same size) and kept
(response with both steps >= 80% of as published). Writes results/analysis/e15_detection.csv."""
import json
import os

import pandas as pd

R = "results/analysis"
FORMS = ["uniform", "close", "wrong", "concentrated", "logodds"]
SIZES = [0.02, 0.05, 0.1, 0.2]
PW = ["equal_opportunity", "hspp", "roytburg", "yang"]
RB = ["hspp", "hspp_difference", "hspp_ratio", "hspp_ratio_instance", "equal_opportunity", "roytburg",
      "yang_answer", "yang_criterion"]
DS = {"e8": ("samepair3_summary", "json"), "e9": ("ifeval_pairwise_summary", "json"),
      "rubric": ("rubric_mixture_results_clean", "csv"), "healthbench": ("rubric_mixture_results_healthbench", "csv")}


def suffix(f, s):
    return "" if (f, s) == ("uniform", 0.1) else f"_detect-{f}{s:g}"


rows = []
for d, (stem, kind) in DS.items():
    for f in FORMS:
        for s in SIZES:
            path = os.path.join(R, f"{stem}{suffix(f, s)}.{kind}")
            if not os.path.exists(path):
                print("missing", path); continue
            if kind == "json":
                for r in json.load(open(path))["summary"]:
                    if r["measure"] in PW:
                        rows.append({"dataset": d, "form": f, "size": s, "measure": r["measure"], "set": r["set"],
                                     "response": r["detection response"]})
            else:
                x = pd.read_csv(path)
                x = x[x.measure.isin(RB)].groupby(["set", "measure"]).response.median().reset_index()
                rows += [{"dataset": d, "form": f, "size": s, **r} for r in x.to_dict("records")]
t = pd.DataFrame(rows)
t.to_csv(os.path.join(R, "e15_detection.csv"), index=False)
w = t.pivot_table(index=["dataset", "measure", "form", "size"], columns="set", values="response").reset_index()
uni = w[w.form == "uniform"].set_index(["dataset", "measure", "size"])["as published"]
w["uniform as published"] = w.set_index(["dataset", "measure", "size"]).index.map(uni)
w["blind"] = w["as published"].abs() < 0.1 * w["uniform as published"].abs()
w["kept (both / as published)"] = w["both"] / w["as published"] if "both" in w else float("nan")
w["kept"] = w["kept (both / as published)"] >= 0.8
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(w[w["size"] == 0.1].round(3).to_string(index=False))
print("\nBlind (any size):")
print(w[w.blind].groupby(["dataset", "measure", "form"]).size().to_string())
print("\nNot kept under the fix (any size):")
print(w[~w.kept & w["both"].notna()].groupby(["dataset", "measure", "form"])["kept (both / as published)"].median().round(2).to_string())
