"""E19, added after the first E result (false alarms 13-22%, not 5%): E's score with the prediction-interval
spread, sd x sqrt(1 + 1/n + (x - mean x)^2 / Sxx), instead of the residual sd. False-alarm rate only."""
import numpy as np, pandas as pd
from infer.ifeval_rubric import family as rfam
from analysis.roytburg import family as cfam
for name, fam in (("rubric_ifeval", rfam), ("samepair3", cfam), ("ifeval_pairwise", rfam)):
    t = pd.read_csv(f"results/analysis/table_fill_{name}_table.csv")
    out = []
    for (grp, m, J), g in t.groupby(["group", "measure", "judge"]):
        g = g[np.isfinite(g.value) & np.isfinite(g.gap) & (g.model.map(fam) != fam(J))].set_index("model")
        if len(g) < 5:
            continue
        for G in g.index:
            h = g.drop(index=G)
            b, a = np.polyfit(h.gap, h.value, 1)
            sd = np.std(h.value - a - b * h.gap, ddof=2)
            n, xm, sxx = len(h), h.gap.mean(), ((h.gap - h.gap.mean()) ** 2).sum()
            se = sd * np.sqrt(1 + 1 / n + (g.gap[G] - xm) ** 2 / sxx)
            z = (g.value[G] - a - b * g.gap[G]) / se
            out.append({"measure": m, "flag_resid_sd": abs(g.value[G] - a - b * g.gap[G]) / sd > 1.96,
                        "flag_pred_int": abs(z) > 1.96, "t_crit": abs(z) > 2.0 + 2.5 / max(n - 2, 1)})
    d = pd.DataFrame(out)
    print(name, d.groupby("measure")[["flag_resid_sd", "flag_pred_int"]].mean().round(3).to_string(), sep="\n")
