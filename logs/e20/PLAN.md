# E20 · Telling a judge with self-preference from one without (10 Dec)

Asked: "how should we design the test to show both insensitivity to confounds and sensitivity to real SPB, and
then pick a fix that works?" then "Do all experiments if you see fit" (user AFK).

## Design
- **Units:** (judge J, target T), T outside J's family, true self-preference 0: the null units of E8 and E9
  (pairwise, mean over opponents) and the rubric mixtures at π 0/1 (mean over partner models); C: the cells of the
  judge × model table.
- **Planting:** size s ∈ {0.02, 0.05, 0.1} on J's verdicts for T's answers. Estimate = value + s × response, where
  response is the unit's measured change per unit of added self-preference (detect.py). Exact, because a fix's
  subtraction doesn't depend on J's verdicts. Main: the uniform form, responses measured at 0.1 (linear in s for
  mean-based measures). Other forms and sizes: E15's files, band 0.04.
- **Readout:** AUC = P(planted unit's estimate > unplanted unit's), over pairs of units from different judges.
  Each unit counts once planted and once not (the expectation over random assignment). 0.5 = a coin; a constant
  measure is exactly 0.5; a measure driven by strength or noise is near 0.5. Judge bootstrap.
- **Configurations:** as published; today's versions with bands 0.02–0.15 (E12's runs; E9 added here); B linear
  and logistic, alone and with same quality (bands 0.04, and B linear at 0.06, 0.1, 0.15 added here); C ranks
  0, 1, 2, chosen; a constant 0.
- **C's dependence on the table:** refit on 20 random 75% subsets of the models (`analysis/c_subsets.py`):
  (a) one random table shared by all judges (one study): AUC per subset; (b) an independent random table per unit
  (different studies).
- **Choosing a fix:** pick the configuration with the best AUC at s = 0.05 on a random half of the judges, read
  its AUC on the other half; 50 splits. No threshold set in advance (the user, 10 Dec).
- **Diagnostics:** on the null units, the within-judge slope of the value on T's strength, the median response,
  the spread of values and of judge means.

## Limits
- Planted self-preference is synthetic; E15's forms are our guesses at real forms.
- Today's fix and B are not refitted on random model subsets; their comparison sets already vary by target.
- C's rubric units (table, 494 common prompts) differ from the mixture units of the other configurations.
- Real setups' strength gaps are not matched; the units span the strength range of the data.

## Code and runs
- `analysis/recovery.py` → `results/analysis/recovery_{auc,select,diag,forms,c_subsets}.csv`
- `analysis/c_subsets.py`, `logs/e20/task_csub.sh`; band and B runs `logs/e20/task_runs.sh`.
