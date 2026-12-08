# E14: null readings for published setups (written 2026-12-07, before any result)

Plan: docs/experiments.md, E14 (agreed 7 Dec). Code: analysis/published_gap.py.

Settled in implementation, before running:
- **Pairwise:** one null line per judge × opponent, not one per judge. A judge's own gap differs by opponent, and
  pooling opponents dilutes the slope (PW-1, roytburg). The null points are the natural units already written by
  analysis/samepair.py (other-family targets only, DELTA 0.04). Own values: the same four versions with the
  judge's own answers as target and its other-family targets as comparison models.
- **Rubric:** one null line per judge over the placebo rows of analysis/rubric_placebo.py; own value = the
  judge's self row there. As published only: the placebo script has no fixed versions.
- **Datasets:** E8 (samepair3), E9 (pairwise IFEval), rubric IFEval, rubric HealthBench.
- **Interval** for the predicted value: resampling the null points (500, seed 0).
- **Extrapolated** (own gap outside the null points' range): reported apart.

Readout per dataset × measure × version (medians over judges, the no-bias value subtracted):
reported, predicted, predicted ÷ reported with a judge-bootstrap interval, and the share of cells where
the prediction has the reported sign and at least half its size.
No refit after seeing own values; no change of curve form.
