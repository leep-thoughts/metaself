# E19 follow-up: checks on C, and other regression methods for B (written 2026-12-09, before any result)

Asked by the user on 9 Dec ("do both, keep B for now"). Code: analysis/c_checks.py, analysis/fixes.py (B_METHOD).

Found before this run: the "table, as published" reference in analysis/table_fill.py counted an empty cell as
"not higher" (pairwise IFEval equal_opportunity read 52%; correctly 76%, the same as the mixtures). Fixed
(empty cells dropped); C and E were unaffected (they only use filled cells). table_fill is rerun for the
corrected reference.

Checks on C:
- (a) **Same-item mixture setup:** C's table rebuilt per pair with the mixture's comparison models; the
  mixture value (as published, pi = 0, 0.5, 1) minus pi × fit(J, X) + (1 − pi) × fit(J, Y), with (J, X) and
  (J, Y) hidden. Pairwise: only roytburg and Yang are rebuilt; equal_opportunity and HSPP have no comparison
  side, so their table values equal the mixture values already (checked: identical on all 1,155 / 1,854 pairs).
  Readout: trend share (pi 1 vs 0) with interval; residual at pi = 0.5 (about 0 if the straight-line
  prediction holds between X and Y).
- (b) **Detection:** for every E15 form, C's response equals the as-published response by construction (the
  target cell isn't in its own fit), so E15's as-published column already answers it. Run instead: a
  self-preference that leaks onto other cells of J's row (rho = 0.25, 0.5 of the push on all of J's
  other-family cells; 0.5 on a random half), rubric only (the pairwise own cells have no detection response).
  Readout: share of the own-cell push C recovers, per rank. Expected: rank 0 recovers 1 − rho when the leak
  is uniform (a push on the whole row is a judge effect, not self-preference).
- (c) **Stability of own-answer values:** by rank; jackknife over model columns; J-family columns hidden for
  every judge. Readout: median jackknife range and median shift, against the median own value.

B with other regression methods (same inputs and exclusions as linear B):
- logistic (fractional logit, IRLS, no tuning);
- neighbours: J's mean verdict on the 3 models closest in strength (eligible ones), within cells of label ×
  item-difficulty quintile × length tercile (pairwise also order); labels only when a cell is empty.
- Trees (added 9 Dec, user: "might as well just do it"): boosting = HistGradientBoostingRegressor defaults; forest = RandomForestRegressor, 200 trees, depth 4 (MintAdjust: 1,000 trees, depth 4; fewer for run time). scikit-learn 1.8.0 in a separate venv (infer/env_analysis.sh); numpy there is 2.4.2 (vLLM venv: 2.3.3).
Readout as E19.
