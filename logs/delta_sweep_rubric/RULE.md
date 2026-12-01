# Rubric delta selection rule (written 2026-12-01, before any rubric sweep result was seen)

Same as logs/delta_sweep/RULE.md, on analysis/rubric_mixture.py (MIX_DELTA, MIX_HALF; SECOND_CLEAN=1 on IFEval).
Grid: DELTA in {0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15}. Prompts split at random in two halves (seed 0).
Measures: hspp_rub (HSPP-difference), hspp_rub_ratio, hspp_inst_ratio, matched_fail (roytburg), eo_rub, yang_inst.

Choose on half 0 only, separately for
- IFEval "both" (same quality + second judge)
- IFEval "same quality"
- HealthBench "same quality" (no second judge there)
Rule: keep deltas where every measure has >= 60 comparisons; pick the smallest mean over measures of
|share where the stronger target reads higher - 0.5|; ties within 0.01 -> smaller delta.
Report on half 1 at the chosen delta. Full-set runs are the trade-off curve only.
