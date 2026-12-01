# Delta selection rule (written 2026-12-01, before any sweep result was seen)

Grid: DELTA in {0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15}. E8 full set (samepair3).
Problems split at random in two halves (seed 0, analysis/samepair.py SAMEPAIR_HALF).

Choose on half 0 only:
- version = "both" (same quality + second judge), measures eo, hspp, roytburg, yang
- keep deltas where every measure has >= 60 comparisons
- pick the delta with the smallest mean over measures of |share where the stronger target reads higher - 0.5|
- ties (within 0.01) -> the smaller delta

Report on half 1 at the chosen delta (share, 95% interval, slope, detection response).
Full-set runs at every delta are shown as the trade-off curve only; not used to choose.
