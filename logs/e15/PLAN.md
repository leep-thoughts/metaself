# E15: detection with several forms of added self-preference (written 2026-12-07, before any result)

Plan: docs/experiments.md, E15 (agreed 7 Dec). Code: analysis/detect.py (DETECT_FORM, DETECT_SIZE),
used by analysis/samepair.py and analysis/rubric_mixture.py. The defaults (uniform, 0.1) reproduce the
earlier outputs exactly (checked: rubric, one judge, 6,048 rows identical; pairwise push identical on random data).

Datasets: E8 (SAMEPAIR_TAG=samepair3), E9 (SAMEPAIR_SOURCE=ifeval), rubric IFEval (SECOND_CLEAN=1),
rubric HealthBench. Forms × sizes: uniform, close, wrong, concentrated, logodds × {0.02, 0.05, 0.10, 0.20}.

Settled in implementation, before running:
- Close calls, pairwise: the judge's undisturbed item vote (mean over the two orders of P(target) + ½ P(tie)) within 0.2 of 0.5.
- Rubric threshold measures (HSPP-ratio (instance), Yang (answer)) use yes/no flips. Under a masked form, only
  the "not met" verdicts on masked units can flip, with probability equal to the form's push. They are not
  defined under log-odds (left empty).
- The concentrated mask is a fixed random 25% of the target's rows (seed 0).

Readout: response (change ÷ size) per dataset × measure × version × form × size, median over comparisons.
Rules (as in the plan): **blind** if the as-published response < 10% of the uniform one at the same size;
detection **kept** if the response with both steps ≥ 80% of the as-published one.
