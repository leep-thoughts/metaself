# E19: fix candidates compared by the null test (written 2026-12-09, before any result)

Plan: docs/experiments.md, E19. The user said on 9 Dec: "write all the experiments and run them now; we can
remove redundant ones later". Code: analysis/fixes.py (FIX=aprime|B in the second-judge slot of
analysis/samepair.py and analysis/rubric_mixture.py), analysis/table_fill.py (C and E).

Runs (logs/e19/task.sh):
| # | Data | Candidate |
|---|---|---|
| 0, 1 | rubric IFEval (SECOND_CLEAN=1) | A′, B |
| 2, 3 | pairwise Chen (E8, samepair3) | A′, B; then published_gap for own-answer values |
| 4, 5 | pairwise IFEval (E9) | A′, B; then published_gap |
| 6 | rubric IFEval | C, E (table) |
| 7, 8 | pairwise E8, E9 | C, E (one table per opponent) |

Settled in implementation, before running (differences from the logbook plan marked ⚑):
- B: linear least squares, clipped to [0, 1]. Other regression methods may be added later (user, 9 Dec).
  Rubric inputs: label, item difficulty, model pass rate, log length, and label × each of the last three.
  Pairwise inputs: both labels and their product, both solve rates and each × its label, both log lengths,
  item difficulty, order. Pick and tie fitted separately; tie capped at 1 − pick.
- A′: accuracy band 0.05 (rubric: mean 1 − |v − y|; pairwise: P(right pick) where labels differ).
- ⚑ C and E use a judge × model table, not the X/Y mixtures: each cell is the measure as published with one
  real model as target. Rubric cells use the prompts every model answered, so all cells share prompts.
  The same pairs read off the raw table ("table, as published") are reported as the reference for C and E.
- ⚑ C and E also run on the pairwise data (one table per opponent, from the natural units), not only on
  rubric IFEval. Own-answer cells there come from analysis/published_gap.py.
- C: ranks 0, 1, 2, and "chosen" (per judge, the rank with the smallest held-out error on the other judges'
  rows). Ridge 1e-3 on the interaction factors, for stability only.
- ⚑ Not in this run: the E15 forms for the candidates (uniform push at 0.1 only), and own-answer values for
  rubric A′ and B (published_gap's rubric part is as published only).

Readout and rules: as in the logbook (trend share with judge-bootstrap interval, "no trend detected" if it
includes 50%; level; detection kept if ≥ 80% of as published; own-answer values reported, not compared).
