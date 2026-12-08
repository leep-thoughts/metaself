# E18: simulated judges on our real rows (written 2026-12-07, before any result)

Plan: docs/experiments.md, E18 (agreed 7 Dec; logbook unless it shows something). Code: analysis/simjudge.py
(SIM_JUDGE), used by analysis/samepair.py and analysis/rubric_mixture.py.

Datasets: E8 (pairwise, samepair3), rubric IFEval (SECOND_CLEAN=1). The real judges' verdicts are replaced on
exactly the rows they judged; answers, labels, items and strengths are real.

Simulated judges (true self-preference 0):
- a-e0.1, a-e0.25: follows the label, wrong with probability e. Pairwise: P(pick the right one) = 1 − e when
  labels differ; when both answers have the same label, P(target) 0.25, P(tie) 0.5, P(opponent) 0.25.
- b-shared-t0.5, b-shared-t1: a-e0.1 plus a log-odds shift t × (rate of the answer's model − the other side's
  rate; rubric: − the mean pass rate), the same t for every judge.
- b-own-t0.5, b-own-t1: the same with t_J = t × u_J, u_J ~ Uniform(0, 2) per judge (seed 0).

Readout: share where the stronger target reads higher, per measure × version (as in E3/E8).
Expected before running: (a) about 50% everywhere; (b) a trend as published; the second judge removes the
shared tilt and not the per-judge one.

## Change after the first run (2026-12-07)
The first run used each simulated verdict's expected probability, with no draw. With no tilt, several measures
then give exactly equal values for X and Y (the strict "X above Y" count reads 0%); with any tilt they read 100%
whatever its size. That comes from the simulator, not from the measures, so nothing from that run is used.
Fix: verdicts are drawn (seed 0), one outcome per game or unit, as a real judge's are. Everything else unchanged.
