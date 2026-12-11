# E21 · Favour that spreads to models that read like the judge's own (10 Dec)

Asked: the user agreed (10 Dec) to test E20's second assumption, that real self-preference isn't shared with
models similar to J. If it is, a fix that removes what J shares with similar models removes real self-preference too.

- **Spread:** `analysis/leak.py`, LEAK=L. Every judge's verdicts on model G are pushed by L × w(J, G), w = E17
  familiarity clipped at 0 and scaled so the most familiar other-family model gets 1. Applied before any measure
  or fix, so comparison models, B's training data and C's table all carry it. L ∈ {0.025, 0.05} = half or all of
  the planted s = 0.05.
- **Readout:** `analysis/recovery_leak.py`. Planted unit = its value in the spread run + (s − L × w(J, T)) × response,
  so T's total push is s; unplanted unit = the clean value. AUC as E20 (pairs from different judges), and the share
  of s each fix keeps. Judges without familiarity scores (gemma-4-26b, qwen35-122b on IFEval) left out until the
  local scoring is in.
- **Runs:** `logs/e21/task.sh` (14 tasks: rubric today/B/table; Chen today+table/B; E9 today+table/B; × 2 sizes).
- **Limits:** w is a guess at how favour spreads (linear in familiarity, cut at 0); the spread is applied to every
  judge's verdicts in the spread runs, including second judges.
