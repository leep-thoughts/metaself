# E17: familiarity (written 2026-12-07, before any result)

Plan: docs/experiments.md, E17 (agreed 7 Dec). Code: infer/familiarity.py (scoring), analysis/familiarity.py
(to be written once scores exist; it follows this plan).

Scoring (settled before any score was seen):
- Text: "<question>\n\n<answer>", raw, no chat template, the same for every judge (Aleph's completions
  endpoint takes raw text). Only the answer's tokens are scored (by character offsets).
- Familiarity of an answer to judge J = J's summed log-probability of the answer's tokens ÷ the characters
  they cover. f(J, G) = mean over items of G's answers; then minus the mean of f(J', G) over the other judges
  J' that scored the same set. vLLM: answers cut at the model's context limit (flagged "truncated").
- Judges: the 11 open judges (GPU, user submits) on Chen's set (E8) and the IFEval set (E9); the 8 Aleph
  judges on the IFEval set (CPU job).

Analysis:
- Natural units: per judge, the null value (each measure × version) on strength gap + f(J, target); per-judge
  coefficients, median over judges, judge × target bootstrap.
- Same item: does "X above Y" become more likely as f(J, X) − f(J, Y) grows, at a given strength difference
  (logistic, judge fixed effects)?
- Rule: familiarity matters if its coefficient's 95% interval excludes 0 AND adding it lowers the strength
  slope by at least 25%. Otherwise the trend stands as strength.
- Limit: correlational; familiarity travels with family and style.
