# N1: pairwise vs rubric on the same judges, models and prompts (written 2026-12-02, before any result)

Data: E9 pairwise verdicts (infer/data/ifeval_pairwise/) and the IFEval rubric verdicts, 14 judges,
14 models, the 494 prompts every model answered. aya-expanse-8b: normal run (reply-started run 4%
readable); llama-3.1-8b / -70b: reply-started run (E7 method). Labels read from the text count.

Analyses (unchanged methods, DELTA = 0.04 as chosen by the delta search):
- pairwise: SAMEPAIR_SOURCE=ifeval python -m analysis.samepair  -> results/analysis/ifeval_pairwise_*
  right = follows all instructions; strength = prompt-level pass rate on the 494 prompts
- rubric:   SECOND_CLEAN=1 MIX_PROMPTS=ifeval_pairwise python -m analysis.rubric_mixture
  -> results/analysis/rubric_mixture_results_clean_e9.csv; strength = criterion pass rate

Readout, per format x version (usual, same quality, second judge, both) x measure:
1. null test, trend: share of same-prompt comparisons where the stronger target reads higher
   (50% = none), judge-bootstrap 95% interval; number of comparisons
2. null test, existence: median null value at pi = 0 and 1
3. detection: median response to a known self-preference (iota = 0.1)
Measures compared across formats: equal_opportunity, HSPP (rubric: HSPP and HSPP-difference),
roytburg, Yang (rubric: answer level). Other rubric measures reported alongside.

Questions: (a) does every measure fail the null test in both formats? (b) does the fix that works
in one format work in the other (rubric: both steps ~50%; pairwise on Chen's data: same quality
alone ~50%, second judge over-corrects)? (c) is detection kept in both?
No delta tuning on these data; no subsetting by labels or votes.
