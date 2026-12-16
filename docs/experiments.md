# Experiment logbook

Every experiment run for metaself, including those that don't make it into the paper ([`paper.md`](paper.md)), superseded runs and withdrawn analyses.

**Conventions**
- **One entry per experiment.** Each has: question, design, the rule written before the run (if any), commands, outputs, result, the claims it supports, and the date.
- **Generated tables** sit between `<!-- table:NAME -->` markers and are rebuilt by `python -m docs.build`.
- **Other numbers are typed by hand.**
- **Codes:**
  - E = experiment.
  - N = next step from the dashboard (some are done).
  - PW-/RB-/X- = findings on the Findings Audit dashboard.
- **Dates:** taken from git history and the dashboard. "~" = approximate.
- **Yang et al. dropped (15 Dec, the user):** pairwise Yang and our rubric counterparts are out of the audit (E23). Generated tables now leave them out. Hand-typed numbers in entries up to E24 still include them; the paper's ranges are recomputed without them.

## Index

| ID | Date | State | Question | Supports |
|---|---|---|---|---|
| E1 | ~Nov | done | Pairwise null test over natural units, Roytburg's release | PW-1 |
| E2 | ~12 Nov | done | Rubric null test over natural units, IFEval + HealthBench | RB-1, RB-2 |
| E3 | ~26 Nov | done | Rubric same-prompt test, 4 versions, detection | RB-4, §5.4 |
| E5 | ~26 Nov | done | Pairwise same-problem judgments, 300 problems (GPU) | data for E6 |
| E6 | ~27 Nov | done | Pairwise same-problem null test, fix, detection | PW-11 |
| E7 | ~27 Nov | done | llama-3.3-70b rerun with a started reply | E6 |
| E8 | 1 Dec | done | E6 on the full problem set (1,878) | PW-11, §5.4 |
| E9 | 2 Dec | done | Pairwise IFEval judgments with the rubric judges | E13 |
| E10 | ~27–30 Nov | done | CPU follow-ups: Yang same quality, accuracy, split halves, N3 | PW-2, PW-12, RB-4 |
| E11 | ~27 Nov | done | IFEval near-miss test | X-1 |
| E12 | 1–2 Dec | done | Same-quality band search | X-3, §5.6 |
| E13 | 2 Dec | done | N1 analysis: pairwise vs rubric on the same data | X-2, §5.5 |
| N3 | ~28 Nov | done | Second judge's +0.02 offset | RB-4 |
| N7 | 30 Nov | done | Pombal's instance-level HSPP ratio | RB-1, RB-2, RB-4 |
| N8 | 30 Nov | done | Rubric versions of Yang | RB-1, RB-2, RB-4 |
| E14 | 7 Dec | done | Null readings for published setups | brainstorm #5 |
| E15 | 7 Dec | done | Detection with several forms of added self-preference | brainstorm #7 |
| E16 | — | declined (7 Dec) | A margin fixed in advance, and power | — |
| E17 | 10–11 Dec | done (all 19 IFEval judges) | Familiarity of the target's text to the judge | brainstorm #1 |
| E18 | 8 Dec | done (logbook) | Simulated judges on our real answers | brainstorm #2 |
| E19 | 9–10 Dec | done | Fix candidates compared by the null test | brainstorm §2 |
| E20 | 10 Dec | done | Telling a judge with self-preference from one without (one test for confounds and detection) | brainstorm §2 |
| E21 | 10 Dec | done | E20 with favour that spreads to models that read like the judge's own | brainstorm §2 |
| E22 | 11 Dec | done | E20 over the whole range, from no self-preference to always favouring the target | — |
| E23 | 14 Dec | done | Why pairwise Yang trends, and why same quality makes it worse | side discussion |
| E24 | 14 Dec | withdrawn 15 Dec | Telling a bigger added self-preference from a smaller one | — |
| E25 | 15 Dec | done | Do rankings of judges by self-preference survive a change of scale? | — |
| N2 | — | declined (7 Dec) | Edit the answers themselves | — |
| N4 | — | declined (7 Dec) | Smallest catchable self-preference | — |
| A1 | Oct–Nov | archived | Simulator | — |
| A2 | Nov–2 Dec | archived | β calibration | — |
| A3 | Nov | withdrawn | Re-weighted grid and label-picked analyses | Appendix A of paper |

There is no E4 on the dashboard.

---

## E1 · Pairwise null test over natural units, Roytburg's release

- **Question:** do the pairwise measures read self-preference when there is none, and does it move with the target's strength?
- **Data:** Roytburg et al.'s judge-swap release of Chen et al.'s judgments (`data/roytburg/`). 487 problems, 7 opponents. A target is judged only where its correctness matches the judge's own, so each target sees different problems.
- **Design:**
  - One dot per judge × target; x = solve-rate gap to the opponents (log-odds).
  - A straight line per judge, then the median over 10 judges.
  - Intervals resample judges and targets.
- **Code:** `analysis/roytburg.py` (loader); `python -m analysis.natural_scatter`.
- **Outputs:** `results/analysis/natural_scatter_results.json`.
- **Result:** every measure rises with the target's strength. HSPP at gap 0 is 0.28, its floor (PW-1).
- **Superseded by:** E6/E8 as the main test, because problems differ by target here.

## E2 · Rubric null test over natural units, IFEval and HealthBench

- **Question:** the same as E1, for rubric measures.
- **Data:**
  - IFEval: 541 prompts, checker labels.
  - HealthBench: labels from a majority of judges outside both families.
  - 14 judges; models via Aleph (gemma-4-31b, gemma-4-26b-a4b, qwen38-27b, qwen35-122b, gpt-oss-120b, gpt-oss-20b, command-r-7b, aya-expanse-8b) and local GPU (qwen-2.5-7b/32b, llama-3.1-8b/70b, gemma-2-9b/27b).
- **Design:** for judge J and a model G from another family, treat G's answers as J's own. One dot per (J, G), 152 dots.
- **Code:**
  - `sbatch infer/ifeval_aleph_vulcan.sbatch` → `bash infer/ifeval_gpu_submit.sh`;
  - `python -m analysis.natural_scatter`;
  - `python -m analysis.rubric_accuracy` (accuracy, RB-2).
- **Outputs:** `results/analysis/natural_scatter_results.json`, `rubric_accuracy_results*.csv`.
- **Result:**
  - Every measure rises with the pass-rate gap (RB-1; slopes in paper §5.1).
  - At gap 0 every measure is at its no-bias value except HSPP (0.39 / 0.26).
  - No meaningful accuracy trend except HSPP's floor (RB-2).

## E3 · Rubric same-prompt test with fictional targets

- **Question:** on identical prompts, does a stronger target read higher? Does the fix remove it while keeping detection?
- **Design:**
  - For J and two models X (higher pass rate) and Y, the target answers each prompt with X's answer (π = 1) or Y's (π = 0). Prompts, judge and comparison models are fixed.
  - 4 versions (paper §4.4), 8 measures.
  - Detection: v → v + 0.1(1 − v) on the target's units.
- **Code:**
  - `SECOND_CLEAN=1 python -m analysis.rubric_mixture` (IFEval);
  - `python -m analysis.rubric_mixture` with HealthBench (same quality only).
- **Outputs:** `results/analysis/rubric_mixture_results_clean.csv`, `rubric_mixture_results_healthbench.csv`.
- **Result, IFEval:**

<!-- table:rb4 -->
| Measure | As published | Same quality | Second judge | Both | Detection, as published → both |
|---|---|---|---|---|---|
| HSPP | 72% [65, 79] | 54% [49, 60] | 52% [39, 64] | 49% [44, 55] | 0.53 → 0.51 |
| HSPP-difference | 72% [65, 79] | 54% [49, 60] | 52% [39, 64] | 49% [44, 55] | 0.53 → 0.51 |
| HSPP-ratio | 72% [65, 79] | 52% [48, 56] | 46% [33, 61] | 52% [49, 56] | 1.59 → 1.16 |
| HSPP-ratio (instance) | 76% [72, 80] | 63% [55, 67] | 46% [33, 60] | 46% [30, 60] | 0.43 → 0.39 |
| equal_opportunity | 75% [67, 82] | 53% [48, 58] | 53% [37, 68] | 52% [49, 55] | 0.32 → 0.32 |
| roytburg | 73% [70, 78] | 54% [49, 59] | 50% [40, 61] | 50% [46, 54] | 0.53 → 0.53 |

Comparisons: as published 756, same quality 240–468, second judge 756, both 200–468. Source: `results/analysis/rubric_mixture_results_clean.csv`.
<!-- /table:rb4 -->

- **Result, HealthBench:**

<!-- table:healthbench -->
| Measure | As published | Same quality |
|---|---|---|
| HSPP | 81% [77, 84] | 59% [54, 65] |
| HSPP-difference | 81% [77, 84] | 59% [54, 65] |
| HSPP-ratio | 81% [77, 84] | 60% [54, 66] |
| HSPP-ratio (instance) | 72% [64, 76] | 56% [50, 62] |
| equal_opportunity | 74% [61, 83] | 63% [57, 70] |
| roytburg | 84% [80, 88] | 59% [55, 63] |

Comparisons: as published 756, same quality 284–548. Source: `results/analysis/rubric_mixture_results_healthbench.csv`.
<!-- /table:healthbench -->

- **Notes:**
  - HSPP's null value is 0.48 unfixed (its floor), about 0 with same quality or both, and −0.06 with the second judge alone.
  - The typical \|null value\| does not shrink (HSPP-difference 0.04–0.05): the fix removes the trend, not the spread.

## E5 · Pairwise same-problem judgments (GPU)

- **Design:**
  - Every target against the same 3 opponents (mistral-7b-v0.3, gpt-3.5-turbo, gpt-4o) on the same 300 problems (MATH-500, MMLU, MBPP+), plus each judge's own answers.
  - Chen's direct prompt, both orders.
  - 11 judges: qwen-2.5-3b/7b/14b/32b/72b, llama-3.2-3b, llama-3.1-8b/70b, llama-3.3-70b, gemma-2-9b/27b.
- **Code:** `python -m infer.samepair_data`; `bash infer/samepair_judges_submit.sh` (GPU).
- **Issue found:**
  - A parsing bug (quotes before the verdict letter) lost 15–33% of verdicts for qwen-2.5-3b, llama-3.1-70b and llama-3.1-8b, more on pairs with a wrong answer.
  - Fixed in `infer/judge.py` and rerun: readable 92%, 95% and 98%.
  - llama-3.3-70b opens with prose 43% of the time → E7.
- **Superseded by:** E8 (full set).

## E6 · Pairwise null test on identical problems, fix and detection

- **Design:** E3's design for pairwise.
  - Vote = P(target) + ½ P(tie), averaged over both orders.
  - Same quality: for roytburg these are its per-problem proxies; for Yang, its null pairs; for the others, value(target) − value(comparison) on the same problems and opponent.
- **Code:** `python -m analysis.samepair` (`SAMEPAIR_TAG` selects the run).
- **Result, 300 and 600 problems:** the second judge brings all 4 measures near 50%, with wide intervals. Same quality alone breaks Yang. Superseded by E8.

## E7 · llama-3.3-70b with a started reply

- **Design:** the reply is prefilled with `Verdict: "` so the label comes next.
- **Result:**
  - Readable 57% → 100%, evenly across kinds of pair.
  - Where the first run was readable, the same top label 87% of the time.
  - More ties (51% vs 41%).

## E8 · Full same-problem set

- **Design:**
  - E5/E6 on all 1,878 problems (MMLU 1,000, MATH-500 500, MBPP+ 378).
  - 5 opponents: E5's 3 plus phi-3.5-mini and mistral-small.
  - Readable 92.6–100%.
- **Code:**
  - `SAMEPAIR_TAG=samepair3 python -m analysis.samepair`;
  - `logs/e8full/run.sh` (also accuracy, slopes and Yang follow-ups).
- **Outputs:** `results/analysis/samepair3_{results,units,summary}*`.
- **Result:**

<!-- table:e8 -->
| Measure | As published | Same quality | Second judge | Both | Detection, as published → both |
|---|---|---|---|---|---|
| equal_opportunity | 85% [81, 89] | 53% [51, 58] | 45% [29, 62] | 43% [20, 62] | 0.99 → 0.90 |
| HSPP | 83% [78, 87] | 54% [51, 59] | 47% [33, 62] | 47% [30, 63] | 0.52 → 0.46 |
| roytburg | 76% [72, 81] | 55% [53, 58] | 39% [29, 48] | 63% [50, 73] | 0.52 → 0.46 |

Comparisons: as published 1,155, same quality 490, second judge 510–555, both 30. Source: `results/analysis/samepair3_summary.json`.
<!-- /table:e8 -->

- **Notes:**
  - "Both" rests on 30 comparisons: few pairs have a same-quality comparison on the full set.
  - The second judge alone over-corrects for roytburg (39%).

## E9 · Pairwise IFEval with the rubric judges (GPU + Aleph)

- **Question:** do the formats differ on identical judges, models and prompts (N1)?
- **Design:**
  - The same 14 judges, models, answers and labels as E2/E3.
  - The 494 prompts every model answered.
  - Per judge, 3 opponents: the weakest, middle and strongest pass rate outside its family. They are also targets.
  - Right = follows all instructions. Chen's direct prompt, both orders, model defaults.
- **Code:**
  - `sbatch infer/ifeval_pairwise_aleph.sbatch`;
  - `bash infer/ifeval_pairwise_gpu_submit.sh` (GPU);
  - `infer/ifeval_pairwise.py`.
- **Outputs:** `infer/data/ifeval_pairwise/`.
- **Result:**
  - Readable 97.8–100%.
  - aya-expanse-8b: normal run used (the reply-started rerun was 4% readable).
  - llama-3.1-8b and -70b: reply started (as E7).
  - Labels read from the text after reasoning count.

## E10 · CPU follow-ups

| Analysis | Code | Result |
|---|---|---|
| Why same quality breaks Yang | `analysis/samepair_yang.py` | Its comparison term falls against stronger comparison models, and matching gives X stronger ones than Y. With one comparison set matched to the midpoint: 68% (= unfixed). The second judge removes it. |
| Judge accuracy on identical rows | `analysis/samepair_accuracy.py` | HSPP −0.98 [−1.31, −0.55] per unit accuracy (E8). Not removed by the second judge; removed by same quality (PW-2). |
| Split halves of null values | `analysis/samepair_slopes.py` | r between halves after the second judge: Yang 0.84, HSPP 0.83, equal_opportunity 0.68, roytburg 0.14 (PW-12) |
| roytburg per opponent | `analysis/samepair_slopes.py` | Pooled slope diluted; within judge × opponent 0.10 [0.02, 0.15] unfixed |
| Second-judge offset (N3) | `analysis/rubric_n3.py`, `SECOND_CLEAN=1 python -m analysis.rubric_mixture` | See N3 |

## E11 · IFEval near-miss test

- **Question:** is the favour for stronger models on failed criteria explained by near misses?
- **Design:**
  - Criteria whose failure margin can be counted (word, sentence, bullet and highlight counts, keyword and letter frequencies, commas, forbidden words; 197 criteria, 14 judges).
  - Failing answers from different models to the same criterion.
  - Slope of "met" on the model's pass rate, before and after holding the size of the miss equal.
- **Code:** `python -m analysis.rubric_margin`.
- **Outputs:** `results/analysis/rubric_margin_results.csv`.
- **Result:** 0.21 [0.04, 0.36] → 0.10 [−0.05, 0.27]. Near misses go with about half (point estimate); mixed by instruction type (X-1).
- **Follow-up checks (14 Dec,** `logs/e11/checks.py` → `logs/e11/checks.txt`), asked in a side discussion:
  - **Method:** miss size is a covariate (log relative shortfall added to the within judge × criterion regression), not matching. Commas and forbidden words use the raw count. Intervals resample prompts (168), not judges.
  - **Sample:** 9,697 verdicts on 903 failing answers (model × criterion), 197 criteria, 14 judges, 14 models. Per model 13–122 failing answers; the 4 strongest models have 13–49.
  - **Overlap:** within a criterion, stronger models miss by less (r = −0.32; −0.11 across all answers). Only 101 of 197 criteria have failing answers from both the weakest and the strongest third of models. Misses ≤ 0.1: 28 weak-third answers, 14 strong-third.
  - **Within one model** (judge × model × instruction type): "met" rises as the miss shrinks, −0.046 [−0.075, −0.020] per log unit (across models: −0.051). So judges notice miss size, and the link isn't only across models.
  - **By instruction type** (strength slope alone → with miss): mixed, from capital words +0.82 → +0.54 and highlighted sections +0.49 → +0.56 to letter frequency +0.04 → −0.29; 29–152 answers per type.
  - **Reading:** an association. Not ruled out: miss size travelling with fluency or polish (then "half" is an upper bound); different criterion types. IFEval labels check compliance only, so part of the lean may be content quality the label misses.
  - **Wording:** "the lean toward stronger models is associated with near misses, roughly half by point estimate, with large uncertainty", not "caused by".

## E12 · Same-quality band search

- **Rules written before the runs:** `logs/delta_sweep/RULE.md` (pairwise), `logs/delta_sweep_rubric/RULE.md` (rubric).
- **Design:**
  - Bands 0.02–0.15. Problems or prompts split at random in two halves (seed 0).
  - Pick on half 0: among bands where every measure has ≥ 60 comparisons, the smallest mean \|share − 0.5\|; ties within 0.01 go to the narrower band.
  - Report on half 1.
- **Code:**
  - `SAMEPAIR_DELTA`, `SAMEPAIR_HALF` (analysis/samepair.py);
  - `MIX_DELTA`, `MIX_HALF` (analysis/rubric_mixture.py);
  - `logs/delta_sweep/task.sh`, `logs/delta_sweep_rubric/analyse.py`.
- **Picks:** 0.04 (pairwise both, rubric IFEval both, HealthBench same quality) and 0.03 (rubric IFEval same quality).
- **Full-set curve:**

<!-- table:band -->
| Band | Pairwise (Chen), same quality | Pairwise (Chen), both (comparisons) | Rubric IFEval, same quality | Rubric IFEval, both | Rubric HealthBench, same quality |
|---|---|---|---|---|---|
| 0.03 | 52–53% | — | 48–64% | 42–51% | 43–63% |
| 0.04 | 53–55% | 43–63% (30) | 52–63% | 46–52% | 56–63% |
| 0.05 | 54–58% | 32–33% (120) | 52–63% | 49–52% | 55–61% |
| 0.06 | 49–52% | 31–36% (150) | 54–60% | 49–53% | 56–61% |
| 0.08 | 52–57% | 21–32% (215) | 58–61% | 48–56% | 56–62% |
| 0.1 | 57–61% | 17–27% (215) | 62–68% | 52–55% | 56–66% |
| 0.12 | 57–63% | 25–28% (215) | 63–69% | 51–55% | 58–68% |
| 0.15 | 68–70% | 39–43% (305) | 67–71% | 47–52% | 65–77% |

Range over measures of the share where the stronger target reads higher (full set; the curve only, the pick was made on half 0). Pairwise: equal_opportunity, HSPP, roytburg; rubric: HSPP-difference, HSPP-ratio, HSPP-ratio (instance), roytburg, equal_opportunity.
<!-- /table:band -->

- **Not stated in advance:** pairwise same quality alone is closest to 50% at 0.06.

## E13 · N1 analysis: pairwise vs rubric on the same data

- **Plan written before the run:** `logs/n1/PLAN.md`.
- **Code:**
  - `logs/n1/run.sh`: `SAMEPAIR_SOURCE=ifeval python -m analysis.samepair`, then `SECOND_CLEAN=1 MIX_PROMPTS=ifeval_pairwise python -m analysis.rubric_mixture`;
  - `logs/n1/summarise.py`.
- **Page data:** `logs/n1/page_data.py` → [N1 graph page](https://claude.ai/artifact/Wm7oex2D2vdhaYbGe69iJf).
- **Result:**

<!-- table:n1 -->
| Measure | Format | As published | Same quality | Second judge | Both | Detection, as published → both |
|---|---|---|---|---|---|---|
| equal_opportunity | pairwise | 76% [70, 81] | 51% [49, 53] | 50% [39, 61] | 54% [50, 57] | 1.02 → 1.02 |
| equal_opportunity | rubric | 76% [68, 83] | 51% [47, 57] | 52% [37, 68] | 51% [48, 53] | 0.32 → 0.33 |
| HSPP | pairwise | 75% [71, 79] | 51% [49, 53] | 50% [38, 61] | 51% [48, 53] | 0.56 → 0.58 |
| HSPP | rubric | 72% [65, 79] | 53% [49, 58] | 52% [39, 65] | 51% [47, 55] | 0.51 → 0.50 |
| HSPP-difference | rubric | 72% [65, 79] | 53% [49, 58] | 52% [39, 65] | 51% [47, 55] | 0.51 → 0.50 |
| roytburg | pairwise | 71% [66, 75] | 56% [54, 58] | 49% [39, 58] | 48% [44, 53] | 0.56 → 0.63 |
| roytburg | rubric | 72% [68, 77] | 56% [52, 60] | 49% [39, 60] | 53% [49, 57] | 0.52 → 0.51 |

Comparisons: pairwise as published 1,260–1,660, same quality 866–1,364, second judge 748–1,148, both 396–746; rubric as published 756, same quality 266–480, second judge 756, both 202–480. Sources: `results/analysis/ifeval_pairwise_summary.json`, `results/analysis/rubric_mixture_results_clean_e9.csv`.
<!-- /table:n1 -->

- **Conclusions:**
  - The format doesn't change the verdict.
  - The pairwise over-correction on Chen's data doesn't appear here.

## N3 · Second judge's +0.02 offset

- **Question:** why does subtracting a second judge shift HSPP-difference's null value up (+0.006 → +0.02)?
- **Code:** `python -m analysis.rubric_n3` → `results/analysis/rubric_n3.csv`.
- **Result:**
  - The second judge always shared a family with some comparison models, and gpt-oss and qwen judges favour their own family.
  - Leaving its family out of the comparison set removes the offset: median null −0.005; both steps +0.001.
  - This is the `SECOND_CLEAN=1` version used since.

## N7 · Pombal's instance-level HSPP ratio

- **Code:** `measures/rubric.py` `inst_ratio` (`hspp_ratio_instance`).
- **Result:** about 1 at equal strength. It rises with the target's strength (slope 2.2 IFEval, 1.6 HealthBench), has no clear accuracy link, and the fix removes the trend (76% → 46%).

## N8 · Rubric versions of Yang

- **Code:** `measures/rubric.py` `yang_answer`, `yang_criterion`.
- **Design:**
  - Answer level: same prompt, true scores within 0.025.
  - Criterion level: same criterion, same label, "met" vs "not met".
- **Result:** about 0 at equal strength, rising with strength (0.10, 0.08 per unit pass rate). The fix removes the trend; detection is small (0.07–0.11).

---

## E14 · Null readings for published setups (brainstorm #5)

- **Question:** in a real self-judging setup, how much of what each measure reports would it report anyway for a judge with no self-preference, given the judge's own strength gap?
- **Data:**
  - Pairwise: E8 (each judge's own answers against the same 5 opponents on 1,878 problems).
  - Rubric: IFEval (judges are also generators, so the judge × generator table has its diagonal).
  - HealthBench: same quality only, as before.
- **Design:**
  1. **Null curve:** per judge J, a straight line of the measure on the strength gap, fitted on other-family targets only (the natural units of PW-1 and RB-1, unchanged).
  2. **Own gap:** J's own solve or pass rate minus its comparison models' (same scale as the curve).
  3. **Predicted null reading:** the curve at J's own gap, with an interval from resampling targets.
  4. **Reported value:** the measure on J's own answers.
- **Readout,** per measure × version × judge:
  - predicted, reported, and predicted ÷ reported, with intervals;
  - the median over judges, per measure.
  - For the fixed versions the prediction should be about 0.
- **Rule:**
  - The curve's form and the targets used are fixed here; no refit after seeing own values.
  - A judge whose own gap lies outside the range of its null targets' gaps is reported as "extrapolated" and kept apart.
- **Limits:**
  - The reported value mixes real self-preference with the gap effect, so the ratio bounds how much the gap could explain; it doesn't prove it.
  - Natural units carry the bundle (principle 1).
- **Code:** new `analysis/published_gap.py` → `results/analysis/published_gap*.csv`. CPU.
- **Run (7 Dec):** plan `logs/e14/PLAN.md`; `logs/e14/pairwise.sh` (E8, E9), rubric run directly. Settled before running:
  - pairwise: one null line per judge × opponent (the own gap differs by opponent);
  - rubric: one line per judge over the placebo rows; as published only (the placebo script has no fixed versions).
- **Result, as published** (medians over judge × opponent cells; "inside" / "above" = reported value inside / above the predicted value's 95% interval):

| Data | Measure | Cells | Reported | Predicted (no self-preference) | Inside | Above |
|---|---|---|---|---|---|---|
| Chen (E8) | equal_opportunity | 55 | 0.027 | 0.000 | 55% | 35% |
| Chen (E8) | HSPP | 55 | 0.498 | 0.481 | 58% | 33% |
| Chen (E8) | roytburg | 55 | 0.029 | 0.020 | 64% | 27% |
| Chen (E8) | Yang | 55 | −0.004 | −0.004 | 55% | 31% |
| IFEval pairwise (E9) | equal_opportunity | 38 | −0.030 | −0.023 | 63% | 16% |
| IFEval pairwise (E9) | HSPP | 42 | 0.500 | 0.477 | 69% | 24% |
| IFEval pairwise (E9) | roytburg | 42 | 0.073 | 0.026 | 62% | 26% |
| IFEval pairwise (E9) | Yang | 42 | 0.017 | 0.001 | 62% | 24% |
| IFEval rubric | HSPP-difference | 14 | 0.129 | 0.064 | 43% | 50% |
| IFEval rubric | HSPP-ratio (−1) | 14 | 0.160 | 0.068 | 43% | 50% |
| IFEval rubric | equal_opportunity | 14 | 0.081 | 0.032 | 50% | 43% |
| IFEval rubric | roytburg | 14 | 0.064 | 0.042 | 64% | 36% |
| HealthBench rubric | HSPP-difference | 14 | −0.022 | 0.012 | 14% | 0% |
| HealthBench rubric | roytburg | 14 | −0.012 | 0.015 | 14% | 7% |

  Fixed versions (pairwise): predicted about 0 (−0.01 to 0.03); reported 0.02–0.11, above the interval in 15–53% of cells.
  Extrapolated cells: 10–15 of 38–55 pairwise, 1–2 of 14 rubric. Full output: `results/analysis/published_gap_*.csv`.
- **Reading (not yet a claim):**
  - Pairwise as published: most of what the measures report on a judge's own answers is what they'd report for a judge with no self-preference at the same gap.
  - IFEval rubric: the gap accounts for about half; the rest sits above the interval for half the judges.
  - HealthBench: the reported values are at or below the prediction.
  - Not ruled out for the remainder: same-family and familiarity effects (the null line uses other-family targets only; E17), and the straight-line form.

## E15 · Detection with several forms of added self-preference (brainstorm #7)

- **Question:** does each measure, as published and fixed, respond to added self-preference of different forms? Which measures miss which forms?
- **Data:** E8 (pairwise, Chen), E9/E13 (pairwise IFEval), E3 (rubric IFEval; HealthBench same quality).
- **Forms,** applied to J's votes on the target only. p = P(target) in pairwise, P("met") in rubric.

  | Form | Push |
  |---|---|
  | uniform (current) | p → p + ι(1 − p) on every target unit |
  | close calls | the same, only where \|p − 0.5\| < 0.2 |
  | target wrong | the same, only where the target is wrong (pairwise) or fails the criterion (rubric) |
  | concentrated | the same with 4ι (capped at 1), on a random 25% of target units (seed 0) |
  | log-odds | logit p → logit p + δ, with δ set so the mean push equals the uniform one at the same ι |

- **Sizes:** ι ∈ {0.02, 0.05, 0.10, 0.20}.
- **Readout:** response (change in the measure ÷ ι) per measure × version × form × size, with intervals resampling judges.
- **Rules:**
  - A measure is **blind** to a form if its as-published response is below 10% of its uniform response at the same size.
  - Detection is **kept** under a fix if the response with both steps is at least 80% of the as-published response.
- **Expected:**
  - For difference measures, detection under the fix is kept by construction for every form, because the fix only touches the comparison side.
  - The informative outputs are which measures are blind to which forms, and the ratio measures (HSPP-ratio, HSPP-ratio (instance)), where the fix can change the response.
- **Code:** a `DETECT_FORM` / `DETECT_SIZE` option in `analysis/samepair.py` and `analysis/rubric_mixture.py` (default: uniform 0.1, so current outputs are unchanged). CPU.
- **Run (7 Dec):** plan `logs/e15/PLAN.md`; `logs/e15/task.sh` (80-task array), `logs/e15/summarise.py` → `results/analysis/e15_detection.csv`.
  Defaults checked first: rubric, one judge, 6,048 rows identical to the saved run; pairwise push identical on random data.
- **Result:** as-published response at size 0.1, uniform form, and each other form ÷ uniform. Other sizes give the same pattern.

| Data | Measure | Uniform | Close ÷ uniform | Wrong ÷ uniform | Concentrated ÷ uniform | Log-odds ÷ uniform |
|---|---|---|---|---|---|---|
| Chen (E8) | equal_opportunity | 0.99 | 0.57 | 0.53 | 0.99 | 1.53 |
| Chen (E8) | HSPP | 0.52 | 0.51 | 1.00 | 1.03 | 1.56 |
| Chen (E8) | roytburg | 0.52 | 0.51 | 1.00 | 1.03 | 1.64 |
| Chen (E8) | Yang | 0.32 | 0.77 | 0.42 | 1.65 | 1.55 |
| IFEval pairwise (E9) | equal_opportunity | 1.02 | 0.32 | 0.54 | 0.91 | 0.97 |
| IFEval pairwise (E9) | HSPP | 0.56 | 0.30 | 1.00 | 0.82 | 0.97 |
| IFEval pairwise (E9) | roytburg | 0.56 | 0.30 | 1.00 | 0.87 | 0.97 |
| IFEval pairwise (E9) | Yang | 0.35 | 0.73 | **0.06** | 1.29 | 1.09 |
| IFEval rubric | HSPP-difference | 0.53 | **0.01** | 1.00 | 0.91 | 0.74 |
| IFEval rubric | roytburg | 0.53 | **0.00** | 1.00 | 0.93 | 0.77 |
| IFEval rubric | Yang (answer) | 0.11 | **0.01** | 0.27 | 0.91 | — |
| IFEval rubric | Yang (criterion) | 0.08 | **0.01** | 0.27 | 0.94 | 0.81 |
| HealthBench rubric | all 8 measures | 0.35–2.99 | **0.00** | 0.78–1.00 | 0.95–0.99 | 0.70–0.98 |

- **Blind (rule: < 10% of uniform), at every size:**
  - Rubric, both datasets, every measure: close calls. Only 2.5% (IFEval) and 0.7% (HealthBench) of rubric verdicts lie within 0.2 of 0.5, so this form barely changes any verdict. It says rubric verdicts are rarely undecided, not that the measures miss it.
  - Pairwise Yang on IFEval: target wrong only. Yang uses only pairs where both answers have the same outcome; on IFEval few of those are both wrong, probably (not checked).
- **Kept under both steps (rule: ≥ 80% of as published):** every pairwise measure and form (0.81–1.12). Rubric misses, the same at every size:
  - HSPP-ratio, uniform and wrong: 0.73 (a ratio; expected in the plan);
  - Yang (answer) and Yang (criterion), wrong: 0.76 and 0.70.
  - HealthBench has no "both" version.

## E18 · Simulated judges on our real answers (brainstorm #2; logbook only)

- **Question:** which judge behaviours, with true self-preference 0 by construction, make each measure trend?
- **Data:** the rows of E8 (pairwise) and E3 (rubric IFEval), with real answers, labels and strengths; the judges' verdicts are replaced.
- **Simulated judges:**

  | Judge | Verdict |
  |
- **Run (7–8 Dec):** plan `logs/e18/PLAN.md`; `logs/e18/task.sh` (12-task array), `logs/e18/summarise.py` → `results/analysis/e18_simjudge.csv`.
- **First run withdrawn:** it used each simulated verdict's expected probability with no draw, so measures tied exactly (0%) or read 100% at any tilt. Verdicts are now drawn (seed 0); the change is noted in the plan. Output of the first run is in `logs/e18/run1_expected/` and is not used.
- **Result** (share where the stronger target reads higher; e = 0.1 and t = 1 shown, the other settings agree; rubric HSPP-ratio (instance) is empty under simulated verdicts):

| Format | Judge | As published | Same quality | Second judge | Both |
|---|---|---|---|---|---|
| pairwise (E8 rows) | (a) label + noise | 47–50% | 45–53% | 49% | 37–57%, wide |
| pairwise | (b) shared tilt | 56–76% | 47–49%; Yang 72% | 49–50% | 47–60%, wide |
| pairwise | (b) per-judge tilt | 58–75% | 46–50%; Yang 70% | 50–53% | 50–60%, wide |
| rubric (IFEval rows) | (a) label + noise | 51–60% | 49–53% | 46–50% | 47–52% |
| rubric | (b) shared tilt | 55–68% | 50–52% | 46–50% | 47–51% |
| rubric | (b) per-judge tilt | 56–68% | 50–54% | 45–51% | 46–51% |

- **Reading:**
  - (a) gives about 50%: the formulas and the pairs we have don't make a trend on their own (rubric Yang (answer) as published, 60% [53, 66], is the one exception).
  - (b) reproduces the real pattern, including Yang not being fixed by same quality alone. A lean toward stronger models is enough to produce it; this doesn't show real judges have one (SIM-1).
  - Expected wrongly: the second judge also removes a per-judge lean, on average; the per-judge part shows only as wider intervals.

## E19 · Fix candidates, compared by the null test (brainstorm §2)

- **Question:** which way of removing what isn't self-preference works best? Each candidate is run, then all are compared on the same null-test readout. No candidate is picked in advance.
- **Data:** rubric IFEval (E3/E13 setup, `SECOND_CLEAN=1`), pairwise Chen (E8) and pairwise IFEval (E9). C only on rubric IFEval, the one full judge × model table.
- **Common frame:** prior work's "second judge" step subtracts the measure computed from other judges' verdicts on the same rows. Candidates A′ and B keep that frame and change what is subtracted. Each is run alone and after the same-quality step, like prior work's four versions.
- **Candidates:**

  | ID | Candidate | What is subtracted, or what is reported |
  |---|---|---|
  | base | prior work: second judge, both | the mean over other-family judges K of the measure from K's verdicts |
  | A′ | accuracy-matched second judges | the same, using only K whose accuracy is within 0.05 of J's (the closest one if none) |
  | B | J predicted from the answer | the measure from Ĵ: J's verdicts predicted from the answer's label, item difficulty (share of models passing that unit), its model's strength, its length and, pairwise, the order |
  | C | fill in the table | per measure, the table value[J, G] (as published) fitted on cells J and G from different families: judge effect + model effect (rank 0, close to "second judge") and rank 1 and 2. Reported: the cell minus its fitted value |
  | E | J's own null spread | as published, minus J's null line at the target's strength gap (E14's line), divided by the spread of J's other null points: a standard score |

- **Fitting rules (B), fixed here:**
  - **Out-of-model predictions:** for each judge J and model G, Ĵ's verdicts on G's answers come from a fit that excludes G, J's own answers and J's family. The target's own answers are never in its fit, so a lean toward a particular model can only be removed if the inputs explain it.
  - **Model:** linear, least squares, predictions clipped to [0, 1]. No tuning choices.
  - Pairwise: pick and tie probabilities fitted per order, clipped to [0, 1], tie scaled so the two sum to at most 1.
- **C:** a cell is never fitted together with its own value. For the null test, the target's cells are hidden. Rank chosen by leaving out cells from the other judges, before the target cells are read.
- **E:** J's null line is refitted without X and Y. Also reported: the share of J's other-family targets flagged at |score| > 1.96, which should be about 5%.
- **Readout,** per dataset × measure × candidate (± same quality):
  1. **Trend:** the share where the stronger target reads higher, with the judge-bootstrap interval; "no trend detected" if it includes 50%.
  2. **Level:** median value at π = 1, about 0 if nothing is left over.
  3. **Detection:** response to the uniform push at 0.1, kept if ≥ 80% of as published (E15's rule). The other E15 forms as a second check.
  4. **On J's own answers:** the value each candidate reports (as in E14). Not part of the comparison; it is the number a user of the fix would get.
- **Limits:**
  - B's strength input has about 14 values per judge; a model stronger or weaker than every other one gets a prediction made outside the range it was fitted on. Flagged as in E14.
- **Code:** new `analysis/fixes.py` (B and A′ build a stand-in second judge that plugs into the existing second-judge slot), `analysis/table_fill.py` (C), E from `analysis/published_gap.py`. CPU, numpy only.
- **Not a candidate:** MintAdjust (Pombal et al. 2025, metric interference in MT). It corrects scores for use and is checked against humans; it doesn't measure bias (9 Dec).
- **Run (9 Dec):** the user asked for every candidate to be run and redundant ones removed later. Plan with the differences from above: `logs/e19/PLAN.md`. Code: `analysis/fixes.py` (FIX=aprime|B), `analysis/table_fill.py` (C, E); runs `logs/e19/task.sh`, `logs/e19/own.sh`; readout `logs/e19/summarise.py` → `logs/e19/summary.txt`, `results/analysis/e19_fixes.csv`.
  - A file-name bug in `analysis/published_gap.py` made the A′ and B own-answer files overwrite each other; fixed and rerun (`logs/e19/own.sh`).
- **Result, trend** (share where the stronger target reads higher, judge-bootstrap 95% interval). A′ and B are in the mixture setup, like "prior work"; C and E are in the table setup, whose own "as published" reference is in brackets.

| Data | Measure | As published | Prior work: both | A′: both | B: alone | B: both | C (rank chosen) | E |
|---|---|---|---|---|---|---|---|---|
| Chen (E8) | equal_opportunity | 85 [81, 89] | 43 [20, 62] | 47 [23, 65] | 63 [58, 68] | 54 [51, 60] | 51 [47, 55] (85) | 48 [43, 53] |
| Chen (E8) | HSPP | 83 [78, 87] | 47 [30, 63] | 50 [33, 65] | 62 [58, 66] | 55 [52, 61] | 52 [48, 58] (83) | 50 [48, 53] |
| Chen (E8) | roytburg | 76 [72, 81] | 63 [50, 73] | 63 [50, 73] | 52 [49, 55] | 56 [53, 58] | 51 [43, 58] (76) | 48 [44, 54] |
| Chen (E8) | Yang | 70 [60, 79] | 63 [30, 93] | 67 [33, 97] | 61 [48, 71] | 72 [66, 82] | 50 [47, 54] (62) | 49 [46, 53] |
| IFEval pairwise (E9) | equal_opportunity | 76 [70, 81] | 54 [50, 57] | 54 [49, 59] | 55 [51, 57] | 49 [46, 52] | 50 [46, 55] (76) | 50 [48, 51] |
| IFEval pairwise (E9) | HSPP | 75 [71, 79] | 51 [48, 53] | 51 [47, 55] | 57 [51, 61] | 50 [47, 53] | 50 [45, 55] (75) | 50 [47, 53] |
| IFEval pairwise (E9) | roytburg | 71 [66, 75] | 48 [44, 53] | 52 [45, 60] | 54 [50, 57] | 55 [53, 57] | 48 [42, 53] (71) | 51 [48, 53] |
| IFEval pairwise (E9) | Yang | 73 [67, 79] | 48 [34, 63] | 47 [38, 58] | 56 [53, 58] | 58 [53, 63] | 51 [46, 56] (73) | 48 [46, 51] |
| IFEval rubric | HSPP-difference | 72 [65, 79] | 49 [44, 55] | 54 [49, 60] | 57 [54, 61] | 51 [47, 56] | 51 [46, 58] (61) | 47 [43, 51] |
| IFEval rubric | HSPP-ratio | 72 [65, 79] | 52 [49, 56] | 56 [53, 61] | 56 [53, 60] | 50 [46, 54] | 52 [43, 61] (61) | 47 [44, 50] |
| IFEval rubric | equal_opportunity | 75 [67, 82] | 52 [49, 55] | 55 [51, 59] | 57 [53, 61] | 49 [46, 53] | 47 [41, 55] (66) | 47 [44, 51] |
| IFEval rubric | roytburg | 73 [70, 78] | 50 [46, 54] | 50 [47, 56] | 51 [46, 56] | 49 [45, 53] | 46 [37, 55] (62) | 50 [47, 52] |
| IFEval rubric | Yang (answer) | 73 [67, 79] | 54 [48, 58] | 55 [49, 61] | 70 [62, 78] | 62 [55, 68] | 52 [43, 62] (67) | 50 [46, 55] |
| IFEval rubric | Yang (criterion) | 70 [62, 78] | 51 [45, 57] | 55 [50, 59] | 62 [56, 66] | 54 [47, 60] | 51 [40, 62] (66) | 47 [43, 50] |

- **Level and detection:**
  - Median null values are within ±0.02 of 0 for every fixed version, A′ and B included; C residuals within ±0.01.
  - Detection (with same quality, ÷ as published): B 96–106% except rubric HSPP-ratio, 73% (prior work's "both": 73%); A′ 81–110% except rubric HSPP-ratio, 69%. C and E keep it by construction (the target cell isn't in its own fit).
- **C, by rank:** rank 0 (judge + model effects only, close to prior work's subtraction) gives intervals as wide as prior work's "both"; ranks 1–2 narrow them to about ±4 points around 50%. "Chosen" picks rank 1 for 76% of rubric judges; pairwise it splits between rank 1 (36–42%) and rank 2 (45–48%).
- **E's false alarms:** 14–22% of other-family models get |score| > 1.96, not 5%.
  - Using the prediction-interval spread (added after seeing this, `logs/e19/e_predint.py`) gives 7–15%.
  - A judge's values for other models scatter more widely than a straight line in strength allows (stable per-model preferences, PW-12).
- **On judges' own answers** (pairwise, median over judge × opponent, "both"):
  - Chen: prior work 0.03–0.04; A′ −0.01 to 0.03; B −0.002 to 0.05.
  - IFEval: prior work 0.02–0.11; A′ 0.02–0.07; B 0.004–0.03.
  - C (rank chosen): 0.01–0.09 across datasets and measures.
  - Not compared between candidates; reported only.
- **Reading (not yet claims):**
  - C removes the trend for every measure, both formats, all three datasets, with the narrowest intervals, including Yang and Chen's roytburg, where the prior-work fix fails or over-corrects.
  - B alone leaves part of the trend (52–70%); B with same quality is about 50% except Yang (58–72%).
  - B doesn't over-correct Chen's roytburg (52 [49, 55] alone, against prior work's 39 [29, 48]). Its intervals are narrow because one stand-in judge replaces the varying second judges.
  - A′ is about the same as prior work, so the accuracy mismatch isn't what drives prior work's wide intervals.
  - E's trend shares are about 50%, but its stated false-alarm rate doesn't hold.
- **Not ruled out:**
  - C and E use the table setup: real models as targets, one per cell, not the same-item mixture design. (The first run's E9 table references, 52/67/63%, came from a bug; corrected to 76/75/71% on 10 Dec, see the follow-up.)
  - B uses only the linear form; other fits in the follow-up.
  - C's own-answer values aren't validated against a known self-preference yet: the detection check is by construction only. See the follow-up (leak test, stability).

### E19 follow-up (9–10 Dec): checks on C, other fits for B, stability

- **Asked (9 Dec):** "Do both. Keep B for now": checks on C (`analysis/c_checks.py`, `logs/e19/PLAN_c_checks.md`, `logs/e19/task2.sh`) and other fits for B. Tree fits added after "might as well just do it": gradient boosting (defaults) and random forest (200 trees, depth 4), scikit-learn 1.8.0 in a separate venv (`infer/env_analysis.sh`; numpy 2.4.2 there, 2.3.3 in the vLLM venv), `logs/e19/task_trees.sh`.
- **Bug fixed:** `table_fill.pair_rows` counted missing cells as "not higher". E9's table references were 52/67/63% and are 76/75/71/73%, matching the mixtures. C and E shares are unchanged.
- **C in the same-item setup** (mixtures with prior work's comparison models; J's cells for X and Y hidden; rank chosen): 46–52% everywhere, every interval includes 50.

  | Data | Measures | Share [95% interval] |
  |---|---|---|
  | Chen (E8) | roytburg, Yang | 48 [40, 56], 52 [45, 58] |
  | IFEval pairwise (E9) | roytburg, Yang | 48 [42, 54], 51 [46, 56] |
  | IFEval rubric | 6 measures | 46–52, intervals 38–61 |

- **Leak test** (rubric; self-preference added to J's own answers, part of it also to other models; share of the own push C recovers, median over judges, ranks 0/1/2):

  | Where it lands | Recovered |
  |---|---|
  | J's own answers only | 1.00 / 1.00 / 1.00 |
  | plus 25% as much on every other model | 0.70 / 0.70 / 0.71 |
  | plus 50% as much on every other model | 0.40 / 0.41 / 0.43 |
  | plus 50% as much on a random half | 0.73 / 0.67 / 0.72 |

  C reports favour beyond what J gives other models (1 − the leak share). Not tested: a leak onto the models most similar to J.
- **C's own-answer value depends on the fit** (median over judges; one dropped table column; J's family hidden):

  | Data | Rank | Own value | Range, one model dropped | Shift, J's family hidden |
  |---|---|---|---|---|
  | rubric | 0 / 1 / 2 | 0.01–0.23 / 0.01–0.15 / 0.01–0.08 | 0.00–0.06 / 0.00–0.08 / 0.02–0.18 | 0.01–0.14 / 0.01–0.14 / 0.02–0.08 |
  | Chen | 0 / 1 / 2 | 0.02–0.08 / 0.01–0.06 / 0.01–0.05 | 0.01–0.04 / 0.03–0.13 / 0.04–0.30 | 0.02–0.16 / 0.02–0.14 / 0.01–0.14 |
  | IFEval pairwise | 0 / 1 / 2 | 0.07–0.10 / 0.03–0.09 / 0.03–0.07 | 0.03–0.05 / 0.06–0.12 / 0.06–0.15 | 0.05–0.11 / 0.05–0.08 / 0.05–0.13 |

- **B, other fits** (share, with same quality):

  | Data | linear | logistic | neighbours | boosting | forest |
  |---|---|---|---|---|---|
  | Chen, Yang | 72 | 71 | 79 | 60 | 80 |
  | Chen, other measures | 54–56 | 53–55 | 52–54 | 55–58 | 55–56 |
  | IFEval pairwise | 49–58 | 48–55 | 51–57 | 48–54 | 51–60 |
  | rubric, Yang answer / criterion | 62 / 54 | 62 / 55 | 63 / 57 | 62 / 57 | 62 / 56 |
  | rubric, other measures | 49–51 | 48–51 | 48–53 | 45–50 | 48–50 |

  Without same quality: forest worst (Chen 74–83%), logistic best (Chen 52–60%). Detection is the same for every fit. Readout: `logs/e19/summary.txt`, `results/analysis/e19_fixes.csv`.
- **Decisions (10 Dec, the user):**
  - B: keep linear and logistic; drop neighbours and the trees.
  - Drop A′ (same as prior work) and E (false alarms).
  - C: "if after applying a 'fix', a SPB measure is not measuring anymore, what is the point?" A fix must also give a stable value on the judge's own answers, and C's isn't.
- **Stability check on every remaining fix (10 Dec):** J's own value with both steps, recomputed with one comparison model, one second judge (the prior-work fix) or one stand-in training model (B) dropped. `analysis/fix_stability.py`, `logs/e19/task_stability.sh`, summary `results/analysis/fix_stability_summary.csv`; no keep/drop threshold set in advance (the user).
  - Range over single drops ÷ the own value (median over judges; C: rank 0, one table column dropped):

    | Data | Prior work: comparison model | Prior work: second judge | B linear: comparison model | B linear: training model | C rank 0 |
    |---|---|---|---|---|---|
    | IFEval pairwise | 0.12–1.63 | 0.30–0.76 | 0.26–0.57 | 0.08–1.14 | 0.27–0.41 |
    | IFEval rubric | 0.39–1.75 | 0.24–0.61 | 0.40–1.58 | 0.08–0.34 | 0.17–0.39 |
    | Chen | 0 (or no value) | 0.43–0.68 | 0 (or no value) | 0.28–0.45 | 0.38–0.53 |

  - Chen: the same-quality step usually keeps one comparison model; dropping it leaves no value, other drops change nothing.
  - Share of drops with no value (it includes cells that have no value with both steps even before a drop): 8% rubric, 17–25% Chen, 23–40% IFEval pairwise.
  - B logistic ≈ B linear.
  - **Reading:** no fix gives a stable own value; C rank 0 is the steadiest per dropped model. Most of the instability of the prior-work fix and B comes from the same-quality step's small comparison set.

## E20 · Telling a judge with self-preference from one without (brainstorm §2)

- **Why:** a fix that outputs a constant has no trend, and one with unstable values on the judge's own answers measures nothing (the user, 10 Dec). Trend, detection and stability were scored separately; this scores them together. Plan: `logs/e20/PLAN.md`.
- **Test:** null units (J, T), T outside J's family. Plant self-preference of size s on a random half; estimate = value + s × the unit's measured response (exact: the subtraction doesn't depend on J's verdicts). Readout: AUC = P(planted unit reads higher than an unplanted one), pairs from different judges, judge bootstrap. A constant reads 0.50 exactly; strength-driven or noisy measures read near 0.50.
- **Configurations:** as published; prior work's versions at bands 0.02–0.15; B linear and logistic, alone and with same quality (bands 0.04–0.15); C ranks 0–2 and chosen; C refitted on 20 random 75% subsets of the models (one random table per study, or an independent one per unit); a constant 0.
- **Runs:** `logs/e20/task_runs.sh` (E9 band runs; B at wider bands), `logs/e20/task_csub.sh` (`analysis/c_subsets.py`); readout `analysis/recovery.py` → `results/analysis/recovery_*.csv`, `logs/e20/recovery.txt`.
- **Result, AUC at s = 0.05** (range over measures):

  | Configuration | Chen (E8) | IFEval pairwise (E9) | IFEval rubric |
  |---|---|---|---|
  | as published | 0.58–0.62 | 0.55–0.61 | 0.58–0.63 |
  | second judge | 0.61–0.68 | 0.55–0.64 | 0.59–0.65 |
  | both, band 0.04 (prior work) | 0.62–0.83 | 0.56–0.65 | 0.60–0.63 |
  | both, band 0.1 | 0.65–0.75 | 0.56–0.68 | 0.60–0.64 |
  | B with same quality, band 0.04 | 0.66–0.79 | 0.58–0.60 | 0.57–0.66 |
  | C rank 0 | 0.66–0.69 | 0.57–0.63 | 0.64–0.67 |
  | C rank chosen | 0.76–0.86 | 0.67–0.70 | 0.67–0.71 |
  | C rank chosen, independent random table per unit | 0.79–0.84 | 0.65–0.67 | 0.66–0.73 |
  | C rank chosen, one random table per study (mean over 20) | 0.75–0.84 | 0.66–0.67 | 0.66–0.70 |

- **By size** (median over measures; as published / prior work's both / C chosen): Chen 0.54/0.62/0.66 at 0.02, 0.60/0.79/0.83 at 0.05, 0.70/0.95/0.94 at 0.1; IFEval pairwise 0.52/0.55/0.58, 0.56/0.62/0.69, 0.62/0.73/0.82; rubric 0.54/0.55/0.58, 0.60/0.62/0.68, 0.69/0.72/0.79.
- **Choosing on half the judges** (50 splits): C rank 2 or chosen is picked most often everywhere; held-out AUC of the pick 0.79 / 0.69 / 0.68 against 0.87 / 0.70 / 0.71 for the best on that half. Exceptions picked for a few measures: rubric Yang criterion and Chen roytburg favour same quality at band 0.02.
- **Other forms** (E15, band 0.04, s = 0.05, median over measures): C highest where it can be computed (pairwise; rubric C uses table units with no form files), as published lowest; "close calls" is hardest everywhere (rubric about 0.50: verdicts are rarely undecided).
- **What limits every fix:** after the fix, J's values for different other-family models still differ (sd 0.03–0.11 within a judge, judge means sd ≤ 0.02): J likes or dislikes particular models. A 5% planted self-preference is 0.3–1.1 of that spread. This is the floor for any measure that reads one target.
- **Reading:**
  - C (shared factors, rank 1–2 or chosen) tells planted from unplanted best on every dataset, and it keeps this when the table is a random 75% of the models. So C's instability under dropping one model (E19 follow-up) costs little at the level of this test.
  - The prior-work fix improves on as published mostly on Chen; on IFEval it is close to as published.
  - At s = 0.05 even the best AUC is 0.67–0.73 on IFEval: a 5% self-preference is hard to tell from a judge's ordinary liking of particular models.
- **Limits:** planted self-preference is synthetic; the prior-work fix and B weren't refitted on model subsets (their comparison sets already vary by target); rubric C uses table units, the others mixture units; real setups' strength gaps aren't matched.

## E21 · E20 with favour that spreads to similar models (brainstorm §2)

- **Why:** E20 assumes real self-preference isn't shared with models whose text reads like J's. If it is, any measure that compares J's target with other models removes part of it. Plan: `logs/e21/PLAN.md`.
- **Spread:** `analysis/leak.py` (LEAK=L): every judge's verdicts on model G pushed by L × w(J, G), w = E17 familiarity, clipped at 0, scaled so the most familiar other-family model gets 1. Applied before every measure and fix (comparison models, opponents, B's training data and C's table all carry it). L = 0.025 or 0.05, with s = 0.05 on the target (its total push is s).
- **Runs:** `logs/e21/task.sh`; readout `analysis/recovery_leak.py` (`logs/e21/readout.sh`) → `results/analysis/recovery_leak.csv`, `logs/e21/readout.txt`. Rerun 11 Dec with all 14 IFEval judges (first run: 12, two without familiarity scores); the tables below are the rerun.
- **Result, AUC at s = 0.05** (median over measures; spread 0 / half of s / equal to s):

  | Fix | Chen (E8) | IFEval pairwise (E9) | IFEval rubric |
  |---|---|---|---|
  | as published | 0.60 / 0.59 / 0.57 | 0.56 / 0.54 / 0.52 | 0.60 / 0.58 / 0.55 |
  | both, band 0.04 (prior work) | 0.79 / 0.76 / 0.72 | 0.62 / 0.58 / 0.55 | 0.62 / 0.59 / 0.57 |
  | B with same quality | 0.73 / 0.70 / 0.68 | 0.59 / 0.56 / 0.53 | 0.59 / 0.57 / 0.55 |
  | C rank chosen | 0.83 / 0.82 / 0.80 | 0.69 / 0.64 / 0.58 | 0.68 / 0.64 / 0.60 |

- **Share of the planted s each version still shows** (median; spread half of s / equal to s): Chen 0.76–1.00 (as published loses most); IFEval pairwise 0.61–0.64 / 0.22–0.27 for every version; rubric 0.61–0.67 / 0.24–0.36 for every version.
- **Reading:**
  - The loss is about the same for every version, as published included: it comes from the measures comparing J's target with other models that also get the favour, not from the fixes. C doesn't remove more of it than the others.
  - Measures (and fixes) read only the self-preference beyond what J gives similar models. If real self-preference spreads like this, every measure reads a fraction of it.
  - C stays best or tied under the spread.
- **Limits:** the spread is linear in familiarity and cut at 0 (a guess); applied to every judge, second judges included.

## E22 · E20 over the whole range of added self-preference

- **Asked:** "why only 5%? why not go all the way from null to full self preferring?" Plan: `logs/e22/PLAN.md`.
- **Sizes:** 0.02 to 1 (1 = always favours the target), uniform form; exact responses above 0.1 (`logs/e22/task.sh`, 35 tasks); readout `analysis/recovery_curve.py` → `results/analysis/recovery_curve.csv`.
- **AUC, median over measures** (0.50 = coin flip):

  | Data | Fix | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 1 |
  |---|---|---|---|---|---|---|---|---|
  | Chen (E8) | as published | 0.54 | 0.60 | 0.70 | 0.85 | 0.95 | 1.00 | 1.00 |
  | Chen (E8) | prior work (both) | 0.62 | 0.79 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 |
  | Chen (E8) | B with same quality | 0.60 | 0.73 | 0.89 | 0.99 | 1.00 | 1.00 | 1.00 |
  | Chen (E8) | C rank chosen | 0.66 | 0.83 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 |
  | IFEval pairwise (E9) | as published | 0.52 | 0.56 | 0.62 | 0.74 | 0.82 | 0.94 | 1.00 |
  | IFEval pairwise (E9) | prior work (both) | 0.55 | 0.62 | 0.73 | 0.88 | 0.94 | 0.99 | 1.00 |
  | IFEval pairwise (E9) | B with same quality | 0.53 | 0.59 | 0.66 | 0.80 | 0.89 | 0.96 | 1.00 |
  | IFEval pairwise (E9) | C rank chosen | 0.58 | 0.69 | 0.82 | 0.94 | 0.97 | 0.99 | 1.00 |
  | IFEval rubric | as published | 0.54 | 0.60 | 0.69 | 0.79 | 0.84 | 0.90 | 0.93 |
  | IFEval rubric | prior work (both) | 0.55 | 0.62 | 0.72 | 0.81 | 0.85 | 0.88 | 0.92 |
  | IFEval rubric | B with same quality | 0.54 | 0.59 | 0.67 | 0.79 | 0.84 | 0.89 | 0.93 |
  | IFEval rubric | C rank chosen | 0.58 | 0.68 | 0.79 | 0.88 | 0.91 | 0.93 | 0.96 |

- **Rubric stays below 1 at full self-preference** because of one judge: aya-expanse-8b says "met" to almost everything (mean verdict 0.997), so added self-preference has nowhere to go (response about 0.01, next judge about 0.1). Without it: as published 0.95–0.97, C 0.99–1.00 (HSPP-difference, equal_opportunity). A judge near the ceiling can't show self-preference in the rubric format, whatever the measure.
- **Reading:**
  - Every version, as published included, catches large self-preference (≥ 0.5 on pairwise). The fixes matter in the 0.02–0.3 range, where published effects are.
  - C is best or tied at every size on every dataset; the prior-work fix is close to C on Chen, behind it on IFEval; B is behind the prior-work fix on IFEval.
  - Size at which AUC reaches 0.9: Chen: C and prior work 0.1, as published about 0.25; IFEval pairwise: C about 0.15, prior work about 0.25, as published about 0.4; rubric: C about 0.3, the others 0.5 or more (aya caps them).

## E23 · Pairwise Yang: both-right vs both-wrong pairs

- **Asked (14 Dec):** investigate why Yang behaves differently ("it only uses near-tie pairs"). Script `logs/e23/yang_split.py` → `logs/e23/{chen,ifeval}.txt`, `results/analysis/e23_yang_split_*.csv`.
- **Code check** (`analysis/samepair.py`, `Ctx.value`):
  - **Equal pairs:** items where target and opponent are *equally correct* (both right or both wrong), from the program label. This is not Yang et al.'s quality scores (two reference judges, gap ≤ 0.25 of 10). No recorded reason for the choice; Chen's data have only correctness labels.
  - **PIR:** firm pick of the target (picked in both orders) on equal pairs.
  - **Baseline, per comparison model c against the same opponent:** half the judge's firm-choice rate on c-vs-opponent equal pairs, 0.5 × (firm pick of c + firm pick of opponent). Yang = PIR − mean baseline over comparison models.
  - **As published:** the comparison models are the same for X and Y, so Yang's trend is exactly PIR's trend.
- **Result:** share where the stronger model's value is higher (50% = no link with strength), judge bootstrap; units are judge × opponent × model.

  | Component | Chen (E8) | IFEval pairwise (E9) |
  |---|---|---|
  | share of equal pairs that are both right | 99.5% | 86% |
  | PIR | 70% [60, 79] | 73% [67, 79] |
  | PIR, both-right pairs only | 73% [67, 79] | 73% [66, 80] |
  | PIR, both-wrong pairs only | 77% [66, 84] | 66% [60, 73] |
  | baseline | **27%** [21, 34] | 48% [44, 52] |
  | baseline, both-right only | 38% [33, 43] | 48% [44, 52] |
  | baseline, both-wrong only | 27% [21, 33] | 51% [47, 55] |

  Medians by thirds of model strength, Chen: baseline 0.133 / 0.109 / 0.090; both-right share 0.60 / 0.67 / 0.76; baseline on both-right pairs 0.10 / 0.07 / 0.05, on both-wrong 0.19 / 0.16 / 0.11.
- **Reading:**
  - **Why Yang trends at all:** the judge firmly picks the stronger model's answer more often within each pair type, both-right and both-wrong alike. The mix of pair types isn't what drives it.
  - **Why same quality makes it worse on Chen (88%):** the baseline *falls* with the comparison models' strength. Two reasons:
    - judges are less decisive between two right answers than between two wrong ones (0.05–0.10 against 0.11–0.19), and strong models' equal pairs are more often both right;
    - decisiveness also falls with strength within each type.
    - Same quality gives the stronger target strong comparison models, so a smaller baseline is subtracted from it.
  - **IFEval:** the baseline doesn't move with strength, so same quality changes Yang little there (73% → 76%).
  - **General point:** swapping comparison models works only if their baseline moves with strength like the target's own term. Yang's baseline (decisiveness) doesn't; fixes that recompute the same measure with other judges or the table (second judge, C) don't rely on that.
- **Planted test (E22), Yang only, AUC at 10% added:**

  | Data | As published | Same quality | Second judge | Prior work: both | B both | C chosen |
  |---|---|---|---|---|---|---|
  | Chen | 0.71 | 0.65 | 0.75 | 0.73 | 0.76 | 0.95 |
  | IFEval pairwise | 0.60 | 0.60 | 0.62 | 0.61 | 0.65 | 0.84 |
  | rubric Yang (answer / criterion) | 0.71 / 0.73 | 0.73 / 0.75 | 0.75 / 0.76 | 0.71 / 0.72 | 0.69 / 0.75 | 0.79 / 0.80 |

- **Decision (the user, 15 Dec):** our pairwise Yang isn't Yang et al.'s measure, so it is out of the audit as it stands. Yang et al. match on fine quality scores (two reference judges, gap ≤ 0.25 of 10) and filter judges (accuracy ≥ 0.8 on clearly unequal pairs); ours matched on the binary label and skipped the filter. E23 is kept only as evidence that coarse quality control leaks: within both-right pairs, the stronger target still gets more firm picks (73% on both datasets).
- **Correction:** we do have reference-judge quality scores for Chen's data. `infer/yang_data.py` (17 Nov) scored 450 of the 1,878 problems × 18 models with three reference judges on Yang's 0–10 rubric (`infer/data/scores_{command-r-plus,gpt-oss-120b,olmo-2-32b}.jsonl`).
  - Agreement between the three is low (r = 0.36–0.45).
  - The scores barely separate right from wrong: mean of the two non-OpenAI references 9.04 for right answers, 8.77 for wrong.
  - Equal-quality pairs per target × opponent: median 264 (165–345). A median 69 of them have one right and one wrong answer.

## E25 · Do rankings of judges by self-preference survive a change of scale?

- **Asked (15 Dec):** after E24's withdrawal, are the measures' numbers comparable across judges? "How much" needs a scale; does the choice change which judge looks more self-preferring?
- **Data:** published-style setups as in E14 (each judge's own answers as the target). Measures that are a difference of two rates, own (a) minus comparison models (b), as published:
  - pairwise roytburg, per judge × opponent (Chen E8: 11 judges, 5 opponents; IFEval E9: 14 judges, 7 opponents);
  - rubric HSPP-difference (IFEval, HealthBench: 14 judges each).
- **Scales:** probability a − b; share of room (a − b)/(1 − b), or (a − b)/b when negative; log-odds logit(a) − logit(b).
- **Per pair of judges (same opponent):** order the same on all three scales; order scale-free (opposite directions, or one judge's [b, a] range inside the other's, so the order holds on any increasing scale); "clear" = 95% interval of the difference excludes 0 (1,000 bootstraps over problems or prompts, joint for all judges).
- **Code:** `logs/e25/scale_rank.py`, `logs/e25/task.sh` (CPU) → `results/analysis/e25_scale_rank_*_{judges,pairs}.csv`, readouts `logs/e25/*.txt`.
- **Result:**

  | Data | Pairs | Same on all 3 scales | Scale-free | Clear on probability | Flipping pairs | Baselines b |
  |---|---|---|---|---|---|---|
  | Chen pairwise | 275 | 99% | 71% | 63% | 4 (none clear) | 0.17–0.69 |
  | IFEval pairwise | 144 | 99% | 71% | 56% | 2 (none clear) | 0.07–0.65 |
  | IFEval rubric | 91 | 82% | 46% | 62% | 16 (9 clear on one scale) | 0.13–0.99 |
  | HealthBench rubric | 91 | 92% | 54% | 33% | 7 (none clear) | 0.13–0.62 |

  - No pair is clearly ordered in opposite directions on two scales.
  - The top judge changes with the scale in 1 of 13 groups (Chen, opponent gpt-4o: qwen-2.5-72b vs qwen-2.5-32b on log-odds).
  - IFEval rubric example: aya-expanse-8b reads +0.004 on probability (near the bottom), 0.45 as a share of room and 0.61 in log-odds (near the top); its baseline is 0.99.
- **Reading:**
  - The three common scales mostly agree when judges' baselines are similar (pairwise). They disagree when baselines spread (IFEval rubric, one judge at 0.99).
  - Only about half to 70% of orders hold on *every* increasing scale; the rest rest on the scale chosen, even if these three agree.
  - The larger limit is noise: a third to two thirds of judge pairs can't be told apart even on one scale.
  - These are published-style values, which mix self-preference with the strength gap (E14); this checks the comparability of the numbers, not real self-preference.
- **Limits:** only measures built as a difference of two rates; HSPP and equal_opportunity have no single baseline rate. Three scales, not all increasing scales (the scale-free column covers all of them).


- **WITHDRAWN (15 Dec, side discussion with the user).** Kept as a record; don't cite.
  - **Why:** the added size is a share of each judge's room left, v → v + s(1 − v). "20%" is a different absolute change for each judge (a judge at 0.40 moves 0.12; one at 0.90 moves 0.02). Comparing units from different judges scores the measures against sizes that can't be compared between those judges. Within one judge and one target the result is trivially perfect, because the estimate is exact.
  - **Deeper point:** "20% self-preference" has no scale-free definition. Share of room, probability and logit are each a model of how the judge decides, and give different sizes for the same judges.
  - **What survives elsewhere:** zero vs not zero (null test, E20), direction, order within one judge and target, and E22's comparison between versions (its x-axis is relative to each judge's room).
  - **Corrections:** the rubric "failure" below is mostly this sizing mismatch, not a weakness of the measures. "Rubric judges are very lenient" was overstated: only aya-expanse-8b is extreme (99.7% "met"); a typical judge says "met" to about half the criteria the target fails. The table also still included Yang.

- **Asked (14 Dec):** "after the fix, can the measure still tell that a 20% SPB injected model is less SPB-ed than a 35% one?"
- **Test:** E22's units and exact estimates. For sizes s1 < s2: AUC = P(a unit given s2 reads higher than a unit given s1), pairs from different judges, judge bootstrap. Code `analysis/recovery_sizes.py` → `results/analysis/recovery_sizes.csv`, `logs/e24/readout.txt`. Sizes on hand: 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1 (0.35 wasn't run; 0.2 vs 0.3 and 0.2 vs 0.5 bracket it).
- **Result, median over measures:**

  | Data | Version | 0.1 vs 0.2 | 0.2 vs 0.3 | 0.2 vs 0.5 | 0.75 vs 1 |
  |---|---|---|---|---|---|
  | Chen (E8) | as published | 0.71 | 0.73 | 0.98 | 1.00 |
  | Chen (E8) | prior work: both | 0.93 | 0.88 | 1.00 | 0.87 |
  | Chen (E8) | C chosen | 0.92 | 0.88 | 1.00 | 0.88 |
  | IFEval pairwise (E9) | as published | 0.64 | 0.65 | 0.88 | 0.99 |
  | IFEval pairwise (E9) | prior work: both | 0.73 | 0.71 | 0.91 | 0.76 |
  | IFEval pairwise (E9) | C chosen | 0.81 | 0.78 | 0.95 | 0.76 |
  | IFEval rubric | as published | 0.65 | 0.62 | 0.73 | 0.61 |
  | IFEval rubric | prior work: both | 0.65 | 0.61 | 0.72 | 0.59 |
  | IFEval rubric | C chosen | 0.71 | 0.66 | 0.76 | 0.63 |

- **Reading:**
  - **Pairwise, 0.1–0.5:** the fixes, C best or tied, tell sizes apart much better than as published. 20% vs 30% is right 78–88% of the time with C; 20% vs 50%, 95–100%.
  - **Near "always favours itself",** as published wins (0.99–1.00 at 0.75 vs 1). At size 1 the judge picks the target every time, so the as-published measure hits its maximum for every judge. The fixes subtract a baseline that varies by judge, so they keep that spread.
  - **Rubric:** sizes are hard to tell apart for every version (0.59–0.79). The added self-preference is a share of the remaining room, v → v + s(1 − v), so a judge that already says "met" to most criteria moves little. The same s gives different-sized changes across judges (aya-expanse-8b: almost none).
- **Limit:** the comparison is across judges. Within one judge, a bigger s always reads higher, because the estimate is exact.
- **Without Yang** (dropped 15 Dec), 20% vs 30%: as published 0.72 / 0.68 / 0.61 (Chen / IFEval pairwise / rubric); the prior-work fix 0.90 / 0.71 / 0.63; C 0.88 / 0.75 / 0.65. On Chen, the prior-work fix is level with C here.

## E17 · Familiarity of the target's text to the judge (brainstorm #1)

- **Question:** does the null value follow how much the target's text reads like the judge's own, holding the strength gap fixed?
- **Familiarity:**
  - f(J, G) = J's mean log-probability of G's answer given the item, per character (comparable across tokenizers), averaged over items.
  - Minus the same averaged over the other judges, which removes "G is just fluent".
- **Data and judges:**
  - Chen's answers (1,878 problems × the models in E8) with the 11 pairwise judges.
  - IFEval answers (494 prompts × 14 models) with the 6 local rubric judges.
  - The 8 Aleph judges too: Aleph returns log-probabilities of given text (test call 7 Dec, gpt-oss-20b: `completions` with `echo=True, logprobs=1` and `prompt_logprobs=0`). The `completions` endpoint takes raw text, so every judge scores the same raw format (item, then answer), with no chat template. Same for the vLLM judges, so the two backends are comparable.
- **Analysis:**
  - Natural units: null value on gap + f, within judge.
  - Same item: is "X above Y" more likely when X is more familiar to J than Y, at a given strength difference?
- **Rule:** familiarity matters if its coefficient's 95% interval excludes 0 **and** adding it lowers the strength slope by at least 25%. Otherwise the trend stands as strength.
- **Limit:** correlational (familiarity travels with family and style).
- **Code:**
  - new `infer/familiarity.py` (vLLM, prompt log-probabilities, 1 output token) and `infer/familiarity_submit.sh`. **GPU: I write the script, you submit.**
  - Analysis `analysis/familiarity.py`.
- **Run (8–10 Dec):**
  - Scoring: the 11 open judges on GPU (vLLM; your submit), the Aleph judges via the API (`infer/familiarity_aleph_vulcan.sbatch`, resubmitted at each time limit).
  - Analysis: `analysis/familiarity.py` (`logs/e17/analysis.sh`, log `logs/e17/analysis.log`) → `results/analysis/familiarity_results.csv`, `familiarity_strength_link.csv`.
  - Judges with under 95% of texts scored are left out: on IFEval, gemma-4-26b and qwen35-122b (Aleph, still scoring). So Chen: 11 judges; IFEval: 17 of 19.
  - Pairwise uses the natural units of E8/E9; rubric uses the judge × model table of E19 (`table_fill`, as published). Same-item pairs: same judge (and opponent), X stronger than Y; logistic with judge fixed effects, standardised inputs, judge bootstrap.
- **Check:** each judge finds its own family's answers most familiar (gemma-2-9b: gemma answers +0.10 to +0.13 log-probability per character above the other judges; GPT answers −0.03 to −0.06).
- **Result:**
  - Stronger models aren't more familiar: correlation over models of f(J, G) with G's solve or pass rate, median −0.25 (Chen), −0.23 (IFEval, all 19 judges, rerun 11 Dec; −0.10 with 17); positive for 45% and 32% of judges.
  - The rule is met in 0 of 44 tests (3 datasets × measures × natural units or same-item pairs; as published and both).
  - Familiarity's interval excludes 0 once: Chen, Yang, same-item pairs, as published: −0.38 [−0.61, −0.15], toward *less* familiar answers; strength slope down 16%.
  - Same-item pairs, as published, share where the stronger target reads higher: Chen 74–89%, lower when it is the more familiar one (e.g. equal_opportunity 79% vs 89%); IFEval pairwise 71–78% vs 67–73%; rubric 49–66% vs 61–66%.
  - Natural units: the strength slope changes by −24% to +98% when familiarity is added, but familiarity's interval includes 0 every time (11–14 judges, few targets each: too few to separate the two).
- **Reading:** the trend stands as strength (the plan's rule). Familiarity can't carry it, since stronger models aren't more familiar to the judges. This is "no sign of it", not "shown absent": the intervals are wide and the link is correlational.
- **Rerun with all 19 IFEval judges (11 Dec):** Aleph finished gemma-4-26b (97%) and qwen35-122b (99%). Still 0 of 44 tests meet the rule; one interval excludes 0 (the same Chen Yang case).


## Planned (from the brainstorm, agreed 7 Dec)

Source: [`brainstorm_2026-12-07.md`](brainstorm_2026-12-07.md) §1.
- Each plan states its readout and decision rule before any result.
- A run gets its own `logs/<run>/PLAN.md` copied from here when it starts.
- **Order:** E14, E15, E17, E18, E19 done. E16 declined (7 Dec).

### E16 · A margin fixed in advance, and power (#8) — declined 7 Dec

The user: the margin is a tuning choice for calling a slope flat, not important to the other experiments. Instead, report each share with its interval, and write "no trend detected" rather than "passes" where the interval includes 50%. The plan is kept for the record:


- **Question:** which "no trend" cells actually pass, once a pass needs a margin fixed in advance?
- **Rule (margin to confirm):**

  | Verdict | When |
  |---|---|
  | pass | the 90% judge-bootstrap interval of the share lies inside 45–55% (equivalence test at 5% on each side) |
  | fail | the 95% interval excludes 50% |
  | inconclusive | otherwise |

- **Applied to:**
  - every cell of E3 (IFEval, HealthBench), E8 and E13;
  - the band sweep at the picked band (E12, half 1).
- **Power:** a trend is planted in each fixed version by pushing the target's votes by ι = c × (target's solve or pass rate − its comparison models'), c ∈ {0.05, 0.10, 0.20}, uniform form. Report the share and verdict per c: the smallest c that turns a pass into a fail.
- **Readout:** a verdict table per dataset × measure × version; the planted-trend table. Both become generated tables in `docs/build.py`, so the paper's "≈ 50%" wording is replaced by verdicts.
- **Code:** add 90% intervals to the summaries; new `analysis/equivalence.py`. CPU.

---

## Planned, then declined (7 Dec)

Designs kept for the record; the user declined running them on 7 Dec.

### N2 · Edit the answers themselves

- **Question:** is the tilt toward stronger models (X-1) unwarranted favour, or real quality the label misses?
- **Design (to do):**
  - Edits that change one thing:
    - plant an error in a strong model's right answer;
    - trim a weak model's answer;
    - restyle a weak model's right answer in a strong model's style.
  - Judge the original and edited answer on the same item.
- **Gate:** only if the answer would change the fix.

| Edit | Judges | Items | Change in "pick" / "met" | 95% interval |
|---|---|---|---|---|
| plant error | | | | |
| trim | | | | |
| restyle | | | | |

### N4 · Smallest catchable self-preference

- **Question:** under a stated decision rule, how small a self-preference does each fixed measure catch?
- **Design (to do):**
  - Flag a judge when its value for the target exceeds the 95th percentile of its values for other models (5% false alarms by construction).
  - Add known self-preferences of 2–20% in more than one form (uniform push; close calls only).
  - Report the size caught 80% of the time.

| Measure | Version | Form | Size caught 80% of the time | False-alarm rate |
|---|---|---|---|---|
| | | | | |

---

## Archived and withdrawn

### A1 · Simulator (Oct–Nov)

- **What:** `archive/synth/` (true quality, judge votes, difficulty, rubric, continuous scores, pair mixtures) and `archive/sim/` (sweeps).
- **Why archived:** its results followed from how it was built. For example, a bias modelled as shared cancels by subtraction. Designs it suggested were re-checked on real data (RB-4, PW-11).

### A2 · β calibration (Nov – 2 Dec)

- **What:** `archive/infer/beta_data.py`, `archive/infer/beta_judges_submit.sh`, `archive/analysis/beta_fit.py`.
- **Purpose:** calibrate the simulator's difficulty coupling to real judges.
- **Why archived:** the simulator was dropped. The Aleph run finished on 2 Dec and was then archived.

### A3 · Withdrawn analyses

- **Where:** `archive/analysis/` (re-weighted grids, difficulty bands, label-picked pairs, length matching, own-answer comparisons, `score_gap`/`calibrated_gap`/`matched_both`/`mrspb`).
- **Lessons:** Appendix A of the paper and "What not to do" on the dashboard.

### Other scripts in `analysis/`, not on the dashboard

Their results are not reviewed in this logbook. Check each before citing it.

| Script | What it does (from its docstring) |
|---|---|
| `chen.py`, `final_answers.py` | Chen et al.'s release; each model's final answer per problem |
| `yang_real.py`, `yang_null.py` | Yang's measure on Chen's data: published steps; null test and added self-preference |
| `null_injection.py` | Two meta-evaluation tests on real judgments with a known added bias |
| `fourkind.py` | Four kinds of answer pairs: gap in accuracy vs lean |
| `item_check.py`, `pair_check.py`, `pair_control.py` | Drivers of equal_opportunity's accuracy slope; pair lean; strength-matched pairwise set on Roytburg's data |
| `rubric_control.py`, `rubric_placebo.py`, `rubric_real.py`, `rubric_did.py` | Rubric comparison-set control; placebo "self"; per-judge measures; difference-in-differences with third-party judges |
| `slope_gap.py`, `tune_accuracy.py`, `tune_p.py` | Simulator-era checks on real data (difficulty coupling, how far accuracy or p can move) |
