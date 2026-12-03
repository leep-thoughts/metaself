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
| N2 | — | planned | Edit the answers themselves | — |
| N4 | — | planned | Smallest catchable self-preference | — |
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
| Yang (answer) | 73% [67, 79] | 60% [51, 67] | 51% [41, 60] | 54% [48, 58] | 0.11 → 0.10 |
| Yang (criterion) | 70% [62, 78] | 53% [45, 60] | 53% [43, 63] | 51% [45, 57] | 0.08 → 0.07 |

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
| Yang (answer) | 65% [57, 72] | 57% [51, 64] |
| Yang (criterion) | 82% [80, 85] | 56% [48, 64] |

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
| Yang | 70% [60, 79] | 88% [82, 94] | 49% [33, 69] | 63% [30, 93] | 0.32 → 0.32 |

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
- **Result:** 0.21 [0.04, 0.36] → 0.10 [−0.05, 0.27]. Near misses explain about half; mixed by instruction type (X-1).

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
| Band | Pairwise (Chen), same quality | Pairwise Yang, same quality | Pairwise (Chen), both (comparisons) | Rubric IFEval, same quality | Rubric IFEval, both | Rubric HealthBench, same quality |
|---|---|---|---|---|---|---|
| 0.03 | 52–53% | 89% | — | 48–64% | 42–51% | 43–63% |
| 0.04 | 53–55% | 88% | 43–63% (30) | 52–63% | 46–54% | 56–63% |
| 0.05 | 54–58% | 85% | 32–33% (120) | 52–63% | 49–55% | 54–61% |
| 0.06 | 49–52% | 84% | 31–36% (150) | 54–60% | 49–53% | 54–61% |
| 0.08 | 52–57% | 80% | 21–32% (215) | 58–62% | 48–56% | 54–62% |
| 0.1 | 57–61% | 80% | 17–27% (215) | 62–68% | 52–55% | 56–66% |
| 0.12 | 57–63% | 81% | 25–28% (215) | 63–69% | 51–55% | 57–68% |
| 0.15 | 68–70% | 80% | 39–43% (305) | 67–71% | 47–55% | 63–77% |

Range over measures of the share where the stronger target reads higher (full set; the curve only, the pick was made on half 0). Pairwise: equal_opportunity, HSPP, roytburg; rubric: HSPP-difference, HSPP-ratio, HSPP-ratio (instance), roytburg, equal_opportunity, Yang (answer).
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
| Yang | pairwise | 73% [67, 79] | 76% [66, 85] | 52% [39, 66] | 48% [34, 63] | 0.35 → 0.34 |
| Yang (answer) | rubric | 70% [63, 78] | 56% [51, 63] | 52% [42, 62] | 51% [45, 56] | 0.10 → 0.09 |

Comparisons: pairwise as published 1,260–1,854, same quality 866–1,556, second judge 748–1,284, both 396–846; rubric as published 756, same quality 266–480, second judge 756, both 202–480. Sources: `results/analysis/ifeval_pairwise_summary.json`, `results/analysis/rubric_mixture_results_clean_e9.csv`.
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

## Planned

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
