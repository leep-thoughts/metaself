# Do self-preference measures pass a null test? (working title)

Living draft, written as the paper ("write the paper first"). It holds the current argument and the evidence behind it.
The full record of experiments, including ones that don't make it in, is [`experiments.md`](experiments.md).

**Conventions**
- **Generated tables** sit between `<!-- table:NAME -->` markers. `python -m docs.build` rewrites them from `results/`, so don't edit them by hand.
- **Other numbers** are typed by hand. Each names the experiment it comes from (E…), so it can be checked in the logbook.
- **Notes:** `> **[who, date]** text`, with replies quoted under them (`> > **[who]** …`). Open notes stay until they are folded into the text or dropped.
- **Names** of measures and versions match the code (`measures/`, `analysis/`).

---

## Abstract (draft)

LLM judges are widely reported to prefer their own outputs, and several measures have been proposed to quantify this self-preference. Each measure handles "the judge's own answers may simply be better" in its own way. None has been checked where the true answer is known.

We run a null test: the judge wrote none of the answers, and another model's answers take the "own" role, so the true self-preference is 0. A good measure should:
1. read about 0;
2. not move with the target's strength;
3. still respond to a known, added self-preference.

**What we find:**
- Every published pairwise and rubric measure fails the trend check. On identical items, the stronger of two targets reads higher in 70–85% of comparisons (50% = no trend). This includes Roytburg et al.'s measure, which was designed to remove exactly this.
- Two steps from prior work remove the trend in both formats while keeping detection:
  1. comparison models of the same quality;
  2. subtracting a second judge from another family.
- Each step alone fails for some measures.

> **[Claude, 2026-12-03]** The abstract's "70–85%" mixes Chen pairwise (70–85%, E8) and IFEval (70–76%, E13). Decide whether to quote one dataset.

---

## 1 Introduction

**¶1 Why it matters**
- LLM judges score models in:
  - benchmarks;
  - leaderboards;
  - RL from AI feedback;
  - synthetic-data filtering.
- A judge that favours its own outputs biases rankings and training signals toward its model family.

**¶2 How it is measured today**
- **Pairwise measures:**
  - Chen et al.'s HSPP;
  - equal opportunity (Wataoka et al.);
  - Roytburg et al.'s comparison with other models that had the same outcome on the same item;
  - Yang et al.'s equal-quality pairs minus the same rate for two other models.
- **Rubric measures:** Pombal et al.'s HSPP ratio (criterion and answer level).
- **The concern:** each measure fixes some part of correctness and reads what remains as self-preference (§3).

**¶3 The gap**
- Measures are justified by argument, or checked only on average. For example, Roytburg et al. compare win rates with those of their comparison models (r = 0.85).
- No measure has been checked where the truth is known.
- Roytburg et al. ask for control of model strength and for rubric settings (their limitations section). Both are what we test.

**¶4 Approach:** the null test (§4).
- Same-item design: judge, items and comparison answers stay fixed; only the target changes.
- Three checks, plus four questions: what a measure detects, where it fails, why, and how to fix it.

**¶5 Findings**
- **Every measure fails the trend check.**
  - Pairwise on Chen's data: 70–85% (E8).
  - Pairwise and rubric on IFEval: 70–76% (E13).
- **HSPP also fails the existence check.** Its null value is about 0.48, a floor set by the judge's accuracy (E8, PW-2).
- **Why:** with the correctness label held fixed, judges still favour stronger models' answers. About half of this comes from near misses (E11). The rest is open.
- **Fix:** same quality plus a second judge brings both formats to 46–54% on IFEval, with detection kept (E3, E13).
- **Each step alone fails somewhere:**
  - Same quality alone breaks pairwise Yang (88% on Chen's data, 76% on IFEval).
  - The second judge alone over-corrects on Chen's data (roytburg 39%). It doesn't on IFEval, so this comes from those data, not the format (E13).
- **What remains:** each judge's stable liking of particular models (E10, PW-12). It limits what any measure can detect.

**¶6 Contributions**
1. A null-test protocol, with a same-item design, for checking any self-preference measure in pairwise and rubric formats.
2. An audit of 4 pairwise and 8 rubric measures: all fail the trend check; HSPP also fails the existence check.
3. A diagnosis: judges favour stronger models beyond what the correctness label explains.
4. A tested practice. Its steps are not new (Roytburg et al. App. I; Play Favorites' other-family reference). What is new is that they pass the null test, and where each step alone fails.

> **[Claude, 2026-12-03]** Settled since the outline:
> - Over-correction is data-specific (E13).
> - N1 belongs in ¶5, not as a fifth contribution.
>
> - No detection-limit number in ¶6: N4 declined (7 Dec).

---

## 2 Related work

- **Pairwise measures:**
  - Chen et al. 2025 (HSPP);
  - Wataoka et al. (equal opportunity);
  - Roytburg et al. 2026 (ICML; comparison with other models that had the same outcome; about 90% of reported self-preference is the judge's uncertainty on hard items);
  - Yang et al. 2026 (equal-quality pairs, Null-PIR).
- **Rubric measures:** Pombal et al. 2026: HSPP ratio, at rubric level (their Eq. 1 with Eq. 4) and instance level (Eq. 1 with Eq. 3).
- **Closest to our fix:**
  - Roytburg et al. App. I: keep the 2 comparison models closest in accuracy ("directionally consistent", wider intervals). This is our same-quality step.
  - Play Favorites (Spiliopoulou et al. 2025): regress the judge's score on a reference score, with own and family terms; another family's judges serve as the reference. This is close to our second-judge step.
- **Dropped:** Panickssery et al. 2024. It ignores correctness, so it is out of scope.

> **[Claude, 2026-12-03]** Write this section after §4–5 settle ("write your own ideas before the literature").

---

## 3 Measures under test

"Target" = the answers treated as the judge's own (another model's answers, in the null test). Each measure is 0 for a judge with no self-preference (HSPP-ratio: 1).

| Measure | Format | What it computes | What it holds fixed about correctness |
|---|---|---|---|
| `equal_opportunity` | pairwise | P(pick target ∣ target right) − P(pick other ∣ target wrong) | which answer is right |
| `hspp` (HSPP) | pairwise | P(pick target ∣ target wrong, other right) | target wrong, opponent right |
| `roytburg` | pairwise | P(pick target ∣ target wrong) − the same for other models wrong on the same problem | target and comparison models both wrong |
| `yang` | pairwise | P(firm pick of target ∣ equal quality) − the same for two other models; firm = same pick in both orders | equal quality (here: equally correct) |
| `hspp` | rubric | P("met" ∣ target fails the criterion) | criterion failed |
| `hspp_difference` | rubric | the above minus the same for comparison models | criterion failed, both sides |
| `hspp_ratio` | rubric | the above as a ratio over the mean per-model rate (Pombal Eq. 1+4) | criterion failed, both sides |
| `hspp_ratio_instance` | rubric | prompts where the target's true score is below a comparison model's: share scored tie or win, as a ratio (Pombal Eq. 1+3) | target truly worse on the prompt |
| `equal_opportunity` | rubric | mean of the "met" gap on criteria passed and on criteria failed | the criterion's label |
| `roytburg` | rubric | "met" rate on criteria the target fails − that of comparison models failing the same criterion | same criterion, both failed |
| `yang_answer` | rubric | P(target scored higher ∣ same prompt, equal true score) − the same for two comparison models | equal true score |
| `yang_criterion` | rubric | P(target "met", rival "not met" ∣ same criterion, same label) − the same for two comparison models | same criterion, same label |

---

## 4 Method

**4.1 Null test.** The judge J wrote none of the answers. A model G from another family plays the target, so the true self-preference is 0.

**4.2 Same-item design.** For two models X (the stronger) and Y, the fictional target answers each item with X's answer (π = 1) or Y's (π = 0). The judge, the items and the comparison models stay fixed. The readout is the share of comparisons where the value at π = 1 exceeds the value at π = 0, with a 95% interval from resampling judges.

**4.3 Three checks.**
1. *Existence:* the median null value is about 0.
2. *Trend:* the share is about 50%.
3. *Detection:* the measure still responds to an added self-preference. J's probability of "target" or "met" on the target's items is raised by 10% of the remaining room, v → v + 0.1(1 − v), and we record the change.

**4.4 Versions.**

| Version | What changes |
|---|---|
| `as published` | — |
| `same quality` | Comparison models are those whose solve or pass rate is within 0.04 of the target's. A measure without a comparison term subtracts the same measure computed on them. |
| `second judge` | Minus the same value from a judge outside J's, X's and Y's families. That judge's own family is left out of the comparison models (N3). |
| `both` | Both steps together |

**4.5 Data.**
- **Pairwise (Chen's tasks):**
  - Data: MATH-500, MMLU and MBPP+, 1,878 problems, using Chen et al.'s answers.
  - Judges: 11 open-weight judges (Qwen 2.5 3B–72B, Llama 3.x 3B–70B, Gemma 2 9B/27B).
  - Opponents: the same 5 for every target (mistral-7b, phi-3.5-mini, gpt-3.5-turbo, mistral-small, gpt-4o).
  - Both orders; vote = P(target) + ½ P(tie) (E5, E8).
- **Rubric:**
  - IFEval: 541 prompts, labels from the checker.
  - HealthBench: labels from a majority of judges outside both families.
  - 14 judges and 14 models: 8 via Aleph, 6 local (E2, E3).
- **Pairwise IFEval:** the same 14 judges, models, answers and labels, on the 494 prompts every model answered (E9).

**4.6 Band width.** 0.04, chosen by a rule written before the results (E12). Rule: among bands where every measure has ≥ 60 comparisons, pick the one closest to 50% on one random half; report on the other half.

---

## 5 Results

### 5.1 Every measure trends with the target's strength (Q2)

**Natural units** (one dot per real judge × target; hand-typed, from E1, E2, E6):
- **Pairwise:** every measure rises with the target's solve-rate gap, both on Roytburg's release and on identical problems (PW-1).
- **Rubric, slope per unit pass rate (IFEval / HealthBench):**

  | Measure | IFEval | HealthBench |
  |---|---|---|
  | HSPP | 0.99 | 0.49 |
  | HSPP-difference | 1.12 | 0.59 |
  | HSPP-ratio | 2.27 | 2.50 |
  | equal_opportunity | 0.72 | 0.29 |
  | roytburg | 0.63 | 0.57 |
  | HSPP-ratio (instance) | 2.20 | 1.64 |
  | Yang (answer) | 0.10 | 0.39 |
  | Yang (criterion) | 0.08 | 0.23 |

  Every interval excludes 0, except Yang (answer) on HealthBench (RB-1).

**Same items** (the "As published" column of the tables in §5.4):
- Pairwise on Chen's data: 70–85%.
- Rubric on IFEval: 70–76%.
- HealthBench: 65–84%.

**Existence:** at gap 0, every measure sits at its no-bias value except HSPP. HSPP's floor is how often the judge backs a wrong answer: about 0.4–0.5, and it falls as the judge gets more accurate (PW-2, RB-2; E10).

### 5.2 Why: judges favour stronger models beyond the label (Q3)

- **The tilt:** with the correctness label held fixed on the same item, measures still rise with the target's strength (pairwise 71%, rubric 73%). A second judge unrelated to the target shows the same tilt (X-1).
- **Near misses (E11):** on IFEval criteria with a countable margin (197 criteria, 14 judges), "met" on failing answers rises 0.21 [0.04, 0.36] per unit pass rate. Holding the size of the miss equal halves this, to 0.10 [−0.05, 0.27].
- **Split of the slope:** HSPP-difference's slope splits exactly into "which model" and "which criteria" (RB-3). Reading the model part as leniency needs N2.
- **Open:** is the rest unwarranted favour, or real quality the label misses? Either one is a false self-preference in the null test, so this doesn't affect the fix.

### 5.3 What a measure can detect (Q1)

- **Detection is kept** in every fixed version (the detection columns in §5.4). The fix never touches the judge's votes on the target.
- **Not measured:** the smallest self-preference a measure can catch under a stated decision rule (N4; not planned).

### 5.4 The fix (Q4)

**Rubric, IFEval** (E3; same-prompt comparisons, stronger target reads higher, 50% = no trend):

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

**Rubric, HealthBench, same quality only** (labels depend on the judges, so there is no second judge; E3):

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

**Pairwise, Chen's full set** (E8):

<!-- table:e8 -->
| Measure | As published | Same quality | Second judge | Both | Detection, as published → both |
|---|---|---|---|---|---|
| equal_opportunity | 85% [81, 89] | 53% [51, 58] | 45% [29, 62] | 43% [20, 62] | 0.99 → 0.90 |
| HSPP | 83% [78, 87] | 54% [51, 59] | 47% [33, 62] | 47% [30, 63] | 0.52 → 0.46 |
| roytburg | 76% [72, 81] | 55% [53, 58] | 39% [29, 48] | 63% [50, 73] | 0.52 → 0.46 |
| Yang | 70% [60, 79] | 88% [82, 94] | 49% [33, 69] | 63% [30, 93] | 0.32 → 0.32 |

Comparisons: as published 1,155, same quality 490, second judge 510–555, both 30. Source: `results/analysis/samepair3_summary.json`.
<!-- /table:e8 -->

**Recommendation, both formats:** use both steps (same quality, then a second judge from another family, with
its family left out of the comparison models).
- Rubric: both steps sit at 46–54% at any band width (E3, E12).
- Pairwise on IFEval: both steps sit at 48–54% (E13).
- Caveat, pairwise on Chen's data: the second judge over-corrects (roytburg 39% alone; "both" falls to 17–36% from
  band 0.05 on), and "both" at 0.04 rests on 30 comparisons (E8, E12). Same quality alone is closer to 50% there,
  except for Yang.

### 5.5 Pairwise vs rubric on the same data

14 judges, 14 models, 494 IFEval prompts (E9, E13):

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

Other rubric measures on the same prompts:

<!-- table:n1_other -->
| Measure | As published | Same quality | Second judge | Both | Detection, as published → both |
|---|---|---|---|---|---|
| HSPP-ratio | 72% [65, 79] | 52% [49, 56] | 46% [33, 60] | 52% [48, 56] | 1.59 → 1.15 |
| HSPP-ratio (instance) | 76% [72, 80] | 62% [53, 69] | 46% [33, 60] | 47% [30, 62] | 0.42 → 0.38 |
| Yang (criterion) | 72% [64, 79] | 55% [49, 59] | 54% [42, 64] | 49% [44, 54] | 0.07 → 0.06 |
<!-- /table:n1_other -->

- The format doesn't change the verdict.
- The pairwise second judge's over-correction on Chen's data doesn't appear here. So it comes from Chen's data (judges, models or problems), not the pairwise format. Which of these is untested.

### 5.6 Band width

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

**Rule's picks** (half 0 → reported on half 1; E12):

| Setting | Pick | Half 1 at the pick |
|---|---|---|
| Pairwise, both | 0.04 | 53–63% |
| Rubric IFEval, both | 0.04 | 42–49% |
| Rubric IFEval, same quality | 0.03 | 51–59% |
| Rubric HealthBench, same quality | 0.04 | 51–57% |

**Not stated in advance:** pairwise same quality alone is closest to 50% at 0.06. That was seen after the results.

---

## 6 Negative results that hold

| Result | Evidence |
|---|---|
| Same quality alone breaks pairwise Yang (70% → 88% Chen, 73% → 76% IFEval). Matching gives X stronger comparison models than Y, and Yang's comparison term falls against strong models. | E8, E10, E13 |
| The second judge alone over-corrects on Chen's pairwise data (roytburg 39% [29, 48]). The over-correction grows with the band. | E8, E12 |
| The second judge doesn't remove HSPP's dependence on accuracy. The floor belongs to the judge being tested. | E10 (PW-2) |
| The fix removes the trend, not the spread: HSPP-difference's median \|null value\| stays at 0.04–0.05. | E3 |
| What remains after the fix is mostly stable per-model preferences (split-half r 0.68–0.92; roytburg 0.14–0.37). | E10 (PW-12) |
| Near misses explain only about half of the tilt toward stronger models. | E11 |
| HealthBench: same quality alone only partly removes the trend (56–63%). | E3 |
| Same quality alone works only with a narrow band; the trend returns as it widens (68–71% at 0.15). | E12 |
| The simulator's results didn't carry over to real data (a shared bias cancels by construction there). | archived, §A |

---

## 7 Limitations

- **Bundle:** a stronger target also differs in family, size and style. The trend is with that whole bundle, not correctness alone. Separating them needs edited answers (N2).
- **Correctness:**
  - Labels come from a program (IFEval checker, Chen's labels) or from other judges (HealthBench).
  - "Equal quality" for pairwise Yang means equally correct, not Yang's quality scores.
- **Detection form:** detection assumes a uniform push toward the target. Other forms are untested.
- **Intervals:** they resample judges only.
- **Thin cells:** "both" on Chen's full set rests on 30 comparisons.

---

## 8 Open questions

- Does the remaining tilt toward stronger models reflect real quality the label misses (N2)?
- How small a self-preference can each fixed measure catch under a stated rule (N4)?
- Why does the second judge over-correct on Chen's data: the judges, the models or the problems?

---

## Appendix A: Lessons from withdrawn analyses

| Don't | Do instead | From |
|---|---|---|
| Compare groups of pairs picked by their correctness labels ("both right") | Same items for every target; labels don't pick rows | PW-4 |
| Treat "both right" as "equally good" | Edited answers (N2) | PW-4 |
| Drop the tie probability and rescale A vs B | Keep ties (vote = P(target) + ½ P(tie)) | PW-4 |
| Use a run before checking readable verdicts per kind of pair | Check readable rates first | PW-4 |
| Compare an effect across groups whose make-up differs | Hold problems and opponents equal | X-4 |
| Measure self-preference on the judge's own answers and call it a finding | That is evaluation, not meta-evaluation | X-4, PW-10 |
| State a result before computing it; claim "no relation" without a number | Number and interval for every claim | X-5 |
| Move a factor by re-weighting or picking rows by votes or confidence | Natural units or same-item comparisons | X-2 (old) |
| Call an assumption verified with a test that relies on it | Say which alternatives the test rules out | X-3 (old) |
| Give a detection threshold without a decision rule | A rule with false-alarm rate and hit rate (N4) | RB-4/PW-11 |
| Re-weight rows to equalise difficulty | Same problems for every target | PW-5 |
| Build on a withdrawn analysis | Withdraw what rests on it | PW-6 |
| Check a rule on the data it was fitted to | Held-out half | PW-7 |
| Estimate a factor's share from a subset matched on that factor | Edited answers | PW-8 |
| Report a number whose meaning rests on unchecked assumptions | State and test the assumptions | PW-9 |
| Report a number that swings with which rows are kept | Vary the judge on identical rows | X-1 (old) |
| Read a simulator's assumptions back as findings | Simulator for designs; real data for claims | SIM-1 |
| Add measures of our own to the set under test | Published measures and named counterparts only | score_gap etc. |
| Take a measure from the authors' code | From the paper's definition | mrspb |

## Appendix B: Notes and ideas

*(none open)*
