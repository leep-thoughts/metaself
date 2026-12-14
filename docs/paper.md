# Do self-preference measures pass a null test? (working title)

Living draft, written as the paper ("write the paper first"). It holds the current argument and the evidence behind it.
The full record of experiments, including ones that don't make it in, is [`experiments.md`](experiments.md).

**Conventions**
- **Generated tables** sit between `<!-- table:NAME -->` markers. `python -m docs.build` rewrites them from `results/`, so don't edit them by hand.
- **Other numbers** are typed by hand. Each names the experiment it comes from (E…), so it can be checked in the logbook.
- **Notes:** `> **[who, date]** text`, with replies quoted under them (`> > **[who]** …`). Open notes stay until they are folded into the text or dropped.
- **Names** of measures and versions match the code (`measures/`, `analysis/`).

> **[Claude, 2026-12-14]** Rewritten around E14–E22 (the user, 14 Dec). Changes from the 8 Dec draft:
> - The scoring rule is now E20's: can the measure tell a judge given self-preference from one without? Removing the trend alone no longer counts as a fix, because a measure that always outputs 0 has no trend either.
> - The recommended fix is C, filling in the judge × model table. The 8 Dec recommendation, same quality plus a second judge, is now the runner-up.
> - New sections: what published numbers are made of (E14); familiarity (E17); limits no fix removes (E20 floor, E21, a judge near the ceiling).
> - The full trend tables by version moved to Appendix A.
>
> The 8 Dec draft is in git (`87a7b00`).

---

## Abstract (draft)

LLM judges are widely reported to prefer their own outputs, and several measures have been proposed to quantify this self-preference. Each measure handles "the judge's own answers may simply be better" in its own way. None has been checked where the true answer is known.

We run a null test: the judge wrote none of the answers, and another model's answers take the "own" role, so the true self-preference is 0.

**What we find:**
- **Every published measure fails the null test.** Pairwise and rubric measures alike read higher when the stand-in model is stronger: on identical items, the stronger of two stand-ins reads higher in 70–85% of comparisons (50% = no trend). This includes Roytburg et al.'s measure, which was designed to remove exactly this.
- **Not because of familiarity.** The trend is not explained by how much the stand-in's text reads like the judge's own.
- **Published numbers are largely what a judge with no self-preference would report.** For pairwise self-judging setups, most of the reported value matches the prediction for a judge with no self-preference at the same strength gap.
- **Removing the trend is not enough.** We score each version by how well it tells a judge given a known self-preference from one without.
  - Published measures do this poorly at the sizes published effects have. At 10% added self-preference they get it right 62–70% of the time (50% = coin flip).
  - Fitting each judge's scores for other models and subtracting the fit (filling in the judge × model table) does best on every dataset: 79–94% at 10%.
  - Prior work's steps (same-quality comparison models plus a second judge) come close to that on Chen's data, less so on IFEval.
- **What no measure can remove:**
  - Judges like or dislike particular models, and a small self-preference is hard to tell apart from that.
  - If self-preference also extends to models whose text resembles the judge's own, every measure reads only part of it.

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

**¶4 Approach**
- **Null test (§4):** the judge wrote none of the answers, so the true value is 0.
- **Same-item design:** judge, items and comparison answers stay fixed; only the stand-in changes.
- **Known self-preference:** we add a self-preference of a chosen size to the judge's verdicts. We then ask how often the measure ranks that judge above one without it. This is the test a fix must pass.
- **Four questions:** what a measure detects, where it fails, why, and how to fix it.

**¶5 Findings**
- **Every measure trends with the stand-in's strength:**
  - pairwise on Chen's data: 70–85% (E8);
  - pairwise and rubric on IFEval: 70–76% (E13).
- **HSPP also fails the existence check.** Its null value is about 0.48, a floor set by the judge's accuracy (E8, PW-2).
- **Published setups (E14):** on pairwise data, the value a measure reports on a judge's own answers is mostly what it would report for a judge with no self-preference at the same strength gap. On IFEval rubric that holds for about half.
- **Why:** with the correctness label held fixed, judges still favour stronger models' answers.
  - About half of this comes from near misses (E11).
  - Familiarity doesn't carry it: stronger models' text isn't more familiar to the judges (E17).
  - A simulated judge with only this lean reproduces the real pattern (E18).
- **Fix (E19, E20, E22):**
  - Several fixes remove the trend.
  - Filling in the judge × model table (C) also tells a judge with self-preference from one without best, at every size and on every dataset.
  - The steps from prior work come close to C on Chen's data, less so on IFEval.
- **Limits no fix removes (E20, E21):**
  - Each judge's stable liking of particular models sets a floor on what any measure can detect.
  - Self-preference that extends to similar models is partly invisible to every measure.

**¶6 Contributions**
1. **Protocol:** a null-test protocol, with a same-item design, for checking any self-preference measure in pairwise and rubric formats.
2. **Audit:** 4 pairwise and 8 rubric measures checked. All fail the trend check, and HSPP also fails the existence check. For published-style setups, an estimate of how much of a reported value a judge with no self-preference would also show.
3. **Diagnosis:** judges favour stronger models beyond what the correctness label explains. This is not explained by familiarity.
4. **A scoring rule for fixes:** can the measure tell a judge given self-preference from one without, across sizes from 2% to always? By that rule, filling in the judge × model table is the best fix we tested. The two steps from prior work (Roytburg et al. App. I; Play Favorites) are not new; we score them.

> **[Claude, 2026-12-14]** Should ¶6 claim C as ours? Table fill with judge and model effects is standard (it is close to Play Favorites' regression); what is ours is scoring it against the alternatives. Worth a literature check before claiming.

---

## 2 Related work

- **Pairwise measures:**
  - Chen et al. 2025 (HSPP);
  - Wataoka et al. (equal opportunity);
  - Roytburg et al. 2026 (ICML; comparison with other models that had the same outcome; about 90% of reported self-preference is the judge's uncertainty on hard items);
  - Yang et al. 2026 (equal-quality pairs, Null-PIR).
- **Rubric measures:** Pombal et al. 2026: HSPP ratio, at rubric level (their Eq. 1 with Eq. 4) and instance level (Eq. 1 with Eq. 3).
- **Closest to our fixes:**
  - Roytburg et al. App. I: keep the 2 comparison models closest in accuracy ("directionally consistent", wider intervals). This is our same-quality step.
  - Play Favorites (Spiliopoulou et al. 2025): regress the judge's score on a reference score, with own and family terms; another family's judges serve as the reference. This is close to our second-judge step, and to C at rank 0.
- **Not a fix for this problem:** MintAdjust (Pombal et al. 2025). It corrects metric scores for use and is checked against humans, but it doesn't measure bias.
- **Dropped:** Panickssery et al. 2024. It ignores correctness, so it is out of scope.

> **[Claude, 2026-12-03]** Write this section after §4–5 settle ("write your own ideas before the literature").

---

## 3 Measures under test

"Target" = the answers treated as the judge's own. In the null test this is a stand-in: another model's answers. Each measure is 0 for a judge with no self-preference (HSPP-ratio: 1).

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

**4.1 Null test.** The judge J wrote none of the answers. A model G from another family stands in as the target, so the true self-preference is 0.

**4.2 Same-item design.** For two models X (the stronger) and Y, the stand-in answers each item with X's answer (π = 1) or Y's (π = 0). The judge, the items and the comparison models stay fixed. The readout is the share of comparisons where the value at π = 1 exceeds the value at π = 0, with a 95% interval from resampling judges.

**4.3 Checks.**
1. *Existence:* the median null value is about 0.
2. *Trend:* the share in 4.2 is about 50%.
3. *Telling self-preference apart (the main test; E20, E22):*
   - **Units:** pairs (J, T) with T outside J's family.
   - **Planting:** on a random half of the units, J's probability of "target" or "met" on T's items is raised by a share s of the remaining room, v → v + s(1 − v).
   - **Score:** the AUC, i.e. the chance that a unit with added self-preference reads higher than one without. Pairs are taken from different judges, and the interval comes from resampling judges.
   - **What it rewards:** a measure that always outputs 0 scores 0.50. So does one driven by strength or noise. The score rewards a measure only for responding to self-preference and to nothing else.
   - **Sizes:** s from 0.02 to 1 (always favours the target).
   - **Exactness:** each fix's subtraction doesn't use J's verdicts on T, so the estimate with self-preference added is exact. It is the null value plus the measured change.

**4.4 Versions.**

| Version | What changes |
|---|---|
| `as published` | — |
| `same quality` | Comparison models are those whose solve or pass rate is within 0.04 of the target's. A measure without a comparison term subtracts the same measure computed on them. |
| `second judge` | Minus the same value from a judge outside J's, X's and Y's families. That judge's own family is left out of the comparison models (N3). |
| `both` | Same quality and second judge together. This is the fix from prior work. |
| B | Second-judge slot filled by a stand-in judge: J's verdicts predicted from the answer's label, the item's difficulty, the model's strength, the answer's length and (pairwise) the order. The fit is linear or logistic and leaves out the target model, J's own answers and J's family. Run alone and with same quality. |
| C | **Fill in the table.** Take the table of the measure's value for each judge J and model G, using only cells where J and G are from different families. Fit it with judge and model effects plus r shared factors (r = 0, 1, 2, or chosen per judge by leaving out other judges' cells). Report the cell minus its fitted value; the cell being read is never in its own fit. Rank 0 is close to the second-judge step. |

Dropped after E19: accuracy-matched second judges (same as `second judge`), a per-judge standard score (false alarms 14–22%, not 5%), and B fitted with neighbours or trees (no better).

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

**4.6 Band width.** 0.04, chosen by a rule written before the results (E12). Rule: among bands where every measure has ≥ 60 comparisons, pick the one closest to 50% on one random half; report on the other half. E20 re-scored bands 0.02–0.15 by the main test (s = 0.05): on Chen's data 0.03–0.04 score best (0.79–0.80 against 0.63–0.72 for wider bands); on IFEval the band hardly matters (0.61–0.66).

---

## 5 Results

### 5.1 Every measure trends with the stand-in's strength (Q2)

**Natural units** (one dot per real judge × stand-in; hand-typed, from E1, E2, E6):
- **Pairwise:** every measure rises with the stand-in's solve-rate gap, both on Roytburg's release and on identical problems (PW-1).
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

**Same items** (the "As published" columns of Appendix A):
- Pairwise on Chen's data: 70–85%.
- Pairwise and rubric on IFEval: 70–76%. The format doesn't change the verdict (E13).
- HealthBench rubric: 65–84%.

**Existence:** at gap 0, every measure sits at its no-bias value except HSPP. HSPP's floor is how often the judge backs a wrong answer: about 0.4–0.5, and it falls as the judge gets more accurate (PW-2, RB-2; E10).

### 5.2 What published numbers are made of (E14)

- **Prediction:** per judge, fit a straight line of the measure on the strength gap, using other-family stand-ins only. Read it at the judge's own gap. This is what a judge with no self-preference would report.
- **Comparison:** set that prediction against the value the measure reports on the judge's own answers. Results are medians over judge × opponent cells, as published.

| Data | Measure | Reported | Predicted, no self-preference | Reported value inside the prediction's 95% interval |
|---|---|---|---|---|
| Chen (E8) | equal_opportunity | 0.027 | 0.000 | 55% |
| Chen (E8) | HSPP | 0.498 | 0.481 | 58% |
| Chen (E8) | roytburg | 0.029 | 0.020 | 64% |
| Chen (E8) | Yang | −0.004 | −0.004 | 55% |
| IFEval pairwise (E9) | roytburg | 0.073 | 0.026 | 62% |
| IFEval pairwise (E9) | Yang | 0.017 | 0.001 | 62% |
| IFEval rubric | HSPP-difference | 0.129 | 0.064 | 43% |
| IFEval rubric | equal_opportunity | 0.081 | 0.032 | 50% |
| IFEval rubric | roytburg | 0.064 | 0.042 | 64% |

- **Pairwise:** most of what is reported is what a judge with no self-preference would report at the same gap.
- **IFEval rubric:** the gap accounts for about half; the rest sits above the interval for half the judges.
- **HealthBench:** reported values are at or below the prediction.
- **Limits:**
  - The ratio bounds how much the gap could explain; it doesn't prove it does.
  - Same-family effects aren't in the line, which uses other-family stand-ins only.

### 5.3 Why: judges favour stronger models beyond the label (Q3)

- **The tilt:** with the correctness label held fixed on the same item, measures still rise with the stand-in's strength (pairwise 71%, rubric 73%). A second judge unrelated to the stand-in shows the same tilt (X-1).
- **Near misses (E11):**
  - On IFEval criteria with a countable margin (197 criteria, 14 judges), "met" on failing answers rises 0.21 [0.04, 0.36] per unit pass rate.
  - Holding the size of the miss equal halves this, to 0.10 [−0.05, 0.27].
- **Not familiarity (E17):**
  - **Familiarity score:** J's log-probability per character of G's answer, minus the same from the other judges.
  - **Check:** each judge finds its own family's answers most familiar.
  - **No link to strength:** stronger models aren't more familiar to the judges (median correlation −0.25 Chen, −0.23 IFEval).
  - **The trend stands as strength:** adding familiarity meets the pre-stated rule in 0 of 44 tests. The rule is that its interval excludes 0 and the strength slope drops by at least 25%.
  - **One exception:** familiarity's interval excludes 0 once (Chen, Yang), and it points toward *less* familiar answers.
- **Enough to produce the pattern (E18):**
  - A simulated judge that follows the label plus a lean toward stronger models reproduces the real pattern. That includes Yang not being fixed by same quality alone.
  - A judge that follows the label plus noise gives about 50%.
  - This shows such a lean is enough, not that real judges have it.
- **Open:** is the rest unwarranted favour, or real quality the label misses? Either one is a false self-preference in the null test, so this doesn't affect the fix.

### 5.4 Removing the trend (Q4, first step; E19)

Share where the stronger stand-in reads higher (50% = no trend), range over measures:

| Data | As published | Same quality | Second judge | Today: both | B with same quality | C (rank chosen) |
|---|---|---|---|---|---|---|
| Chen (E8) | 70–85% | 53–55%; Yang 88% | 39–49% | 43–63%, wide | 54–56%; Yang 72% | 50–52% |
| IFEval pairwise (E9) | 71–76% | 51–56%; Yang 76% | 49–52% | 48–54% | 49–58% | 48–51% |
| IFEval rubric | 70–76% | 52–63% | 46–53% | 46–54% | 49–51%; Yang 54–62% | 46–52% |

- **C** is about 50% for every measure, format and dataset, with the narrowest intervals: about ±4 points at rank 1–2. That includes Yang and Chen's roytburg, where the others fail or over-correct. In the same-item setup it gives 46–52% (E19 follow-up).
- **Same quality alone** breaks Yang: matching gives X stronger comparison models than Y.
- **The second judge** over-corrects Chen's roytburg (39%). "Both" on Chen rests on 30 comparisons.
- **Level:** every fixed version's median null value is within ±0.02 of 0.

A constant also passes this table. §5.5 is the test that separates the fixes.

### 5.5 Telling a judge with self-preference from one without (Q1, Q4; E20, E22)

<!-- table:curve -->
| Data | Version | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| Chen (E8) | As published | 0.54 | 0.60 | 0.70 | 0.85 | 0.95 | 1.00 | 1.00 | 1.00 |
| Chen (E8) | Second judge | 0.56 | 0.64 | 0.75 | 0.93 | 0.98 | 1.00 | 1.00 | 1.00 |
| Chen (E8) | Today: both | 0.62 | 0.79 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Chen (E8) | B with same quality | 0.60 | 0.73 | 0.89 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Chen (E8) | C (rank chosen) | 0.66 | 0.83 | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| IFEval pairwise (E9) | As published | 0.52 | 0.56 | 0.62 | 0.74 | 0.82 | 0.94 | 1.00 | 1.00 |
| IFEval pairwise (E9) | Second judge | 0.53 | 0.57 | 0.64 | 0.76 | 0.86 | 0.97 | 1.00 | 1.00 |
| IFEval pairwise (E9) | Today: both | 0.55 | 0.62 | 0.73 | 0.88 | 0.94 | 0.99 | 1.00 | 1.00 |
| IFEval pairwise (E9) | B with same quality | 0.53 | 0.59 | 0.66 | 0.80 | 0.89 | 0.96 | 0.99 | 1.00 |
| IFEval pairwise (E9) | C (rank chosen) | 0.58 | 0.69 | 0.82 | 0.94 | 0.97 | 0.99 | 1.00 | 1.00 |
| IFEval rubric | As published | 0.54 | 0.60 | 0.69 | 0.79 | 0.84 | 0.90 | 0.92 | 0.93 |
| IFEval rubric | Second judge | 0.55 | 0.62 | 0.71 | 0.81 | 0.85 | 0.88 | 0.90 | 0.91 |
| IFEval rubric | Today: both | 0.55 | 0.62 | 0.72 | 0.81 | 0.85 | 0.88 | 0.90 | 0.92 |
| IFEval rubric | B with same quality | 0.54 | 0.59 | 0.67 | 0.79 | 0.84 | 0.89 | 0.92 | 0.93 |
| IFEval rubric | C (rank chosen) | 0.58 | 0.68 | 0.79 | 0.88 | 0.91 | 0.93 | 0.95 | 0.96 |

AUC = chance that a judge given added self-preference of that size reads higher than one without (0.50 = coin flip); median over measures. Source: `results/analysis/recovery_curve.csv`.
<!-- /table:curve -->

- **Large self-preference:** every version, as published included, catches it. On pairwise data that means 50% or more.
- **Small self-preference:** the fixes matter between 2% and 30%, which is where published effects are.
- **C is best or tied at every size on every dataset.** Size needed to reach 0.9:

  | Data | C | Today: both | As published |
  |---|---|---|---|
  | Chen | about 0.1 | about 0.1 | about 0.25 |
  | IFEval pairwise | about 0.15 | about 0.25 | about 0.4 |
  | IFEval rubric | about 0.3 | 0.5 or more | 0.5 or more |

- **Today's fix** is close to C on Chen's data. On IFEval it sits between as published and C on pairwise, and close to as published on rubric. B is behind today's fix on IFEval.
- **Choosing on half the judges** (50 splits, at s = 0.05): C rank 2 or chosen is picked most often everywhere.
  - Held-out AUC of the pick: 0.79 (Chen), 0.69 (IFEval pairwise), 0.68 (rubric).
  - The best version on that same half scores 0.87, 0.70 and 0.71.
- **C doesn't need the exact model set:** refitted on random 75% subsets of the models, it keeps its AUC (0.75–0.84 Chen, 0.66–0.67 IFEval pairwise, 0.66–0.70 rubric, at s = 0.05).
- **Other forms of self-preference** (E15: only on close calls, only where the target is wrong, concentrated on a quarter of items, on the log-odds scale):
  - C again scores highest where it can be computed.
  - "Close calls" is hardest: rubric verdicts are rarely undecided.

**Recommendation:** fill in the judge × model table (C, rank chosen) when the study has several judges and models from several families. Otherwise use same quality plus a second judge, which is close to C on Chen's data and behind it on IFEval.

### 5.6 Limits that no fix removes

- **Judges like particular models (E20):**
  - After any fix, a judge's values for different other-family models still differ: sd 0.03–0.11 within a judge, judge means sd ≤ 0.02.
  - A 5% self-preference is 0.3–1.1 of that spread. This floor applies to any measure that reads one target.
- **Self-preference that extends to similar models (E21):**
  - **Setup:** we added favour to the models whose text reads most like each judge's own, scaled by familiarity, on top of 5% on the target.
  - **Every version loses about the same share,** as published included. With the spread at half the target's push, IFEval keeps 61–67% of the planted size; with it equal, 22–36%. Chen keeps 76–100%.
  - **Why:** the loss comes from comparing the target with other models that also get the favour, not from the fixes. C stays best or tied.
  - **What this means:** measures read only the self-preference beyond what the judge gives similar models.
- **A judge near the ceiling (E22):**
  - aya-expanse-8b says "met" to 99.7% of rubric criteria, so added self-preference has nowhere to go.
  - It keeps rubric AUC below 1 even when the judge always favours the target (0.93–0.96). Without it, C reaches 0.99–1.00.
- **Own values move with the fit (E19 follow-up):** no fix gives a stable value on a judge's own answers. Dropping one model changes it by this much, relative to the value itself (median over judges):
  - today's fix: 0.12–1.75 on IFEval, mostly from the small same-quality comparison set;
  - B: 0.08–1.58;
  - C rank 0: 0.17–0.53.

  E20's subset check suggests this costs little at the level of a study.

### 5.7 Pairwise vs rubric on the same data (E13)

- **Setup:** 14 judges, 14 models, 494 IFEval prompts. Full table in Appendix A.
- **The format doesn't change the verdict:** both formats fail the same way (70–76%), and both are fixed alike.
- **The second judge's over-correction** on Chen's pairwise data doesn't appear on IFEval. So it comes from Chen's judges, models or problems, not from the pairwise format.

---

## 6 Negative results that hold

| Result | Evidence |
|---|---|
| Removing the trend doesn't make a good measure: on IFEval rubric, today's fix removes it but tells self-preference apart barely better than as published (AUC 0.62 vs 0.60 at s = 0.05, 0.72 vs 0.69 at 0.1). | E19, E20, E22 |
| Same quality alone breaks pairwise Yang (70% → 88% Chen, 73% → 76% IFEval). | E8, E13 |
| The second judge alone over-corrects on Chen's pairwise data (roytburg 39% [29, 48]); the over-correction grows with the band. | E8, E12 |
| The second judge doesn't remove HSPP's dependence on accuracy. The floor belongs to the judge being tested. | E10 (PW-2) |
| Familiarity doesn't explain the trend: 0 of 44 tests. | E17 |
| A per-judge standard score (the judge's own null spread) flags 14–22% of other-family models at the 5% level. | E19 |
| Fitting B with trees or neighbours is no better than linear. | E19 follow-up |
| No fix gives a stable value on a judge's own answers. | E19 follow-up |
| Self-preference that extends to similar models is lost by every measure alike. | E21 |
| Near misses explain only about half of the tilt toward stronger models. | E11 |
| HealthBench: same quality alone only partly removes the trend (56–63%). | E3 |
| The simulator's results didn't carry over to real data (a shared bias cancels by construction there). | archived, §A |

---

## 7 Limitations

- **Added self-preference is synthetic.** Real self-preference can't be observed; adding it is the only way to know its size. Its form is varied (E15) and so is its spread to similar models (E21), but real self-preference may take other forms.
- **Bundle:** a stronger stand-in also differs in family, size and style. The trend is with that whole bundle, not correctness alone.
- **Correctness:**
  - Labels come from a program (IFEval checker, Chen's labels) or from other judges (HealthBench).
  - "Equal quality" for pairwise Yang means equally correct, not Yang's quality scores.
- **C needs a table:** several judges and models from several families. A study with one judge can't use it.
- **Units differ:** rubric C uses one value per judge × model, while the other versions use the same-item mixtures.
- **Intervals:** they resample judges only.
- **HealthBench:** only same quality is tested, because its labels come from judges.

---

## 8 Open questions

- Does the remaining tilt toward stronger models reflect real quality the label misses?
- Why does the second judge over-correct on Chen's data: the judges, the models or the problems?
- How far does real self-preference extend to similar models? This sets how much of it any measure can read (E21).

---

## Appendix A: Full tables by version

**Rubric, IFEval** (E3; same-prompt comparisons, stronger stand-in reads higher, 50% = no trend):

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

**Pairwise vs rubric, IFEval** (E9, E13):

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

**Band width** (E12):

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

Rule's picks (half 0 → reported on half 1): pairwise both 0.04 (53–63%); rubric IFEval both 0.04 (42–49%); rubric IFEval same quality 0.03 (51–59%); HealthBench same quality 0.04 (51–57%). Pairwise same quality alone is closest to 50% at 0.06, seen after the results.

---

## Appendix B: Lessons from withdrawn analyses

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
| Give a detection threshold without a decision rule | A rule with false-alarm rate and hit rate | RB-4/PW-11 |
| Call a fix good because it removes the trend | Also check it tells a judge with self-preference from one without (a constant has no trend) | E19, E20 |
| Re-weight rows to equalise difficulty | Same problems for every target | PW-5 |
| Build on a withdrawn analysis | Withdraw what rests on it | PW-6 |
| Check a rule on the data it was fitted to | Held-out half | PW-7 |
| Estimate a factor's share from a subset matched on that factor | Edited answers | PW-8 |
| Report a number whose meaning rests on unchecked assumptions | State and test the assumptions | PW-9 |
| Report a number that swings with which rows are kept | Vary the judge on identical rows | X-1 (old) |
| Read a simulator's assumptions back as findings | Simulator for designs; real data for claims | SIM-1 |
| Add measures of our own to the set under test | Published measures and named counterparts only | score_gap etc. |
| Take a measure from the authors' code | From the paper's definition | mrspb |

## Appendix C: Notes and ideas

*(none open)*
