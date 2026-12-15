# How the fixes work, in plain language

A companion to `paper.md` §4.4. It explains each fix with a small worked example, then where the table fill (C) comes from.
The numbers in the examples are made up to show the arithmetic; real results are in `experiments.md` (E19–E24). Yang et al.'s measure was dropped from the audit on 15 Dec; the numbers here leave it out.

---

## 1 The problem every fix tries to solve

- **Words used below:**
  - **Judge:** the model doing the grading.
  - **Target:** the model whose answers we treat as the judge's own.
  - **Self-preference measure:** a number computed from the judge's verdicts on the target. It should be 0 when the judge has no self-preference.
  - **Null test:** the judge wrote none of the answers, so the true self-preference is 0.
- **Example measure, HSPP:** how often the judge picks the target's answer when the target is wrong and the opponent is right.
- **What goes wrong:**
  - A judge with no self-preference still sometimes picks wrong answers: when the wrong answer looks better written, or almost right.
  - Stronger models' wrong answers look more convincing, so HSPP reads higher for a stronger target, with no self-preference anywhere.
  - Every published measure has this problem: on the same items, the stronger target reads higher in 70–85% of comparisons.
- **What every fix does:** it subtracts an estimate of "what this judge would give this kind of answer anyway". The fixes differ in where that estimate comes from.

---

## 2 Today's fix, from prior work: same quality + a second judge

### Step 1: compare with models of the same quality

- **Rule:** keep only comparison models whose solve or pass rate is within 0.04 of the target's.
- **Measures with a comparison term** (roytburg, HSPP-difference): their comparison term uses only those models.
- **Measures without one** (HSPP, equal opportunity): subtract the same measure computed on those models.

**Example.** The target solves 80% of problems. The judge's HSPP on it is 0.30.

| Model | Solve rate | Judge's HSPP on it | Kept? |
|---|---|---|---|
| target | 0.80 | 0.30 | — |
| A | 0.78 | 0.26 | yes (within 0.04) |
| B | 0.83 | 0.28 | yes |
| C | 0.60 | 0.12 | no (too weak) |

- **With same quality:** 0.30 − mean(0.26, 0.28) = **0.03**.
- **With every comparison model:** 0.30 − mean(0.26, 0.28, 0.12) = 0.08, inflated because C is weak.
- **Weakness:** often only one or two models fall in the band, so the value moves a lot when one is dropped (E19 stability).

### Step 2: subtract a second judge

- **Rule:** compute the same value with a different judge K on the same rows, and subtract it.
  - K must come from another family than the judge and the models involved.
  - K's own family is also left out of the comparison models.
- **Idea:** K also finds strong models' wrong answers convincing. What K shares with the judge is not self-preference.

**Example.** The judge's value is 0.30. Two second judges give 0.24 and 0.20 on the same rows. Fixed value: 0.30 − 0.22 = **0.08**.

- **Weakness:** it assumes the second judge leans toward strong models exactly as much as the judge does. On Chen's data it over-corrects: roytburg falls to 39%, below the 50% that would mean no trend.

### Both steps

Same quality first, then subtract a second judge's same-quality value. This is "today's fix" or "both" in the tables.

---

## 3 Fix B: a stand-in judge built from the answers

- **Idea:** instead of a real second judge, build a fake one that copies the judge's habits but can't know which model is the target.
- **How:**
  1. Describe every answer by a few features: right or wrong (the label), how hard the item is (share of models getting it right), how strong the model that wrote it is, how long it is, and (pairwise) which position it was shown in.
  2. Fit a regression, linear or logistic, that predicts the judge's verdict from those features.
     - The target's own answers, the judge's own answers and the judge's family are left out of the fit.
     - So the stand-in learns "this judge likes long answers from strong models on easy items", not "this judge likes model X".
  3. Predict the judge's verdicts on the target's answers with the stand-in, and compute the measure on the predictions.
  4. Subtract that from the real value, as with a second judge.

**Example.** The judge's real HSPP on the target is 0.30. The stand-in, seeing the target's answers (wrong, long, from a strong model), predicts the judge would pick them 0.25 of the time. B's value: 0.30 − 0.25 = **0.05**.

- **Weakness:** the stand-in only removes what the features describe. A judge's taste for a particular model's style isn't in the features, so it stays.
  - B alone leaves part of the trend (51–63%).
  - With same quality, B is about 50% (49–56%).
- **Tried and dropped:** other fits (neighbours, trees) were no better (E19).

---

## 4 Fix C: fill in the judge × model table

### The idea

- **The table:** one row per judge, one column per model. Each cell holds the measure's value for that judge grading that model.
- **The cell we want** (judge J grading the target) is hidden, and the rest of the table predicts it.
- **C's value** is the real cell minus the prediction: how much more J favours the target than J's habits and the target's general appeal explain.

### Worked example (rank 0: judge effect + model effect)

HSPP-difference, 4 judges × 4 models. M1 is the strongest model and the target for J1. J1's real value on M1 is **0.20**; it is hidden while fitting.

|  | M1 | M2 | M3 | M4 |
|---|---|---|---|---|
| J1 | **(0.20, hidden)** | 0.10 | 0.04 | 0.02 |
| J2 | 0.14 | 0.08 | 0.03 | 0.01 |
| J3 | 0.12 | 0.07 | 0.01 | −0.02 |
| J4 | 0.16 | 0.09 | 0.05 | 0.02 |

1. **Model effect:** everyone reads M1 high, because M1 is strong. The other judges average 0.14 on M1.
2. **Judge effect:** on the models everyone graded (M2–M4), J1 averages 0.053 and the other judges average 0.038. So J1 reads 0.016 higher than the others in general.
3. **Prediction for J1 on M1:** 0.14 + 0.016 = **0.156**. A least-squares fit of judge + model effects gives the same number.
4. **C's value:** 0.20 − 0.156 = **0.044**.

For comparison, on the same table:

| Approach | Value | What it misses |
|---|---|---|
| J1 on M1 minus J1's mean on other models (like as published) | 0.20 − 0.053 = 0.147 | M1 is strong; everyone reads it high |
| J1 on M1 minus other judges on M1 (like a second judge) | 0.20 − 0.14 = 0.06 | J1 reads everything a bit higher |
| C, rank 0 | 0.044 | — |

### Rank 1 and 2: shared patterns

- **What rank 0 assumes:** every judge reacts to model strength by the same amount. Real judges don't.
  - Example: if J4 rewards strong models more than J3 does, a strong model's lead over a weak one is bigger in J4's row than in J3's. Rank 0 can't express that.
- **Rank 1 adds one shared pattern:** each model gets a score (say, how polished it is), and each judge gets a weight (how much it cares about polish). The prediction adds weight × score.
- **Rank 2 adds a second pattern.**
- **Chosen rank:** per judge, the rank that best predicts other judges' hidden cells, picked before looking at the target cell.
  - Rank 1 was picked for 76% of rubric judges.
  - On pairwise data, rank 1 or 2 was picked about equally.
- **Why it helps:** a judge that strongly rewards polish would otherwise look like it favours every polished target. The shared pattern explains that away, and only favour the table can't explain stays.

### What C needs, and its limits

- **A table:** several judges and models from several families. One judge alone can't use it.
- **Cells from different families only** go into the fit, so same-family favour isn't learned as "normal".
- **What it reads:** only favour beyond what the judge gives models like the target. If self-preference also extends to models that write like the judge, C, like every measure, sees only part of it (E21).
- **Stability:** the value on a judge's own answers moves when one model is dropped from the table (E19 follow-up). But C keeps its ability to tell self-preference apart on random 75% subsets of the models (E20).

---

## 5 How the fixes are compared

- **Trend (E19):** does the measure still read higher for stronger targets with no self-preference? 50% = no.
  - Not enough on its own: a measure that always outputs 0 also scores 50%.
- **Telling self-preference apart (E20, E22):**
  - Add a known self-preference to half the judges: raise their chance of favouring the target by a share s of the remaining room.
  - Score: how often a judge with it reads higher than one without (0.5 = coin flip; a constant scores 0.5).
  - At 10% added: as published 0.65–0.68; today's fix 0.71–0.95; C 0.79–0.94.
- **Telling sizes apart (E24):** add s1 to some judges and s2 to others; how often does a judge given more read higher?

---

## 6 Where C comes from (prior work)

C is not a new estimator. It brings two existing ideas to self-preference measurement; what is new is checking it, together with the published measures, where the true self-preference is known.

### 6.1 Psychology: the social relations model (Kenny; Kwan et al. 2004, 2008)

- **The setting:** a group of people, where each person rates every other person and also themselves (a "round robin"), e.g. "how intelligent is this person, 1–7".
- **Every rating splits into parts:**
  - **perceiver effect:** how generous this rater is with everyone (our judge effect);
  - **target effect:** how highly everyone rates this person (our model effect);
  - **relationship effect:** what is special about this rater–person pair.
- **Self-enhancement** (Kwan et al. 2004, "an interpersonal approach"): a person's self-rating minus their perceiver effect and their target effect. Both effects are estimated *without* the self-ratings.
- **Example:**
  - Ana rates herself 6. She is a generous rater: her ratings of others are 0.5 above the group's.
  - Others rate Ana 4.5 on average.
  - Her expected self-rating is 4.5 + 0.5 = 5, so her self-enhancement is 6 − 5 = **1**.
- **How it maps to C at rank 0:** Ana rating herself is the judge grading its own model; her generosity is the judge effect; how others see her is the model effect.
- **Why they proposed it:** earlier indices compared a self-rating either with others' ratings of you (ignores that some people are generous to everyone) or with your ratings of others (ignores that some people really are better). Kwan et al. showed that each older index mixes in one of these. That is the same problem the published self-preference measures have with model strength.
- **The difference for LLMs:** judges and models are not always the same set, and we add shared patterns (rank 1–2).

### 6.2 Causal inference: filling in a table to estimate an effect (Athey et al. 2021; Xu 2017)

- **The setting:** a table of units × time, e.g. US states × years of some outcome. Some cells are "treated", e.g. a state after it passed a law.
- **The question:** what would the treated cells have been without the treatment?
- **The method:**
  1. Fit a model with a few shared patterns (low rank) to the untreated cells only.
  2. Predict the treated cells from that fit.
  3. Effect = observed − predicted.
  - Athey et al. call this matrix completion; Xu calls it generalized synthetic control.
- **How it maps to C:** the judge's own cell is the "treated" cell, and self-preference is the treatment. C hides it, fits the rest, and reads observed − predicted.
- **What this lineage gives us:**
  - a well-studied estimator;
  - ready ways to pick the rank (by predicting held-out cells, as we do);
  - a known weakness: the prediction is only as good as the untreated cells' resemblance to the treated one. For us, that is E21's spread to similar models.

### 6.3 The nearest LLM paper: Awuni et al. 2026 ("Who Judges Matters"), a second-judge step at family level

- **Setup:** 4 open-weight families (Llama 3.1, Qwen 2.5, Gemma 2, Yi 1.5), two sizes each, all acting as both judges and candidates. Pairwise judging on 194 prompts (MT-Bench, AlpacaEval 2.0, WildBench).
- **What they measure:** family preference, not self-preference: a judge never grades its own outputs, only those of its family.
- **Their argument:**
  - The usual statistic is a judge's support for its own family minus its support for other families, i.e. along the judge's row.
  - That statistic tracks the family's ability (r = 0.95 with a Bradley–Terry strength score), because strong families get more support from everyone.
  - Their fix reads down the column: own-family support minus the support other judge families give the same answers.
    - This is the second-judge step (§2), applied at family level to raw support.
    - It equals C at rank 0 only when judges have no overall offset. In their design each judge's support sums to a fixed total, so the two coincide.
    - In general they differ: in §4's example, the second judge gives 0.06 and C at rank 0 gives 0.044, because C also removes J1's habit of reading everything a bit higher.
  - **What reading down the column assumes:** every judge reacts to the same answers in the same way. That fails when judges differ in taste or generosity.
    - In our data the second judge over-corrects on Chen (roytburg 39%).
    - On the planted test at 10% added it barely beats as published (Chen 0.75 vs 0.70; IFEval pairwise 0.64 vs 0.62), while C with shared patterns reaches 0.94 and 0.82.
- **Their checks against a null:**
  - a permutation test;
  - a placebo with shuffled family labels, centred near zero.
- **Differences from our work:**
  - the own cell is not held out of their fit (it is only excluded from the column baseline);
  - no judge offset, and no shared patterns;
  - no added (planted) self-preference;
  - no head-to-head comparison of the published measures.

Full table of related papers: `literature.md`, "Prior art for the table fill (C)".
