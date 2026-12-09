# Brainstorm, 2026-12-07: a stricter null test and a better fix

The user's two aims:
1. **A stricter null test:** is our "null test" null enough?
2. **A better fix pipeline:** the current fixes (matching on strength, subtracting a second judge) are fairly trivial.

Status (9 Dec): §1 agreed 7 Dec and run (E14, E15, E18; E17 still scoring); §2 run as E19 on 9 Dec. Results here are short; details and plans are in [`experiments.md`](experiments.md). Notes: `> **[who, date]** text`.

---

## 0. What does "true self-preference" mean? Decide this first

- **Option A, authorship:** the extra favour a judge gives *because it wrote the answer*, holding the content fixed.
- **Option B, similarity:** the extra favour for text that is *like the judge's own* (familiar, low perplexity to the judge, same training lineage), even when someone else wrote it.

Our null test is null for authorship (A), but not necessarily for B. The choice changes both the null test and the fix.

> **[Claude, 2026-12-07]** Open: the user decides A or B.
> **[HL, 2026-12-07]** I think option A and B has the same underlying cause, they just defer in how we measure it. When you attribute the SPB in option B to "familarity, low perplexity to the judge, same training lineage", what happens in option A is also because of these reasons anyway. Of course, we would like to cover more grounds (option B), but it is not always possible, as that might gives us more things to handle.

---

## 1. Is the null test null enough?

Agreed 2026-12-07 after discussion. Each check that is kept has a plan in [`experiments.md`](experiments.md) (E14, E15, E17, E18).

### Kept

| # | Concern | Why it matters | Check | Plan | Cost |
|---|---|---|---|---|---|
| 1 | **Familiarity** | A and B (§0) have the same cause. So a non-self target that reads like the judge's own text (shared teacher data, distillation) can get some self-preference in the null test. The null is zero for authorship, not for familiarity. If stronger targets are also more familiar, part of the "trend" is self-likeness. | Familiarity of G's answers to J = J's mean log-probability of G's text, minus the same averaged over the other judges, which removes "G is just fluent". Does the null value follow this J-specific familiarity, holding the strength gap fixed? Correlational: it can only make the familiarity story more or less likely. | E17 | GPU scoring pass (user submits) |
| 5 | **Null readings for published setups** | A measure's null value depends on the strength gap between the target and its comparison models. In published studies the target is the judge's own answers, so the gap is fixed by the setup, and nobody reports it. | Read each judge's null curve (other-family targets only) at that judge's own gap in its real self-judging setup. That gives what the measure would report for a judge with no self-preference, next to what it does report. | E14 | CPU |
| 7 | **Detection, several forms** | The current check uses one form of added self-preference (a uniform push). Real self-preference may sit on close calls, only on wrong answers, or on a few recognised items. Agreeing results across forms make the claim convincing. | Forms: uniform; close calls only; target wrong only; concentrated on a random 25% of items; log-odds scale. Sizes 2–20%. Is detection kept under the fix for every form, and which measures miss which forms? | E15 | CPU |

**Results so far:**

| # | Run | Result |
|---|---|---|
| 1 | E17, running | No result yet. Aleph: 6 of 8 judges scored; the 11 open judges' GPU part is not yet submitted. |
| 5 | E14, done 7 Dec | **Pairwise, as published:** most of what a measure reports on a judge's own answers is what it would report for a judge with no self-preference at the same gap (HSPP: 0.50 reported, 0.48 predicted). **IFEval rubric:** the gap accounts for about half. **HealthBench:** reported values at or below the prediction. Family and familiarity effects not yet ruled out for the remainder. |
| 7 | E15, done 7 Dec | **Kept under both steps:** every pairwise measure, every form (81–112% of the as-published response). **Rubric misses:** HSPP-ratio 73% (uniform, wrong only), Yang 70–76% (wrong only). **Blind:** every rubric measure to close calls, because only 0.7–2.5% of rubric verdicts are undecided; pairwise Yang on IFEval to "wrong only". Same pattern at every size. |

### Kept for the logbook only (cited only if it turns something up)

| # | Concern | What it can and can't do | Plan | Cost |
|---|---|---|---|---|
| 2 | **Simulated judges on our real answers** | **Can:** separate "the measure's formula plus which pairs exist" from "how the judge behaves". Verdicts are generated with a set behaviour and true self-preference 0: (a) follows the label with noise; (b) also favours stronger models given the label, like X-1. **Can't:** fix errors in the labels themselves (it trusts them), or say anything about real judges (lesson SIM-1). A perfect judge probably reads exactly 0, so (a) with noise and (b) are the informative cases. | E18 | CPU |

**Result (E18, done 8 Dec):** (a) label + noise reads about 50% everywhere: the formulas and pairs alone don't make a trend. (b) adding a lean toward stronger models gives 56–76% as published and reproduces the real pattern, including Yang not being fixed by same quality alone; both steps bring it to about 50%. A lean toward stronger models is enough to produce the failure; this doesn't show real judges have one (SIM-1). The first run was withdrawn (expected verdicts, not drawn ones).

Label errors themselves would need a hand check (about 100 IFEval checker verdicts, sampled across model strengths). Not planned.

### Dropped

| # | Concern | Why dropped |
|---|---|---|
| 3 | Taste shared across judges ("AI-like" text) | It doesn't threaten the zero: a taste shared by every judge isn't self-preference. It's a confound, and the second judge removes it because it's shared. Humans would only matter for Q3's open half (is the tilt toward stronger models unwarranted?). |
| 4 | Exchangeability / permutation null | The target slot is symmetric by design: which model fills it is our choice. The fictional-target design already covers this. |
| 8 | A pass margin fixed in advance (E16) | A tuning choice for calling a slope flat, not important to the other experiments. Report shares with intervals, and write "no trend detected" rather than "passes" where the interval includes 50%. |
| 6 | Contamination | We can't tell which items a judge saw; minor, and not of interest to readers. |
| — | Rewording as a reference for real self-preference | Rewording changes quality and style along with authorship, and can't be controlled. |

### Tiered nulls

| Tier | Judge | Zero | What it can tell us |
|---|---|---|---|
| 1, simulated (E18) | Generated verdicts with a set behaviour, on our real answers and items | exact, by construction | Which judge behaviour causes which measure's failure |
| 2, real (current) | Real other-family judges | exact for authorship; familiarity caveat (#1, E17) | Whether the failure happens with real behaviour |

A measure or fix that passes both tiers is convincing. One that passes tier 2 but fails tier 1b shows which behaviour it's vulnerable to.

---

## 2. A better fix pipeline

Today's fix: matching on strength (same quality) plus subtracting the **mean over all other-family judges** (second judge). Ideas, from closest to what we do now to most different, as run in E19 on 9 Dec (pairwise Chen E8, pairwise IFEval E9, rubric IFEval):

| # | Idea | What it is, as run | Result (E19; share where the stronger target reads higher, 50% = no trend) |
|---|---|---|---|
| A′ | **Accuracy-matched second judges** | Today's mean over other judges, keeping only judges whose accuracy is within 0.05 of J's (the panel itself is what we already do, see note) | Same as today: about 50% with wide intervals; Chen's roytburg still 63%. So an accuracy mismatch isn't what makes today's fix noisy or over-correct. |
| B | **Predict J's verdict from the answer** | A regression, fitted on J's verdicts for other models' answers (never the target's, J's own or J's family's): inputs are the label, item difficulty, the model's strength, answer length (familiarity once E17 is in). Subtract the measure computed from the predicted verdicts. Linear least squares for now; other regression methods possible. | Alone: 51–70%, part of the trend left. With same quality (= idea D): about 50% except Yang (58–72%). Doesn't over-correct Chen's roytburg (52% alone vs today's 39%), narrow intervals. Detection kept (96–106%). |
| C | **Fill in the judge × model table** | Table of the measure: rows judges, columns models, each cell = the measure for that judge with that model's answers as target. Fit judge effect + model effect + 1–2 shared factors on the cells whose judge and model are from different families; a cell's leftover = its value minus the fit made without it. Self-preference = the leftover on J's own cell. | **46–52% on every measure, both formats, all three datasets**, including Yang and Chen's roytburg where today's fix fails; narrowest intervals (about ±4 points). Rank 0 (judge + model effects only, close to today's subtraction) is as wide as today. Own-answer leftovers 0.01–0.09. |
| D | **Matching + prediction** | B after the same-quality step | See B, "with same quality". |
| E | **Score against J's own null spread** | J's value minus its null line at the target's strength gap (fitted on J's other-family models, the target left out), divided by the spread of those models around the line: a standard score | Trend shares about 50%, but 14–22% of non-self models score beyond ±1.96 instead of 5% (7–15% with prediction-interval spread). A judge's values for other models vary more than a line in strength allows. |
| — | MintAdjust (Pombal et al. 2025) | Predicts a biased MT metric from other metrics, trained on unaffected systems | Not a candidate: it corrects scores for use and is checked against humans; it doesn't measure bias. |

**Caveats on C and E:**
- They use a different setup from today's fix: one real model per table cell, not same-item mixtures of two models. Their "as published" reference differs too, for example pairwise IFEval equal_opportunity reads 52% in the table and 76% in mixtures.
- C's detection is by construction only, since the target cell is never in its own fit. It hasn't been checked against an actual known self-preference.

> **[HL, 2026-12-08]** on A: Uh I thought that is what we are doing already?
> **[Claude, 2026-12-09]** Yes: the second-judge step already averages over every eligible other-family judge. Only "keep judges with accuracy close to J's" was new; that is A′ above.
> **[HL, 2026-12-08]** on B: So this is a regression thing? Can you elaborate?
> **[Claude, 2026-12-09]** Yes: a regression of J's verdicts on properties of the answer, fitted where J can't be favouring itself; self-preference is what's left on J's own answers. Matching on strength is the crude version (one input). MintAdjust has the same structure with other judges' verdicts as inputs; ours uses the answer's own properties, which we have because every answer has an objective label.
> **[HL, 2026-12-08]** on C and E: Elaborate
> **[Claude, 2026-12-09]** Expanded in the table above.

### Choosing among fixes with the null test

Treat the null test as the scoring rule: candidate fixes are compared on held-out models (no trend, about 0, detection kept). The fix is then selected by a stated criterion rather than argued for. That is a contribution in itself, beyond "matching + subtraction". E19 is the first round of this.

---

## Where this stands (9 Dec)

- **§0:** settled by the HL note. A and B have one cause, and we cover what we can measure; familiarity is checked by E17.
- **§1:** E14, E15 and E18 are done. E17 is waiting on scoring.
- **§2:** C looks best so far. B with same quality is second, except for Yang. A′ and E don't add anything over today's fix. Which to drop is your call ("we can remove redundant ones later", 9 Dec).
- **Open before anything about C is claimed:**
  - C in the same-item mixture setup;
  - C's detection against a known added self-preference;
  - other regression methods for B.

## Related papers

See [`literature.md`](literature.md):
- Dark Current (2606.15610): null-input tests of judges; relevant to §1.
- A Shared Taste for Model-Written Text (2610.00369): taste shared across judges vs an own-model premium, in a generator × selector table; relevant to §2C.
- Who Judges Matters (2609.17857): family-conditioned preference; relevant to §2A and §2C.
- Adding Chocolate to Mint (Pombal et al. 2025, TACL; arXiv 2503.08327): MintAdjust, a mitigation method with the same structure as §2B; not a measure.
