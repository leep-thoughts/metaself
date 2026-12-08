# Brainstorm, 2026-12-07: a stricter null test and a better fix

The user's two aims:
1. **A stricter null test:** is our "null test" null enough?
2. **A better fix pipeline:** the current fixes (matching on strength, subtracting a second judge) are fairly trivial.

Nothing here has been run or agreed yet. Notes: `> **[who, date]** text`.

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

### Kept for the logbook only (cited only if it turns something up)

| # | Concern | What it can and can't do | Plan | Cost |
|---|---|---|---|---|
| 2 | **Simulated judges on our real answers** | **Can:** separate "the measure's formula plus which pairs exist" from "how the judge behaves". Verdicts are generated with a set behaviour and true self-preference 0: (a) follows the label with noise; (b) also favours stronger models given the label, like X-1. **Can't:** fix errors in the labels themselves (it trusts them), or say anything about real judges (lesson SIM-1). A perfect judge probably reads exactly 0, so (a) with noise and (b) are the informative cases. | E18 | CPU |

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

Today's fix is matching on strength plus subtracting one other judge. Ideas, from closest to what we do now to most different:

| # | Idea | What it is | Why it's better |
|---|---|---|---|
| A | **Panel of second judges** | Subtract the mean of K other-family judges, or only those matched to J in accuracy | Less noisy than one judge. May remove the over-correction on Chen's data, if that comes from one judge's quirks or from an accuracy mismatch (HSPP's floor). |
| B | **Predict the judge's verdict on non-self answers** | Fit J's verdicts from features (item, label, model strength, length, familiarity) on all non-self answers; self-preference = J's own verdicts minus the prediction | Matching is a special case of this. It handles several confounds at once. |
| C | **Fill in the diagonal of the judge × generator table** | Fit a low-rank model to the off-diagonal cells, which captures quality, shared taste, judge harshness and family. Self-preference = how far the diagonal cell sits from the fit. | It turns the null test into the validation: hold out an off-diagonal cell as a fake diagonal, and it should read 0. The IFEval rubric data already has the full 14 × 14 table, diagonal included, since the judges are also the generators. CPU only. |
| D | **Combine matching with prediction** | Matching (step 1) plus the prediction from B | Works if either part is right. |
| E | **Compare against each judge's null values** | Read J's own value against the spread of its values for other models at the same strength gap: a calibrated score with a stated false-alarm rate | Builds in the stable per-model preferences (PW-12) instead of ignoring them |

### Choosing among fixes with the null test

Treat the null test as the scoring rule: candidate fixes are compared on held-out models (no trend, about 0, detection kept). The fix is then selected by a stated criterion rather than argued for. That is a contribution in itself, beyond "matching + subtraction".

---

## Claude's picks (not agreed)

1. **Settle A vs B (§0).** The user's call.
2. **Null test:** the oracle-judge and permutation nulls (#2, #4), plus the equivalence margin (#8). All CPU, on existing data.
3. **Fix:** the table approach (C), with the panel (A) as a baseline to beat. It's CPU on IFEval's full judge × generator table, and it ties the fix to the null test.

## Related papers

See [`literature.md`](literature.md):
- Dark Current (2606.15610): null-input tests of judges; relevant to §1.
- A Shared Taste for Model-Written Text (2610.00369): taste shared across judges vs an own-model premium, in a generator × selector table; relevant to §2C.
- Who Judges Matters (2609.17857): family-conditioned preference; relevant to §2A and §2C.
