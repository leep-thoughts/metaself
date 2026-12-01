# Introduction outline

⟨…⟩ = number that changes when the full-set reruns finish (E8 on 1,878 problems, E9, N7/N8).

## ¶1 Why it matters
- LLM judges now score models in benchmarks, leaderboards, RL from AI feedback, and filtering of synthetic data.
- If a judge favours its own outputs, rankings and training signals are biased toward the judge's model family.
- Self-preference is widely reported, so measuring it correctly matters.

## ¶2 How it is measured today
- Pairwise measures:
  - Chen et al.'s HSPP;
  - equal opportunity (Wataoka et al.);
  - Roytburg et al.'s comparison with other models that got the same outcome;
  - Yang et al.'s equal-quality pairs minus the same rate for two other models.
- Rubric measures: Pombal et al.'s HSPP ratio (criterion level and answer level).
- Each one deals with "the judge's own answers may just be better" in its own way: correctness labels, matched comparison models, equal-quality pairs, or ratios.

## ¶3 The gap
- Measures are justified by argument, or checked only on average. Example: Roytburg et al. check their comparison models through a correlation of win rates (r = 0.85).
- No one has checked a measure in a setting where the true answer is known.
- Roytburg et al. showed earlier measures overstate self-preference. Their own baseline was never put to such a test.
- Their limitations section asks for control of model strength and for rubric settings. Both are what we test.

## ¶4 Our approach: a null test
- The judge wrote none of the answers. Another model's answers play the "own" role, so the true self-preference is 0.
- A good measure:
  1. reads about 0 in this test;
  2. does not move with the target's strength or the judge's accuracy;
  3. still moves when a known self-preference is added.
- Same-item design: judge, items and comparison answers stay fixed; only the target changes.
- Four questions: what can a measure detect, where does it fail, why, and how to fix it.
- Scale:
  - pairwise: 11 judges on MATH500, MMLU and MBPP+ (⟨1,878⟩ problems);
  - rubric: 14 judges on IFEval and HealthBench.

## ¶5 What we find
- Every published measure rises with the target's strength when the truth is 0. The stronger target reads higher in ⟨69–82%⟩ of same-problem comparisons (50% = no trend). This includes Roytburg et al.'s measure (⟨71%⟩): matching on right/wrong per problem is not enough.
- HSPP has a floor: about ⟨0.45⟩ with no self-preference at all, and it falls as the judge gets more accurate.
- Why: judges favour stronger models even among answers that fail the same criterion. About half of that comes from near misses (IFEval).
- Two steps remove the trend in both formats: ⟨49–53%⟩ rubric, ⟨46–49%⟩ pairwise. The null value is about 0 and detection is kept. The steps are:
  1. compare only with models of similar strength;
  2. subtract a second judge from another family, leaving that judge's family out of the comparison models.
- What remains: each judge's steady liking of particular models (stable across halves of the data, r 0.7–0.95). It sets a floor on what any measure can detect.

## ¶6 Contributions
1. A null-test protocol, with a same-item design, for checking any self-preference measure in pairwise and rubric formats.
2. An audit of ⟨7–9⟩ published measures: all fail the trend check, and HSPP also fails the existence check.
3. A diagnosis: judges favour stronger models beyond what the label explains.
4. A recommended practice. Its steps are not new (Roytburg et al.'s appendix I; Play Favorites' other-family reference). What is new is evidence that they pass the null test, and where each step alone fails.

## ¶7 Roadmap
- The sections in order.

## To settle before drafting
- **Over-correction:** whether the negative pairwise "both" slopes are over-correction (equal_opportunity −0.34). That decides how strong the fix claim in ¶5 can be.
- **Detection limit:** whether ¶6 needs a number for how small a self-preference can be caught (N4).
- **Pairwise vs rubric:** where E9's comparison of the two formats on the same judges and prompts fits (¶5, or a fifth contribution).
