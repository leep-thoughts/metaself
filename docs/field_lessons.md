# What the field should take from this

A draft list of the general lessons, for the paper's Discussion. Written 15 Dec, after the positioning decision: the paper stays an analysis of the current self-preference measures. Roytburg et al.'s lesson was "bias is self-preference beyond a baseline". These are the lessons of that kind that our evidence supports.

Plain definitions used below (update 15 Dec: E24 withdrawn; lesson 6 rewritten after the side discussions on magnitude):
- **Target**: the model whose answers are treated as the judge's own. In our null test it is a stand-in, another model's answers, so the true self-preference is 0.
- **Null test**: share of same-item comparisons where the stronger of two stand-ins reads higher (50% = no trend).
- **Planted test**: add a known self-preference to a judge's verdicts, then check how often the measure ranks that judge above one without (AUC; 0.5 = coin flip, 1 = always right).
- **C**: fill in the judge × model table (see `fixes_explained.md` §4).

| # | Lesson | Evidence | Confidence |
|---|---|---|---|
| 1 | A baseline has two sides | E8, E13, E19, E20, E22 | strong |
| 2 | Holding the label fixed isn't holding quality fixed | E11, E18, E23 | medium (association) |
| 3 | "The confound is gone" doesn't mean the measure works | E19, E20, E22 | strong (added self-preference is synthetic) |
| 4 | Self-preference is relative to the comparison set | E20, E21 | medium |
| 5 | Rubrics don't escape it | E13 | strong |
| 6 | Self-preference is a quantity researchers define (baseline, scale, item set), not one they discover; across judges only presence, direction and contained shifts are safe | E25, worked examples | strong (arithmetic); noise everywhere |
| 7 | Many published findings may need rechecking (a bound, not a claim) | E14 | medium |

Suggested use: 1–3 as the headline and Discussion; 4–6 plus the checklist as "what to report"; 7 as a caution.

---

## 1. A baseline has two sides

Self-preference is how much *this judge* favours *this model* beyond two things:
- **(a) the judge's habits:** what this judge gives every model (generous, strict, likes long answers);
- **(b) the model's appeal:** what every judge gives this model (its answers may simply be better).

Published measures, and the usual fixes, use only one side.

| Baseline used | Who does it | What it leaves in | What we see |
|---|---|---|---|
| Same judge, other models (side a) | Roytburg, HSPP-difference, Pombal's ratio | the target's answers may be better | stronger stand-in reads higher in 71–85% of comparisons |
| Other judges, same answers (side b) | second judge, Play Favorites, Awuni et al. | this judge's own habits; assumes all judges react alike to quality | over-corrects on Chen (roytburg 39%); weak in the planted test |
| Both sides | C | — | best or tied at every size on every dataset |

**Worked example** (from `fixes_explained.md` §4): a judge prefers the target in 0.20 of cases.
- Against other models only, it reads about 0.15: mostly the target being good.
- Against a second judge only, 0.06.
- Using both sides (C), 0.044.

**Not new outside our field.** Psychology hit the same problem with self-enhancement: is someone who rates themselves highly biased, or just good? Kwan et al. (2004) showed that each one-sided index mixes in the side it ignores, and used both. Our point is that the LLM-judge field repeated the one-sided choice, and we can now show what it costs.

## 2. Holding the label fixed isn't holding quality fixed

Every measure decides what preference is "deserved" with a correctness label: compare only wrong answers, or only equally correct pairs, or only failed criteria. But within a label, stronger models' answers are still better:
- their wrong answers miss by less;
- their right answers are more polished.

Judges respond to those differences, and the measures report them as self-preference.

Evidence:
- **Near misses:** within one model, a failed criterion is judged "met" more often the smaller the miss. Miss size goes with about half the trend, with wide uncertainty. This is an association, not a proven cause (E11).
- **Between two right answers** the stronger model still wins (73% on Chen, E23).
- **Simulation:** a judge that follows the label plus a lean toward better answers reproduces the real pattern (E18).

Finer quality scores don't simply rescue it:
- the reference judges we have agree only weakly (r = 0.36–0.45);
- their scores barely separate right from wrong answers (9.04 vs 8.77 of 10).

So "equal quality" depends on who scores the quality. A measure should say what it holds fixed, and how fine that is.

## 3. "The confound is gone" doesn't mean the measure works

The field checks measures in two ways:
- on average (Roytburg et al.: their comparison models track the target's win rate, r = 0.85);
- by showing a confound disappears.

A measure that always outputs 0 passes both. What matters is whether the measure still finds a self-preference that is really there.

The test: add a known self-preference to one judge, and see whether the measure reads that judge higher than one without, at realistic sizes (2–30%).

| At 10% added | As published | The prior-work fix (same quality + second judge) | C |
|---|---|---|---|
| AUC, range over datasets | 0.65–0.68 | 0.71–0.95 | 0.79–0.94 |

- Published measures get it right about two times in three.
- On IFEval rubric, the prior-work fix removes the trend but improves this only a little (0.71 vs 0.67 at 10%; C 0.79).

**Caveat:** the added self-preference is synthetic. But a known amount can only be added by hand; real data has no known true value.

## 4. Self-preference is relative to the comparison set, so say what it is

- **Spread to similar models:** if a judge also favours models that write like it, any baseline that includes them absorbs part of the self-preference. On IFEval, measures kept only 23–65% of it, depending on how far it spreads (E21).
- **Liking particular models:** judges like or dislike particular models for reasons unrelated to self. A small self-preference looks like liking one more model. After any fix, a 5% self-preference is only 0.3–1.0 of that spread (E20).

So self, family and style preference are different quantities. A report should name the comparison set: which models, which families, how similar to the judge.

## 5. Rubrics don't escape it

Pairwise and rubric measures fail the null test the same way (71–76% on IFEval) and are fixed alike (E13). Switching format doesn't remove the need for a two-sided baseline.

## 6. Self-preference is a quantity researchers define, not one they discover

Papers report self-preference as a trait of the judge ("GPT-4 is self-biased by 0.08"). But every number is a contrast that we choose:
- **a baseline:** what the judge would give without self-preference (other models? other judges? both?);
- **a scale:** probability points, share of the room left, or log-odds;
- **an item set:** all items, failed criteria, close calls.

Change any of the three and the number changes. This extends Roytburg et al.'s point ("bias is self-preference beyond a baseline"): the scale and the item set are part of the definition too.

**Even a perfect measure doesn't escape this.** Take a measure with no confound at all: 0 exactly when there's no self-preference, and higher whenever there's more. It fixes the zero and the order within one judge, but no unit shared across judges, because each judge starts from a different baseline:

| Same push for every judge | Baseline 0.50 | 0.90 | 0.99 |
|---|---|---|---|
| +0.5 in log-odds → change in rate | +0.12 | +0.04 | +0.004 |
| 20% of the room left → change in rate | +0.10 | +0.02 | +0.002 |

On the probability scale, the judge at 0.50 reads 30 times higher than the one at 0.99 for the same push in log-odds.

**Two judges, three scales:**

| Judge | Baseline → actual | Probability | Share of room | Log-odds |
|---|---|---|---|---|
| A | 0.50 → 0.60 | **+0.10** | 0.20 | 0.41 |
| B | 0.90 → 0.95 | +0.05 | **0.50** | **0.75** |

Same verdicts; the order of A and B flips with the scale. Published measures are differences of rates, so they quietly use the probability scale.

Self-preference is an interaction (this judge × its own model), and psychology has long known that the size of an interaction on response probabilities depends on the scale. Only a cross-over survives every scale (Loftus 1978; Wagenmakers et al. 2012).

**On real data (E25,** published-style setups, three scales**):**

| Data | Judge pairs in the same order on all 3 scales | Order holds on every scale | Clearly apart even on one scale |
|---|---|---|---|
| Chen / IFEval pairwise | 99% | 71% | 56–63% |
| IFEval rubric | 82% | 46% | 62% |
| HealthBench rubric | 92% | 54% | 33% |

- Scale choice matters where judges' baselines differ a lot (IFEval rubric, one judge at 0.99). Pairwise judges' baselines are closer, so the three common scales agree.
- The bigger problem for league tables is noise: often half the pairs of judges can't be told apart at all.

**What is safe to say** (free of the baseline, scale and item-set choices):
- **Presence and direction:** some self-preference, none, or the reverse. This is what the null test checks.
- **Order, when one shift contains the other:** A 0.40 → 0.70 contains B 0.50 → 0.60, so A has more on every scale. A 0.50 → 0.60 vs B 0.90 → 0.95: can't tell.
- **Effect on one benchmark:** "self-preference moved J's verdicts by 8 points here" is fair as a statement about this benchmark's results, not about the judge.

**Ways to make magnitudes comparable** (each is a stated choice, not a recovery of a "true" value):
1. **Read every judge at the same baseline,** e.g. close calls near 50/50. For small effects the scales then differ only by a constant factor, so rankings and even ratios agree. Cost: the claim covers close calls only. Yang et al.'s equal-quality pairs aim at this, from external quality scores (but see lesson 2 on how good those are).
2. **Quality-equivalent units:** self-preference ÷ the judge's sensitivity to quality ("J treats its own answer as if it were X quality points better"). This removes differences in how decisive judges are. It is the willingness-to-pay idea from discrete-choice economics (Train & Weeks 2005).
3. **Let item-level data choose the scale.** Within one judge, items have different baselines, and the scales predict different patterns. Example with a push of +0.10 at a 0.50 baseline:

   | Scale | Pushes predicted at baselines 0.10 / 0.50 / 0.90 |
   |---|---|
   | Probability | +0.10 / +0.10 / +0.10 |
   | Share of room | +0.18 / +0.10 / +0.02 |
   | Log-odds | +0.04 / +0.10 / +0.03 |

   All three agree on close calls; only the extremes tell them apart. The result describes the judge's behaviour on its own answers (which may still include leftovers such as the strength gap), not a "true" self-preference.

This is why the withdrawn E24 failed: "20% added" (a share of the room) is a different absolute change for each judge, so there was nothing common to compare against. The planted test is still valid for presence; for magnitude it is circular, because the planted size itself needs a scale.

## 7. A caution about published numbers

For most pairwise judges, the published number is about what the strength gap alone would give. A minority show more (E14). This is a bound, not a verdict on any paper: many published self-preference findings may need rechecking with a two-sided baseline.

---

## Checklist for anyone measuring self-preference

1. **Two-sided baseline:** account for both the judge's habits and the model's appeal (C, or same quality + second judge if the table is too small).
2. **Say what quality is held fixed,** and how finely. A correctness label alone leaves quality differences in.
3. **Run two checks:** a null test (judge wrote none of the answers; should read 0 with no trend) and a planted test (known added self-preference; should be found).
4. **Name the comparison set:** which models and families the baseline uses.
5. **State the contrast** (baseline, scale, item set) and each judge's base rate. Rank judges only when the order holds on every scale (opposite directions, or one shift contains the other); otherwise say "can't tell".

## Open points for the user

- Which lessons lead the paper (suggested: 1–3).
- Whether lesson 2 is strong enough to headline, given it rests on an association (E11) and a simulation (E18).
- Whether to name lesson 1 after the psychology precedent (Kwan et al.) or keep it plain.
