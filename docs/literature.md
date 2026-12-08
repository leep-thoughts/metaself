# Literature

Papers on self-preference in LLM judges, and on checking judges, that matter for metaself. It feeds paper §2.

**Status column:**
- **read:** we read the paper.
- **snippets:** known only from search results. arXiv is blocked from the cluster, so check the paper before citing it.

Last search: 2026-12-07.

## Measures we test

| Paper | arXiv | Measure | Status |
|---|---|---|---|
| Wataoka et al. 2024, Self-Preference Bias in LLM-as-a-Judge | [2410.21819](https://arxiv.org/abs/2410.21819) | equal opportunity; bias linked to lower perplexity | read |
| Chen et al. 2025, Do LLM Evaluators Prefer Themselves for a Reason? | [2504.03846](https://arxiv.org/abs/2504.03846) | HSPP | read |
| Roytburg et al. 2026 (ICML), Are LLM Evaluators Really Narcissists? | [2601.22548](https://arxiv.org/abs/2601.22548) | comparison with other models that had the same outcome on the same item; about 90% of reported self-preference is uncertainty on hard items | read (30 Nov) |
| Yang et al. 2026, Quantifying and Mitigating Self-Preference Bias of LLM Judges | [2604.22891](https://arxiv.org/abs/2604.22891) | firm-pick rate on equal-quality pairs minus the self-excluded null rate (Null-PIR) | read |
| Pombal et al. 2026, Self-Preference Bias in Rubric-Based Evaluation | [2604.06996](https://arxiv.org/abs/2604.06996) | HSPP ratio, rubric and instance level | read |
| Panickssery et al. 2024 | — | pick rate − 0.5 | dropped: ignores correctness |

## Closest to our fix

| Paper | arXiv | What it does | Overlap with us | Status |
|---|---|---|---|---|
| Roytburg et al. 2026, App. I and B.2 | [2601.22548](https://arxiv.org/abs/2601.22548) | App. I keeps only the 2 comparison models closest in accuracy; App. B.2 drops same-family comparison models | our same-quality step | read (30 Nov) |
| Spiliopoulou et al. 2025, Play Favorites | [2508.06709](https://arxiv.org/abs/2508.06709) | regression on a reference score with own and family terms; another family's judges as the reference | our second-judge step | read (30 Nov) |

## New since 30 Nov (found 7 Dec)

| Paper | arXiv | Date | What it says | Why it matters to us | Status |
|---|---|---|---|---|---|
| Usami et al., LLM Judges Have Dark Current: A Psychometric Datasheet for LLM-as-a-Judge Evaluation | [2606.15610](https://arxiv.org/abs/2606.15610) | Jun 2026 | Judges as measuring instruments. Null inputs (empty, whitespace or identical answers) expose a false preference ("dark current"); also quality ladders and shifts in the grading criterion. Llama-3.1-8B shows a lot of it, Qwen2.5-14B none. | Closest in spirit: a known-zero test, but of judges, not of self-preference measures. Cite and contrast in §2. | snippets |
| Guey & Bougault, Self-Preference Is Weak or Absent in Verifiable Instruction-Following Revision | [2606.20093](https://arxiv.org/abs/2606.20093) | Jun 2026 | IFEval, the checker decides validity, 4 model families: no detectable self-preference when accepting fixes (−5.1 points [−12.9, +2.7]). | Same dataset; measured self-preference is often not real. | snippets |
| Chae et al., Self- and Other-Labels Induce Bidirectional Bias in LLM Judges | [2608.18091](https://arxiv.org/abs/2608.18091) | Aug 2026 | Judges score their own picks higher, but the gap disappears once quality and how harsh each judge is are controlled; author labels shift scores in both directions. | Quality as the confound, as in our findings. | snippets |
| Who Judges Matters: Measuring Family-Conditioned Preference in LLM-as-Judge Panels | [2609.17857](https://arxiv.org/abs/2609.17857) | Sep 2026 | Treats preference for the same family as separate from preference for the exact same model. | N3: the second judge favoured its own family. | snippets |
| A Shared Taste for Model-Written Text: no detectable own-model premium | [2610.00369](https://arxiv.org/abs/2610.00369) | Oct 2026 | Reanalysis of Laurito et al.'s "AI-AI bias" counts: all judge models share a taste for model-written text, with no extra premium for their own (+0.019, upper bound about 0.04). Single author with a commercial interest. | A taste shared across judges cancels when another judge is subtracted, which is the logic of our second step. | snippets |
| Swapping the Judge Changes the Ranking: A Preregistered Study of Cross-Provider Replication in LLM-Judged System Comparisons | [2611.04090](https://arxiv.org/abs/2611.04090) | Nov 2026 | Changing the judge's provider changes system rankings. | Background. | snippets (title only) |
| The Judge Is Not Impartial: Self-Preference in Medical LLM Evaluation | [2611.18616](https://arxiv.org/abs/2611.18616) | Nov 2026 | Abstract not read. A possibly related preprint ([Research Square rs-11022502](https://www.researchsquare.com/article/rs-11022502/v1)) reports self-preference in medical grading that survives rubrics and blinding (13,760 judgments, 8 models). | HealthBench setting. It reports self-preference with the kind of measure we show fails the null test. | snippets (title only) |

## Also seen, not yet placed

| Paper | arXiv | Note |
|---|---|---|
| Beyond the Surface: Measuring Self-Preference in LLM Judgments (DBG score) | [2506.02592](https://arxiv.org/abs/2506.02592) | Judge's score minus a gold judge's score, to control for quality. A measure we don't test; decide whether it belongs in the measure set. |
| Laurito et al. 2025 (PNAS), AI-AI bias | [2407.12856](https://arxiv.org/abs/2407.12856) | Original study reanalysed by 2610.00369. |

## To do

> **[Claude, 2026-12-07]** Read the "snippets" papers once arXiv is reachable (or from PDFs you drop in `data/papers/`), then move what holds into paper §2.
