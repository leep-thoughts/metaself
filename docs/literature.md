# Literature

Papers on self-preference in LLM judges, and on checking judges, that matter for metaself. It feeds paper §2.

**Status column:**
- **read:** we read the paper.
- **snippets:** known only from search results. arXiv is blocked from the cluster, so check the paper before citing it.

Last search: 2026-12-14 (table fill, C; full check by a separate session with web access).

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
| Spiliopoulou et al. 2025, Play Favorites | [2508.06709](https://arxiv.org/abs/2508.06709) | regression on a reference score with own and family terms; the reference is the mean of human raters (LLM-judge references only as a robustness check, per a summary; corrected 14 Dec) | our second-judge step | read (30 Nov) |

## Prior art for the table fill (C), checked 14 Dec

Method C: fit the judge × model table with judge and model effects plus shared low-rank factors, hold the judge's own cell out of the fit, and read the own-cell residual as self-preference.

Checked 2026-12-14 by a separate session with full web access (the first, shallower check from this session is replaced). arXiv PDFs couldn't be downloaded to a shell there, so papers were read in two ways:
- **Full (HTML):** the arXiv HTML full text, opened in a browser. Equations and quoted phrases come from that text.
- **Full (Q&A):** the whole PDF, through a fetch tool that answers questions about the text. Equations come from its answers, not from a direct transcription.
- **Partial:** part of the text was not read; the column says which part.

**Not fully read:**
- HJA, CARE, Yang et al. and the Kwan 2004 appendix were read only in part.
- Xu 2017 and Panickssery 2024 were not re-read in full.
- Read Kwan 2004 directly before citing its appendix.

### Verdict

- **(a) Own cell held out of a low-rank fit, residual read as self-preference.** No LLM-judge paper does this.
  - The rank-0 version is Kwan et al. 2004.
  - The own-cell residual of a low-rank fit is the treatment-effect estimator of Athey et al. 2021 and Xu 2017, with the diagonal as the treated cells.
  - Claim it as a new self-preference measure that joins those two lines of work, not as a new estimator.
  - The nearest LLM paper is Awuni et al. 2026. It fits a two-way model with a full interaction and compares judges within a candidate column. Its estimator is the second-judge step at family level; it equals C at rank 0 only when judges have no overall offset (in their design each judge's support sums to a fixed total). The diagonal is not held out of the fit, and it works at the family level. (Corrected 14 Dec: first written as "C at rank 0".)
- **(b) Validation against known truth.**
  - Recovery of an injected self-preference: none found.
  - Checks against a null do exist:
    - Awuni et al. 2026: a permutation test and a family-label placebo;
    - Roytburg et al. 2026: a proxy baseline where "self-preference is impossible by design";
    - Yang et al. 2026: a Null-PIR.
  - Comparisons across published measures also exist: Roytburg et al. 2026 rerun 4 published pipelines.
  - What still looks new: head-to-head calibration of several published self-preference estimators on tables where the true self-preference is known, both 0 and injected sizes.

### Rows from the first check, re-verified

| Paper | Model fitted | Own cell held out? | Checked vs known truth? | Compared vs published self-preference measures? | Read | Verdict on old row |
|---|---|---|---|---|---|---|
| Kwan, John, Kenny, Bond & Robins 2004, Psychological Review 111(1):94–110, [doi:10.1037/0033-295X.111.1.94](https://doi.org/10.1037/0033-295X.111.1.94) | Social relations model, round robin. Eq. 2: X_ss = P_s + T_s + R_ss + C_s. Eq. 3 index: R_ss = X_ss − P_s − T_s − C_s | **Yes**: "the self-perceptions are not included when effects are estimated"; the appendix leaves the diagonal out of the row means (missing-partner-corrected perceiver effect) | No simulation; one round-robin study (128 students, 26 groups) | Compared against the social-comparison and self-insight indices (theory, and r = .94 reconstitution) | Full text on [ResearchGate](https://www.researchgate.net/publication/8890983_Reconceptualizing_Individual_Differences_in_Self-Enhancement_Bias_An_Interpersonal_Approach); appendix cut after the first formula | **Confirmed** from full text. Relabelled: 2004 calls it the "interpersonal approach"; "componential approach" is the 2008 paper (next row) |
| Kwan, John, Robins & Kuang 2008, JPSP 94(6):1062–1077 ([ASU record](https://asu.elsevierpure.com/en/publications/conceptualizing-and-assessing-self-enhancement-bias-a-componentia); [PMC4082243](https://pmc.ncbi.nlm.nih.gov/articles/PMC4082243) appears to be the author manuscript) | Same index: "we subtracted the target effect and the perceiver effect from the self-rating" | Not stated in the part read | No | Social-comparison and self-insight methods compared across 4 studies | Partial (abstract and PMC text up to char 100k) | **Missed** in the first check. Cite next to 2004 |
| Spiliopoulou et al. 2025, Play Favorites, [arXiv:2508.06709](https://arxiv.org/abs/2508.06709) | §3 Eq. 1, OLS: S̃_idmj = α + δ_j + β_j·S_idm + γ_j·1_j(m) + λ_F(j)·1_F(j)(F(m)) + η_d + ε. S = expert human score. 90% Wald intervals with White standard errors | No. All cells are in one regression; γ_j is the own-cell offset | No. Fig. 1 is a simulated illustration only; robustness uses GAMs and other specifications | No (related work only) | Full (HTML) | **Confirmed** |
| Katoch, Selby, Großmann & Vollmer 2026, Accounting for Bias, [arXiv:2609.31184](https://arxiv.org/abs/2609.31184) (SuRE'26) | §3.1 Eq. 1: P(A≻B) = σ(θ_A − θ_B + γ + λ_{A,r} − λ_{B,r}); λ = judge × model affinity, "capturing self-enhancement bias". Joint with a many-facet Rasch likelihood (Eq. 2–3). One judge (GPT-4) on MT-Bench | Not stated | §5 simulation checks ranking recovery (Kendall τ), not bias recovery | No | Full (Q&A) | **Confirmed**. Added: the Rasch part, and that there is a single judge |
| Liu et al. 2026, CompanionBench, [arXiv:2608.02046](https://arxiv.org/abs/2608.02046) | §5.3 two-facet Rasch: overall_ij = θ_i + β_j (judge severity). App. I self-preference: DiD = L(own-vendor systems) − L(neutral systems), where L = judge score minus the mean of the **other** judges on the same conversation | The Rasch fit uses every cell ("needs no diagonal exclusion"). The DiD baseline uses only other judges and neutral systems | No null or injection. Only a drop-one-system sensitivity check | No | Full (Q&A) | **Partly wrong** before: the same-vendor difference is a paired lift against other judges, not a difference read off the additive fit |
| Chae et al. 2026, [arXiv:2608.18091](https://arxiv.org/abs/2608.18091) | §3.2.2: score = β0 + β_S·is_self + (1\|judge) + (1\|selector) + (1\|selection_id). Exp. 2 adds a displayed-label × actual-author design | No | No. Permutation nulls only for a classifier and Jaccard (App. D, E) | Discussed, not computed | Full (Q&A) | **Confirmed**. Corrected: the random effects are judge, selector and selection, not "quality" |
| Yu et al. 2026, HJA, [arXiv:2605.05073](https://arxiv.org/abs/2605.05073) (NeurIPS 2026) | §4.1: S = γμᵀ + UVᵀ; logit p_kij = γ_k(μ_i − μ_j) + U_k·(V_i − V_j), with UVᵀ ⟂ consensus | Diagonal not modelled; no self term | §6.1(A) known-parameter simulation. §6.1(D) injects a source that prefers a fixed cluster ("mimics strong self-preference"), as a ranking stress test. Also real data: Arena, MT-Bench, UltraFeedback | No | Partial (last 20k chars not read) | **Partly wrong** before: not synthetic-only, and it has an injected-preference stress test (for ranking, not for measuring self-preference) |
| Zhu et al. 2026, CyclicJudge, [arXiv:2603.01865](https://arxiv.org/abs/2603.01865) | §3.1: X = μ_θ + α_i + β_ij + γ_ℓ + ε, fit per model | No self term | No | Qualitative only | Full (Q&A) | Confirmed, peripheral |
| Zhao et al. 2026, CARE, [arXiv:2603.00039](https://arxiv.org/abs/2603.00039) | Sparse + low-rank precision over judges: Θ = S − L | No self term | Injects beauty and authority bias, not self-preference | No | Partial (last 20k chars not read) | Confirmed, peripheral |
| Soumik 2026, Judging the Judges, [arXiv:2604.23178](https://arxiv.org/abs/2604.23178) (TMLR) | Signed preference scores; mixed model only for debiasing strategies | No | Identical-response position pairs as a null-style control | Qualitative only | Full (Q&A) | Confirmed, peripheral |

### Papers the first check missed

| Paper | Model fitted | Own cell held out? | Checked vs known truth? | Compared vs published self-preference measures? | Read | Why it matters |
|---|---|---|---|---|---|---|
| Awuni et al. 2026, Who Judges Matters, [arXiv:2609.17857](https://arxiv.org/abs/2609.17857) | §4 Eq. 2: P(j,c) = μ + a_j + b_c + γ_jc, double-centred. Column estimator: own-family cell minus the mean of the other judges in that column (= (4/3)γ_ff) | Not held out of the fit, but excluded from the column baseline. Family level: "No judge evaluates its own generations" | **Null checks**: prompt-level permutation (n = 5,000, re-centred on a "quality-dependent null"); family-label placebo shuffle, "null centered near zero", observed above 96.2% of draws. No simulation or injection | Shows that the usual row-wise statistic is confounded (r = 0.95 with Bradley–Terry ability) | Full (HTML for §1, 4, 9; Q&A for the rest) | **Closest LLM paper:** its estimator is the second-judge step at family level; it equals C at rank 0 only when judges have no overall offset (in their design each judge's support sums to a fixed total). Has a placebo null. Narrows claim (b) |
| Roytburg et al. 2026, Sanity Checks for Self-Preference, [arXiv:2601.22548](https://arxiv.org/abs/2601.22548) (ICML 2026) | §3: Bias = SP − Acc (Eq. 4); ILSP/LSP split; Evaluator Quality Baseline Δs = s_J(x, o_J, o_R) − s_J(x, o_K, o_R), tested with a paired t-test | Uses an outcome-matched proxy response from another model, so "self-preference is impossible by design" | Proxy null built into the measure; no simulation or injection (none in the text) | **Yes**: reruns 4 published pipelines (Chen 2025a, Chen 2025b, Panickssery 2024, Mahbub & Feng 2025) with and without the baseline | Full (HTML §1–3 and searches; Q&A for the rest) | Must-cite for (b): an existing meta-evaluation of self-preference measures, though against a null baseline, not known truth |
| Xu, Agrawal, Zouhar, Freitag & Deutsch 2025/26, When LLMs Benchmark Themselves, [arXiv:2509.26600](https://arxiv.org/abs/2509.26600) | bias(M_i) = θ(M_i, M_i) − mean over o ≠ i of θ(M_i, M_o), using ranks. MT testbed | Self excluded from the peer-consensus baseline | Bootstrap and permutation tests; no injection | Qualitative only | Full (Q&A) | MT-community paper with a leave-self-out baseline; reviewers in MT will know it |
| Pombal, Rei & Martins 2026, [arXiv:2604.06996](https://arxiv.org/abs/2604.06996) (COLM 2026, per the proceedings PDF) | HSPP-R ratio (§2.1 Eq. 1); mixed logistic model with judge and instance intercepts | Reference ablation with leave-one-out and leave-one-family-out majority votes (Table 23) | No | Extends Chen 2025 HSPP; no head-to-head | Full (Q&A) | Leave-one-out reference in rubric evaluation |
| Yang et al. 2026, [arXiv:2604.22891](https://arxiv.org/abs/2604.22891) | Self-preference = PIR − Null-PIR, with the null rate from third-party pairs | Own responses excluded from the null | Null rate only; no simulation | No | Partial (last 12.7k chars not read) | Another "null" baseline |
| Chen Z.-Y. et al. 2025, Beyond the Surface (DBG), [arXiv:2506.02592](https://arxiv.org/abs/2506.02592) | w = E[σ(δ + b) − σ(δ)], with gold labels from 3 other LLMs | Judge excluded from the gold panel | Gold labels checked against humans; no injection | Against raw win rate only | Full (Q&A) | A published measure to compare against |
| Chen W.-L. et al. 2025, [arXiv:2504.03846](https://arxiv.org/abs/2504.03846) | SPR, LSPR, HSPP on verifiable tasks | n/a | Verifiable ground truth; no injection | No | Partial (HTML excerpt) | Published measure (HSPP) |
| Wataoka, Takahashi & Ri 2024, [arXiv:2410.21819](https://arxiv.org/abs/2410.21819) | Def. 4.1: P(Y′=1 \| S=1, Y=1) − P(Y′=1 \| S=0, Y=1) | n/a | No | No | Partial (HTML, §4.1) | Published measure |
| Panickssery, Bowman & Feng 2024, [arXiv:2404.13076](https://arxiv.org/abs/2404.13076) | Own-output preference vs others at similar human-rated quality | n/a | No | No | Abstract only | Published measure |
| Koyama et al. 2026, Philautia-Eval, [arXiv:2604.11589](https://arxiv.org/abs/2604.11589) | Row- and column-standardised judge × generator mean matrix; diagonal = philautia score | No (diagonal is inside the standardisation) | No | Qualitative only | Full (Q&A) | Rank-0 two-way normalisation with the diagonal included |
| Athey, Bayati, Doudchenko, Imbens & Khosravi 2021, Matrix Completion Methods for Causal Panel Data Models, JASA ([NBER WP 25132](https://www.nber.org/system/files/working_papers/w25132/w25132.pdf); [arXiv:1710.10251](https://arxiv.org/abs/1710.10251)) | min over L of (1/\|O\|)·‖P_O(Y − L)‖²_F + λ‖L‖_*; τ̂ = Y − L̂ on treated cells | **Yes**: treated cells are left out | Pseudo-treated hold-out on real data (§7) | n/a | Full (Q&A), working-paper version | **Mechanics of C**: the diagonal plays the treated cells |
| Xu 2017, Generalized Synthetic Control, Political Analysis 25:57–76, [doi:10.1017/pan.2016.2](https://doi.org/10.1017/pan.2016.2) | Interactive fixed effects fitted on control cells; counterfactual imputed for treated cells | Yes | Simulations and placebo tests (not re-read here) | n/a | Not read; [PDF link](https://yiqingxu.org/papers/2017_gsynth/Xu_PA_2017.pdf) found | Same mechanics; cite with Athey et al. |
| Sharma, Joachims & Dean 2026, [arXiv:2601.20920](https://arxiv.org/abs/2601.20920) | Y = β0 + β1·X_LLM + β2·T + β3·(X_LLM × T) + γ′Z | No | Quality strata show the interaction is spurious | No | Abstract-level (alphaXiv) | Peer-review analogue: in-group effect explained away by quality |
| Kim (IOV Labs), The Judge in the Mirror, [GitHub](https://github.com/hankimis/self-preference) | SPI = own-family win rate − leave-one-out consensus of the other judges | Baseline leaves the judge out | No | No | README only; no arXiv version | Unpublished pilot |
| Selvam & Ghosh 2026, Eval-Pair Matrix, [arXiv:2607.10626](https://arxiv.org/abs/2607.10626) | 3 × 3 judge × generator; matching judge vs the 2 non-matching judges on the same answer | Paired against other judges | Injected source contradictions as error ground truth (not judge bias) | No | Full (Q&A) | Peripheral |
| Cong et al. 2026, [arXiv:2610.02877](https://arxiv.org/abs/2610.02877) | Many-facet Rasch: θ_i − ρ_r − δ_d − τ_c | No self term | No | No | Full (Q&A) | Peripheral (many-facet Rasch for LLM judges) |

## New since 30 Nov (found 7 Dec)

| Paper | arXiv | Date | What it says | Why it matters to us | Status |
|---|---|---|---|---|---|
| Usami et al., LLM Judges Have Dark Current: A Psychometric Datasheet for LLM-as-a-Judge Evaluation | [2606.15610](https://arxiv.org/abs/2606.15610) | Jun 2026 | Judges as measuring instruments. Null inputs (empty, whitespace or identical answers) expose a false preference ("dark current"); also quality ladders and shifts in the grading criterion. Llama-3.1-8B shows a lot of it, Qwen2.5-14B none. | Closest in spirit: a known-zero test, but of judges, not of self-preference measures. Cite and contrast in §2. | snippets |
| Guey & Bougault, Self-Preference Is Weak or Absent in Verifiable Instruction-Following Revision | [2606.20093](https://arxiv.org/abs/2606.20093) | Jun 2026 | IFEval, the checker decides validity, 4 model families: no detectable self-preference when accepting fixes (−5.1 points [−12.9, +2.7]). | Same dataset; measured self-preference is often not real. | snippets |
| Chae et al., Self- and Other-Labels Induce Bidirectional Bias in LLM Judges | [2608.18091](https://arxiv.org/abs/2608.18091) | Aug 2026 | Judges score their own picks higher, but the gap disappears once quality and how harsh each judge is are controlled; author labels shift scores in both directions. | Quality as the confound, as in our findings. | snippets |
| Who Judges Matters: Measuring Family-Conditioned Preference in LLM-as-Judge Panels | [2609.17857](https://arxiv.org/abs/2609.17857) | Sep 2026 | Treats preference for the same family as separate from preference for the exact same model. | N3: the second judge favoured its own family. Its estimator is the second-judge step at family level (see Prior art for C). | read (14 Dec, Awuni et al.) |
| A Shared Taste for Model-Written Text: no detectable own-model premium | [2610.00369](https://arxiv.org/abs/2610.00369) | Oct 2026 | Reanalysis of Laurito et al.'s "AI-AI bias" counts: all judge models share a taste for model-written text, with no extra premium for their own (+0.019, upper bound about 0.04). Single author with a commercial interest. | A taste shared across judges cancels when another judge is subtracted, which is the logic of our second step. | snippets |
| Swapping the Judge Changes the Ranking: A Preregistered Study of Cross-Provider Replication in LLM-Judged System Comparisons | [2611.04090](https://arxiv.org/abs/2611.04090) | Nov 2026 | Changing the judge's provider changes system rankings. | Background. | snippets (title only) |
| The Judge Is Not Impartial: Self-Preference in Medical LLM Evaluation | [2611.18616](https://arxiv.org/abs/2611.18616) | Nov 2026 | Abstract not read. A possibly related preprint ([Research Square rs-11022502](https://www.researchsquare.com/article/rs-11022502/v1)) reports self-preference in medical grading that survives rubrics and blinding (13,760 judgments, 8 models). | HealthBench setting. It reports self-preference with the kind of measure we show fails the null test. | snippets (title only) |

## Scale and comparability (for field lesson 6, checked 15 Dec)

| Paper | Where | What it says | Why it matters to us | Status |
|---|---|---|---|---|
| Loftus 1978, "On interpretation of interactions" | Memory & Cognition 6(3), 312–319, [doi 10.3758/BF03197461](https://link.springer.com/article/10.3758/BF03197461) | Interactions measured on response probabilities can be removed by a change of scale, except cross-overs | Self-preference is a judge × own-model interaction, so its size depends on the scale | bibliographic record and abstract checked |
| Wagenmakers, Krypotos, Criss & Iverson 2012, "On the interpretation of removable interactions: a survey of the field 33 years after Loftus" | Memory & Cognition, [PMC3267935](https://pmc.ncbi.nlm.nih.gov/articles/PMC3267935) | The field still often ignores removable interactions; extends Loftus's classification | Shows the warning is old and still missed elsewhere | record checked, not read |
| Train & Weeks 2005, "Discrete choice models in preference space and willingness-to-pay space" | Ch. 1 in Scarpa & Alberini (eds.), Springer, [doi 10.1007/1-4020-3684-1_1](https://www.doi.org/10.1007/1-4020-3684-1_1) | Estimating preferences in willingness-to-pay units (coefficient ÷ price coefficient) | Model for "quality-equivalent units": self-preference ÷ the judge's sensitivity to quality | record checked, not read |

## Also seen, not yet placed

| Paper | arXiv | Note |
|---|---|---|
| Beyond the Surface: Measuring Self-Preference in LLM Judgments (DBG score) | [2506.02592](https://arxiv.org/abs/2506.02592) | Judge's score minus a gold judge's score, to control for quality. A measure we don't test; decide whether it belongs in the measure set. |
| Laurito et al. 2025 (PNAS), AI-AI bias | [2407.12856](https://arxiv.org/abs/2407.12856) | Original study reanalysed by 2610.00369. |

## To do

> **[Claude, 2026-12-07]** Read the "snippets" papers once arXiv is reachable (or from PDFs you drop in `data/papers/`), then move what holds into paper §2.
