# metaself: context for Claude Code

Research project: meta-evaluating self-preference-bias (SPB) measures for LLM judges with a null test:
the judge wrote none of the outputs, so the true value is 0. Four questions: does each published measure
detect self-preference, where does it fail, why, and how to fix it. Data: Chen et al., Roytburg et al.,
Yang et al., Pombal et al. (IFEval, HealthBench), plus our own judgments (infer/).

## How the user wants to work
- Replies short; tables and lists over prose; no long paragraphs.
- **GPU jobs: write the submit script, the user submits.** CPU-only jobs (Aleph calls, downloads) I may submit.
- **Free models only**: Aleph (Vulcan's in-house gateway) or self-hosted open weights via vLLM. No paid APIs.
  Aleph key: `~/.aleph_tyk.env`, never print or commit it.
- "Follow previous works": match the original papers' settings (e.g. Pombal: model defaults, only max tokens set).
- Report any new dependency (module or Python package).
- Commit only when asked. Don't overwrite published artifacts without consent.
- Artifact page sources go in `data/pages/` (git-ignored), not the scratchpad.

## Layout
| Path | What |
|---|---|
| `measures/` | the measures (pairwise: equal_opportunity, hspp, roytburg, yang; rubric: `measures/rubric.py`) |
| `analysis/` | measures on real data: `python -m analysis.<name>` → `results/analysis/` |
| `infer/` | vLLM + Aleph inference; run orders in `infer/README.md` |
| `scripts/`, `logs/<run>/` | submit scripts; per-run scripts and pre-stated rules (job output in `logs/` is git-ignored) |
| `paths.py` | `RESULTS`, `SIM_RESULTS`, `ROOT` |
| `docs/` | `paper.md` (living paper draft), `experiments.md` (logbook of every experiment); `python -m docs.build` fills their tables from `results/` and writes HTML to `data/pages/`; `intro_outline.md` |
| `archive/` | simulator (`synth/`, `sim/`), withdrawn analyses, old plans; see `archive/README.md` |
| git-ignored | `results/`, `data/`, `infer/data/` (datasets, answers, verdicts), all `*.csv`/`*.jsonl`. Copy between clusters with rsync |

## Clusters
`infer/clusters/<name>.sh` per cluster (picked by `$CC_CLUSTER`), `infer/clusters/local.sh` gitignored
overrides (account). `source infer/env.sh` before anything. Details: `infer/README.md` → Clusters.
- **Vulcan**: 4× L40S 48 GB; Aleph lives here; labelling and analysis run here.
- **Narval**: 4× A100 40 GB; no internet on compute nodes; 70B/72B models don't fit (stay on Vulcan).
- Don't run the same job on both clusters (two output files to merge). Sync outputs back to Vulcan.

## Findings so far (details: Findings Audit dashboard, data/pages/audit.html)
- Null test (judge wrote none of the outputs, true value 0): every pairwise and rubric measure trends with
  target strength (stronger target reads higher in 70–85% of same-problem comparisons), Roytburg's included.
- Fixes: same-quality comparison models (DELTA 0.04) and subtracting an other-family second judge.
  Rubric: both steps ≈ 50% at any delta. Pairwise: same quality alone ≈ 50% (not Yang); adding the second
  judge over-corrects as delta grows. Detection of a known self-preference is kept.
- Fixes are not new (Roytburg App. I; Play Favorites); the contribution is the known-zero test of every measure.

## Status (update when it changes) — 2026-12-02
| Experiment | State | Next |
|---|---|---|
| E8 pairwise same-problem, full set (`SAMEPAIR_TAG=samepair3`) | done | — |
| Delta search (`logs/delta_sweep*/`) | done, pairwise + rubric | decide pairwise recommendation |
| E9 pairwise IFEval with rubric judges (`infer/ifeval_pairwise.py`) | all 14 judges done, 97.8–100% readable (aya: normal run) | N1 analysis |
| Dashboard / intro outline numbers | stale vs full-set + delta results | update when the user OKs |
| Not started | N2 (edit answers), N4 (smallest catchable self-preference) | |
