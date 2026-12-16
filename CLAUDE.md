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
| `measures/` | the measures (pairwise: equal_opportunity, hspp, roytburg; rubric: `measures/rubric.py`; `yang.py` kept but out of the audit) |
| `analysis/` | measures on real data: `python -m analysis.<name>` → `results/analysis/` |
| `infer/` | vLLM + Aleph inference; run orders in `infer/README.md` |
| `scripts/`, `logs/<run>/` | submit scripts; per-run scripts and pre-stated rules (job output in `logs/` is git-ignored) |
| `paths.py` | `RESULTS`, `SIM_RESULTS`, `ROOT` |
| `docs/` | `paper.md` (living paper draft), `experiments.md` (logbook of every experiment), `literature.md` (related papers), `fixes_explained.md` (the fixes in plain language, and where C comes from), `field_lessons.md` (lessons for the field, Discussion draft); `python -m docs.build` fills their tables from `results/` and writes HTML to `data/pages/` |
| `archive/` | simulator (`synth/`, `sim/`), withdrawn analyses, old plans and the intro outline (now `docs/paper.md` §1); see `archive/README.md` |
| git-ignored | `results/`, `data/`, `infer/data/` (datasets, answers, verdicts), all `*.csv`/`*.jsonl`. Copy between clusters with rsync |

## Clusters
`infer/clusters/<name>.sh` per cluster (picked by `$CC_CLUSTER`), `infer/clusters/local.sh` gitignored
overrides (account). `source infer/env.sh` before anything. Details: `infer/README.md` → Clusters.
- **Vulcan**: 4× L40S 48 GB; Aleph lives here; labelling and analysis run here.
- **Narval**: 4× A100 40 GB; no internet on compute nodes; 70B/72B models don't fit (stay on Vulcan).
- Don't run the same job on both clusters (two output files to merge). Sync outputs back to Vulcan.

## Findings so far (details: `docs/paper.md`; status page, data/pages/status_page.html)
- Null test (judge wrote none of the outputs, true value 0): every pairwise and rubric measure trends with
  target strength (stronger target reads higher in 71–85% of same-problem comparisons), Roytburg's included.
- Yang et al. (pairwise and our rubric counterparts) dropped from the audit 15 Dec: our version matched on the
  binary label, not their quality scores (E23). Measure set: 3 pairwise, 6 rubric.
- Pairwise vs rubric on the same judges, models and prompts (N1, IFEval): both fail the same way (71–76%), both
  steps fix both (47–54%), detection kept; the pairwise second-judge over-correction is specific to Chen's data.
- Removing the trend isn't enough (a constant has no trend). Fixes are scored by telling a judge with added
  self-preference from one without (AUC, E20/E22). C (fill in the judge × model table) is best everywhere; same
  quality + second judge is close to C only on Chen's data.
- Fixes are not new (Roytburg App. I; Play Favorites); the contribution is the known-zero test of every measure.

## Status (update when it changes) — 2026-12-15
| Item | State | Next |
|---|---|---|
| E14, E15, E17–E22 (E20: planted vs unplanted AUC, C best; E21: spread to similar models cuts every measure alike; E22: AUC from 0.02 to 1) | done 7–11 Dec | — |
| E8 (Chen full set), E9 (pairwise IFEval), E12 (band search, 0.04), E13 (N1) | done | — |
| Docs: `docs/paper.md`, `docs/experiments.md`, `docs/build.py` | paper rewritten around E14–E22 on 14 Dec (C as the fix, E22 curve generated as table `curve`) | user to read; literature check done 14 Dec (C claimed as a new measure, not a new estimator) |
| Status page (was the Findings Audit dashboard; source `data/pages/status_page.html`, old one in `audit_v65_backup.html`) | shrunk to status 14 Dec (the user) | update when the status changes |
| Cross-judge comparison (three-way "A more / B more / can't tell"; close-call reading; same-push CPU test) | on hold 15 Dec (the user); E25 done (rankings under three scales) | don't start unless asked; plan in the 15 Dec side-discussion summary |
| N2 (edit answers), N4 (smallest catchable self-preference), over-correction diagnosis | declined by the user, 7 Dec | don't propose again unless asked |
