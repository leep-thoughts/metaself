# archive

Kept for the record; nothing current depends on it. Run anything here as `python -m archive.<dir>.<name>` from the repo root.

| Dir | What |
|---|---|
| `synth/` | the simulator: true quality (`oracle.py`), judge votes (`judge.py`), difficulty, rubric, continuous-score and pair-mixture models |
| `sim/` | simulator sweeps and demos → `results/sim/` |
| `measures/` | `win_rate_gap.py`, an idealized measure that needs the judge's true accuracy (simulator only) |
| `infer/` | β calibration data (`beta_data.py`) and its GPU submit script; analysed by `analysis/beta_fit.py` |
| `analysis/` | withdrawn or superseded real-data analyses (see the dashboard's "What not to do") |
| `docs/` | old plans: PLAN.md (simulator-era), PROJECT_STATE.md, CONFOUND_*.md |
