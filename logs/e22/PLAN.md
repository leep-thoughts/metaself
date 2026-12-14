# E22 · E20 over the whole range of added self-preference (11 Dec)

Asked: "why only 5%? why not go all the way from null to full self preferring?"
- Sizes 0.02 to 1 (1 = the judge always favours the target), uniform form. Above 0.1 the response is measured at
  each size (`logs/e22/task.sh`: today's fix, B, C's table, three datasets; today's 0.2 runs reused from E15), so the
  estimate is exact; 0.02 and 0.05 use the response at 0.1, as E20.
- Readout `analysis/recovery_curve.py` → `results/analysis/recovery_curve.csv`, `logs/e22/readout.txt`.
