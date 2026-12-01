"""Where generated results live (git-ignored; copy between clusters with rsync).

results/analysis/  outputs of analysis/*.py (python -m analysis.<name>)
results/sim/   outputs of the simulator sweeps (python -m archive.sim.<name>)
"""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results", "analysis")
SIM_RESULTS = os.path.join(ROOT, "results", "sim")
for _d in (RESULTS, SIM_RESULTS):
    os.makedirs(_d, exist_ok=True)
