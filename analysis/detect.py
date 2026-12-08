"""E15: forms of added self-preference for the detection check (docs/experiments.md, logs/e15/PLAN.md).

The judge's probability for the target (pairwise: P(target picked) per game; rubric: P("met") per unit) is
pushed up on the target's units only. Forms:
    uniform       p + size (1 - p) on every unit                    (the original check)
    close         the same, only where the judge was undecided: |vote - 0.5| < 0.2
    wrong         the same, only where the target is wrong (pairwise) / fails the criterion (rubric)
    concentrated  p + min(4 size, 1) (1 - p) on a random 25% of units (seed 0), same mean push
    logodds       logit p + delta, delta chosen so the mean push equals the uniform one at this size
Env: DETECT_FORM (default uniform), DETECT_SIZE (default 0.1). The defaults reproduce earlier outputs.
"""
import os

import numpy as np

FORM = os.environ.get("DETECT_FORM", "uniform")
SIZE = float(os.environ.get("DETECT_SIZE", 0.1))
FORMS = ("uniform", "close", "wrong", "concentrated", "logodds")
CLOSE = 0.2
SHARE = 0.25
if FORM not in FORMS:
    raise SystemExit(f"DETECT_FORM must be one of {FORMS}")


def suffix():
    """Output-name suffix; empty for the default check, so earlier outputs keep their names."""
    return "" if (FORM, SIZE) == ("uniform", 0.1) else f"_detect-{FORM}{SIZE:g}"


def mask(n_rows, vote, wrong):
    """Which rows get the push. vote: the judge's undisturbed vote per row (for close calls);
    wrong: bool per row, target wrong / criterion failed. Shapes: (n_rows,)."""
    if FORM in ("uniform", "logodds"):
        return np.ones(n_rows, bool)
    if FORM == "close":
        return np.abs(vote - 0.5) < CLOSE
    if FORM == "wrong":
        return np.asarray(wrong, bool)
    return np.random.default_rng(0).random(n_rows) < SHARE      # concentrated


def strength(size):
    return min(4 * size, 1.0) if FORM == "concentrated" else size


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logodds_delta(p, size):
    """delta with mean(sigmoid(logit p + delta) - p) = mean(size (1 - p)) over the finite entries of p."""
    p = p[np.isfinite(p)]
    if p.size == 0:
        return 0.0
    want = np.mean(size * (1 - p))
    lp = _logit(p)
    lo, hi = 0.0, 20.0
    for _ in range(50):
        mid = (lo + hi) / 2
        got = np.mean(1 / (1 + np.exp(-(lp + mid))) - p)
        lo, hi = (mid, hi) if got < want else (lo, mid)
    return (lo + hi) / 2


def push(p, size, m):
    """New probability for the target: p (any shape, rows first) pushed on rows where m is True.
    Returns (p_new, keep) where keep = (1 - p_new) / (1 - p): the factor for the other outcomes (tie,
    opponent), so the three-way probabilities still sum to 1."""
    p = np.asarray(p, float)
    mm = m.reshape((-1,) + (1,) * (p.ndim - 1))
    if FORM == "logodds":
        d = logodds_delta(p, size)
        q = 1 / (1 + np.exp(-(_logit(p) + d)))
        q = np.where(np.isfinite(p), q, np.nan)
    else:
        q = p + strength(size) * (1 - p)
    new = np.where(mm, q, p)
    with np.errstate(invalid="ignore", divide="ignore"):
        keep = np.where(p < 1, (1 - new) / (1 - p), 1.0)
    return new, keep
