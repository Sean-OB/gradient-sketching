"""Per-prompt gradient noise scale B_simple = tr(Sigma) / |G|^2 (McCandlish et al. 2018), in ROLLOUTS.

For one prompt the per-rollout GRPO contributions are x_i = (c_i - V) phi_i over its full pool; |G|^2
is the unbiased U-statistic and tr(Sigma) the unbiased sample trace, both quadratic forms in the
prompt's Gram. Under independent per-rollout noise the reliability curve is then predicted with no
free parameter,

    A(b) = 1 / sqrt((1 + B/b) (1 + B/(n - b)))        (b rollouts against the other n - b),

which reaches 0.5 at b = B for two equal halves. The per-run noise scale across prompts, from the
training traces, is in analysis.trajectory.
"""
from __future__ import annotations

import numpy as np

from .reliability import crossing, prompt_grams


def prompt_noise(G, c):
    """B_simple of one prompt from its Gram G and outcomes c (inf when |G|^2 is not resolved)."""
    n = len(c)
    w = c - c.mean()
    d = w * w * np.diag(G)
    T = w @ G @ w                                    # ||sum_i x_i||^2
    g2 = (T - d.sum()) / (n * (n - 1))
    tr = n / (n - 1) * (d.mean() - T / n ** 2)
    return {"V": c.mean(), "n": n, "G2": g2, "trS": tr, "B": tr / g2 if g2 > 0 else np.inf}


def model_curve(b, B, n):
    b = np.asarray(b, float)
    return 1 / np.sqrt((1 + B / b) * (1 + B / (n - b)))


def predicted_crossing(B, n, bmax):
    """Budget at which the model curve reaches 0.5, censored at the largest measured budget."""
    if not np.isfinite(B):
        return np.nan
    b = np.geomspace(2, bmax, 4000)
    return crossing(b, model_curve(b, B, n))


def censoring_limit(n, bmax):
    """The B_simple at which the model crosses 0.5 exactly at bmax: (1 + B/bmax)(1 + B/(n - bmax)) = 4."""
    qa, qb = 1 / (bmax * (n - bmax)), 1 / bmax + 1 / (n - bmax)
    return (-qb + np.sqrt(qb * qb + 12 * qa)) / (2 * qa)


def cell_noise(cell):
    """prompt_noise of every prompt of a cell with both outcomes."""
    rows = [dict(prompt=p, **prompt_noise(G, c)) for p, c, G in prompt_grams(cell) if 0 < c.mean() < 1]
    return {k: np.array([r[k] for r in rows]) for k in ("prompt", "V", "n", "G2", "trS", "B")}
