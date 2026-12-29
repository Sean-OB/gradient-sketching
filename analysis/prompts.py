"""Structure across prompts (S1 Q2): per-prompt GRPO gradients, their cosine Gram, their norms
and their norms against pass rate. How a multi-prompt estimate approaches the population gradient
with budget is a slice of the allocation surface (analysis.allocation).

A prompt's gradient is the Dr. GRPO estimate over its whole pool,

    g_p = sum_i (c_i - V_p) / n_p * phi_i,      V_p the pool's pass rate,

so g_p = V_p (1 - V_p) (mu_success - mu_failure). Prompts with a single outcome have g_p = 0 and are
left out. A count-sketch of width D estimates a cosine with sd ~ 1/sqrt(D), the noise floor.
"""
from __future__ import annotations

import numpy as np


def prompt_gradients(cell):
    """-> dict(g (P, D) gradients of the prompts with both outcomes, V, prompt, n_all prompts,
    depth rollouts per prompt)."""
    g, V, keep, n = [], [], [], []
    for p, idx in cell.prompts():
        n.append(len(idx))
        c = cell["correct"][idx].astype(np.float64)
        v = c.mean()
        if 0 < v < 1:
            g.append((c - v) / len(c) @ cell["sketch"][idx].astype(np.float64))
            V.append(v)
            keep.append(p)
    return {"g": np.array(g), "V": np.array(V), "prompt": np.array(keep), "n_all": len(n),
            "depth": min(n)}


def cosines(g):
    u = g / np.linalg.norm(g, axis=1, keepdims=True)
    return u @ u.T


def coherence(C):
    """Summary of the off-diagonal cosines of a cosine Gram."""
    off = C[~np.eye(len(C), dtype=bool)]
    return {"mean": off.mean(), "median": np.median(off), "sd": off.std(),
            "frac_positive": (off > 0).mean(), "q99_abs": np.quantile(np.abs(off), 0.99)}


def spectral_order(C):
    """Prompt order along the Fiedler vector of the Laplacian of the positive cosines."""
    W = np.clip(C, 0, None)
    np.fill_diagonal(W, 0)
    _, vecs = np.linalg.eigh(np.diag(W.sum(1)) - W)
    return np.argsort(vecs[:, 1])


def v1v_fit(V, r):
    """One scale a in r ~ a V(1 - V), least squares through the origin. -> (a, R^2)."""
    x = V * (1 - V)
    a = (r @ x) / (x @ x)
    res = r - a * x
    return float(a), float(1 - res @ res / ((r - r.mean()) ** 2).sum())


def binned_median(V, r, width=0.1, min_count=4):
    """Median of r within pass-rate bins holding at least `min_count` prompts. -> (centres, medians)."""
    edges = np.linspace(0, 1, int(round(1 / width)) + 1)
    out = [((lo + hi) / 2, np.median(r[(V >= lo) & (V < hi)])) for lo, hi in zip(edges[:-1], edges[1:])
           if ((V >= lo) & (V < hi)).sum() >= min_count]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def splithalf_sqnorms(cell, splits=16, seed=0):
    """Unbiased squared norm of each prompt's gradient: <g_A, g_B> of two disjoint random halves of
    its pool (each half its own Dr. GRPO estimate), averaged over `splits` halvings. The plain norm
    |g_p|^2 is biased upward by the pool's sampling noise; this is not. Same prompts as
    prompt_gradients."""
    rng = np.random.default_rng(seed)
    out = []
    for p, idx in cell.prompts():
        c = cell["correct"][idx].astype(np.float64)
        if not 0 < c.mean() < 1:
            continue
        X = cell["sketch"][idx].astype(np.float64)
        dots = []
        for _ in range(splits):
            perm = rng.permutation(len(c))
            A, B = perm[: len(c) // 2], perm[len(c) // 2:]
            gA = (c[A] - c[A].mean()) / len(A) @ X[A]
            gB = (c[B] - c[B].mean()) / len(B) @ X[B]
            dots.append(gA @ gB)
        out.append(np.mean(dots))
    return np.array(out)
