"""Per-prompt reliability of the GRPO gradient estimate against the number of rollouts (S1 Q1).

For one prompt with a pool T of n rollouts (outcomes c_i, sketched scores phi_i),

    A(b) = E[cos(J(S), J(T \\ S))],    S a uniformly random subset of size b,

where J(S) = (1/|S|) sum_{i in S} (c_i - mean_S c) phi_i is the Dr. GRPO estimate from S alone
(advantages centered on the subset's own mean, divided by its size). A side whose outcomes are all
equal has J = 0 exactly. `a_uncond` counts such a draw as cosine 0, `a_cond` averages only over
draws where both sides are non-degenerate, and `p_nondeg` is the fraction of those, so
a_uncond = p_nondeg * a_cond.

Every draw is a quadratic form in the prompt's Gram G = Phi Phi^T, so G is formed once and a draw
costs O(n^2) rather than O(n D). Draws are nested: one permutation supplies every budget as a prefix
(common random numbers, so a curve is smooth in b).
"""
from __future__ import annotations

import numpy as np


def budget_grid(n: int, points: int = 16) -> np.ndarray:
    """Log-spaced integer budgets from 2 to n/2."""
    g = np.unique(np.round(np.geomspace(2, n // 2, points)).astype(int))
    return g[(g >= 2) & (g <= n // 2)]


def pow2_grid(n: int) -> np.ndarray:
    """Powers of two from 2 to n/2."""
    return 2 ** np.arange(1, int(np.log2(n // 2)) + 1)


def prompt_grams(cell):
    """(prompt id, outcomes, Gram of its sketch rows) for every prompt, in id order."""
    for p, idx in cell.prompts():
        S = cell["sketch"][idx].astype(np.float64)
        yield p, cell["correct"][idx].astype(np.float64), S @ S.T


def _grpo_weights(mask, c):
    """Dr. GRPO weights of the rollouts in each row's subset: (c - subset mean) / subset size."""
    k = mask.sum(1, keepdims=True)
    return mask * (c - (mask @ c)[:, None] / k) / k


def prompt_curve(G, c, grid, draws, rng):
    """A(b) on `grid` for one prompt. Returns a_uncond, a_cond, p_nondeg, se (of a_uncond)."""
    n = len(c)
    perms = np.stack([rng.permutation(n) for _ in range(draws)])
    rank = np.argsort(perms, axis=1)                  # position of each rollout in each draw
    cos = np.zeros((draws, len(grid)))
    ok = np.zeros((draws, len(grid)), bool)
    for j, b in enumerate(grid):
        inside = rank < b
        wa, wb = _grpo_weights(inside, c), _grpo_weights(~inside, c)
        Ga = wa @ G
        num = np.einsum("dn,dn->d", Ga, wb)
        na = np.sqrt(np.maximum(np.einsum("dn,dn->d", Ga, wa), 0))
        nb = np.sqrt(np.maximum(np.einsum("dn,dn->d", wb @ G, wb), 0))
        ok[:, j] = (na > 0) & (nb > 0)
        cos[:, j] = np.where(ok[:, j], num / np.where(ok[:, j], na * nb, 1), 0)
    with np.errstate(invalid="ignore"):
        a_cond = (cos * ok).sum(0) / ok.sum(0)
    return cos.mean(0), a_cond, ok.mean(0), cos.std(0, ddof=1) / np.sqrt(draws)


def curves(cell, grid="geometric", draws=1024, seed=0):
    """Reliability curves of every prompt of a cell.

    Prompts with a single outcome over the whole pool (pass rate 0 or 1) have no estimand: they get
    a_cond NaN and zeros elsewhere and consume no random draws. One generator serves the whole cell,
    in prompt order.
    """
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("prompt", "pass_rate", "a_uncond", "a_cond", "p_nondeg", "se")}
    depth = None
    for p, c, G in prompt_grams(cell):
        depth = depth or len(c)
        assert len(c) == depth, "every prompt of a cell must have the same pool size"
        g = budget_grid(depth) if grid == "geometric" else pow2_grid(depth)
        V = c.mean()
        if 0 < V < 1:
            r = prompt_curve(G, c, g, draws, rng)
        else:
            z = np.zeros(len(g))
            r = (z, np.full(len(g), np.nan), z, z)
        out["prompt"].append(p)
        out["pass_rate"].append(V)
        for k, v in zip(("a_uncond", "a_cond", "p_nondeg", "se"), r):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out.update(grid=g, depth=depth, draws=draws)
    return out


def estimand(res, which="a_cond", drop_last=True):
    """Curves of the prompts that have an estimand (0 < V < 1), as the figures use them: the last
    budget (b = n/2, where the held-out side is smallest) is dropped."""
    keep = (res["pass_rate"] > 0) & (res["pass_rate"] < 1)
    sl = slice(0, -1) if drop_last else slice(None)
    return {"grid": res["grid"][sl], "A": res[which][keep][:, sl], "pass_rate": res["pass_rate"][keep],
            "prompt": res["prompt"][keep], "p_nondeg": res["p_nondeg"][keep][:, sl],
            "n_no_estimand": int((~keep).sum())}


def crossing(grid, a, target=0.5):
    """First budget at which a curve reaches `target`, interpolated log-linearly between grid points;
    NaN if it never does inside the grid (right-censored)."""
    g, a = np.asarray(grid, float), np.asarray(a, float)
    m = np.isfinite(a)
    if m.sum() < 2:
        return np.nan
    g, a = g[m], a[m]
    hit = np.flatnonzero(a >= target)
    if hit.size == 0:
        return np.nan
    j = hit[0]
    if j == 0:
        return g[0]
    t = (target - a[j - 1]) / (a[j] - a[j - 1])
    return float(np.exp(np.log(g[j - 1]) + t * np.log(g[j] / g[j - 1])))


def sigmoid_crossing(grid, a, refine=3):
    """Budget where A(b) = 1 / (1 + (b50 / b)^k) reaches 0.5, i.e. b50, fitted by least squares on a
    log grid of (b50, k) that is refined around the best point. Used only to extrapolate a curve
    that stays below 0.5 inside the measured budgets."""
    b, a = np.asarray(grid, float), np.asarray(a, float)
    lo5, hi5, lok, hik = np.log(1.0), np.log(1e9), np.log(0.15), np.log(4.0)
    best, n5, nk = (np.inf, 1.0, 1.0), 400, 160
    for _ in range(refine + 1):
        b50 = np.exp(np.linspace(lo5, hi5, n5))[:, None, None]
        k = np.exp(np.linspace(lok, hik, nk))[None, :, None]
        sse = ((1 / (1 + (b50 / b) ** k) - a) ** 2).sum(-1)
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        if sse[i, j] < best[0]:
            best = (sse[i, j], b50[i, 0, 0], k[0, j, 0])
        w5, wk = (hi5 - lo5) / 8, (hik - lok) / 8
        lo5, hi5 = np.log(best[1]) - w5, np.log(best[1]) + w5
        lok, hik = max(np.log(0.15), np.log(best[2]) - wk), min(np.log(4.0), np.log(best[2]) + wk)
        n5, nk = 120, 100
    return float(best[1])


def median_crossing(grid, med, floor=0.05):
    """Where the median curve over prompts crosses 0.5: measured if inside the grid, else the sigmoid
    extrapolation; NaN if the median never exceeds `floor` (no identifiable curve).
    Returns (budget, extrapolated)."""
    m = crossing(grid, med)
    if np.isfinite(m):
        return m, False
    if np.nanmax(med) < floor:
        return np.nan, False
    return sigmoid_crossing(grid, med), True


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    """Rank correlation, ties given their average rank."""
    def rank(v):
        v = np.asarray(v, float)
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        start = np.cumsum(cnt) - cnt
        return (start + (cnt - 1) / 2)[inv]
    return pearson(rank(x), rank(y))
