"""Per-prompt reliability of policy-gradient estimators that differ only in their baseline.

For one prompt with n rollouts (outcomes c_i, sketched scores phi_i), an estimator on a subset S of
b rollouts is g_S = sum_{i in S} a_i phi_i with

    grpo          a_i = c_i - mean_S(c)
    rloo          a_i = c_i - mean_{S minus i}(c)            = b/(b-1) grpo, the same direction
    minvar        a_i = c_i - sum_S q c / sum_S q,  q = |phi|^2   (variance-minimising baseline)
    rloo_minvar   the same weighted mean over S minus i
    fixedv:V      a_i = c_i - V
    pcgrad        grpo split into its success and failure parts; if they conflict each is projected
                  onto the normal plane of the other (PCGrad), then summed

RELIABILITY is the cosine of g_S with one common reference, the GRPO estimate on the prompt's
other n - b rollouts, averaged over random subsets. All estimators share the population gradient up
to scale, so this measures convergence to it, and the grpo row is the plain reliability curve.
Two conventions: `cond` keeps draws where both the subset and the complement contain both outcomes
(the same draws for every estimator); `uncond` keeps every draw, a zero vector counting as cos 0.

Everything is a quadratic form in the prompt's Gram M = Phi Phi^T. Each prompt draws `ndraw`
permutations, and every budget is a prefix of the same permutation (common random numbers).
"""
from __future__ import annotations

import numpy as np

from .targets import block

BUDGETS = [2, 4, 8, 16, 32, 64, 128, 256, 512]
FIXED = [0.0, 0.25, 0.5, 0.75, 1.0]
ESTIMATORS = ["grpo", "rloo", "minvar", "rloo_minvar"] + [f"fixedv:{v:g}" for v in FIXED] + ["pcgrad"]
SHOWN = ["grpo", "minvar", "fixedv:0", "fixedv:0.25", "fixedv:0.5", "fixedv:0.75", "fixedv:1"]
LABEL = {"grpo": "GRPO (group-mean baseline)", "rloo": "RLOO (leave-one-out mean)",
         "minvar": "min-variance baseline (|phi|^2-weighted mean)",
         "rloo_minvar": "leave-one-out min-variance baseline",
         "fixedv:0": "fixed V = 0 (positives only)", "fixedv:0.25": "fixed V = 0.25",
         "fixedv:0.5": "fixed V = 0.5", "fixedv:0.75": "fixed V = 0.75",
         "fixedv:1": "fixed V = 1 (negatives only)", "pcgrad": "GRPO with PCGrad"}


def weights(name, c, q):
    b = len(c)
    if name == "grpo":
        return c - c.mean()
    if name == "rloo":
        return c - (c.sum() - c) / (b - 1)
    if name == "minvar":
        return c - (q @ c) / q.sum()
    if name == "rloo_minvar":
        return c - ((q @ c) - q * c) / (q.sum() - q)
    if name.startswith("fixedv:"):
        return c - float(name.split(":")[1])
    raise KeyError(name)


def pcgrad_weights(c, M):
    a = c - c.mean()
    ap, an = a * (c > 0.5), a * (c < 0.5)
    ip = ap @ M @ an
    if ip >= 0:
        return a
    pp, nn = ap @ M @ ap, an @ M @ an
    if pp <= 0 or nn <= 0:
        return a
    return (ap - ip / nn * an) + (an - ip / pp * ap)


def prompt_table(M, c, rng, budgets=BUDGETS, ndraw=256, estimators=ESTIMATORS):
    """(cond sums, cond counts, uncond sums) over (estimator, budget) for one prompt's Gram M."""
    n = len(c)
    q = np.diag(M).copy()
    cs, us = np.zeros((len(estimators), len(budgets))), np.zeros((len(estimators), len(budgets)))
    cn = np.zeros(len(budgets))
    perms = np.stack([rng.permutation(n) for _ in range(ndraw)])
    for k, b in enumerate(budgets):
        R = np.zeros((n, ndraw))
        for d in range(ndraw):
            C = perms[d, b:]
            R[C, d] = c[C] - c[C].mean()            # GRPO reference on the complement
        W = M @ R
        RR = np.einsum("nd,nd->d", R, W)
        for d in range(ndraw):
            S = perms[d, :b]
            cS, cC = c[S], c[perms[d, b:]]
            nondeg = (0 < cS.sum() < b) and (0 < cC.sum() < n - b)
            cn[k] += nondeg
            Mss = M[np.ix_(S, S)]
            for e, name in enumerate(estimators):
                a = pcgrad_weights(cS, Mss) if name == "pcgrad" else weights(name, cS, q[S])
                aa = float(a @ Mss @ a)
                cosv = 0.0 if (aa <= 1e-300 or RR[d] <= 1e-300) else float(a @ W[S, d]) / np.sqrt(
                    aa * RR[d])
                us[e, k] += cosv
                if nondeg:
                    cs[e, k] += cosv
    return cs, cn, us


def compute(cell, budgets=BUDGETS, ndraw=256, seed=0, width=None):
    """Per prompt with both outcomes: pass rate and (estimator x budget) reliability, both
    conventions. Budgets that leave no room for a complement are skipped."""
    rng = np.random.default_rng(seed)
    correct = np.asarray(cell["correct"], np.float64)
    P, V, AC, NC, AU = [], [], [], [], []
    for p, rows in cell.prompts():
        c = correct[rows]
        if not 0 < c.mean() < 1:
            continue
        Phi = block(cell, rows, width).astype(np.float32)
        M = (Phi @ Phi.T).astype(np.float64)
        bs = [b for b in budgets if 2 * b < len(c)]
        cs, cn, us = prompt_table(M, c, rng, bs, ndraw)
        with np.errstate(invalid="ignore", divide="ignore"):
            AC.append(cs / cn[None, :])
        NC.append(cn)
        AU.append(us / ndraw)
        P.append(int(p))
        V.append(float(c.mean()))
    return {"estimators": list(ESTIMATORS), "budgets": np.array(bs), "prompt": np.array(P),
            "V": np.array(V), "a_cond": np.array(AC), "n_cond": np.array(NC),
            "a_uncond": np.array(AU), "ndraw": ndraw}


def median_curve(res, estimator, which="a_cond"):
    """Median over prompts of the reliability at each budget (NaN where no prompt has a value)."""
    A = res[which][:, res["estimators"].index(estimator), :]
    with np.errstate(all="ignore"):
        return np.array([np.nanmedian(col) if np.isfinite(col).any() else np.nan for col in A.T])


def measured_cross(g, A, target=0.5):
    """Budget where a curve first reaches `target`, log-linear interpolation; NaN if never."""
    if not np.isfinite(A).any() or np.nanmax(A) < target:
        return np.nan
    i = int(np.argmax(A >= target))
    if i == 0:
        return float(g[0])
    t = (target - A[i - 1]) / (A[i] - A[i - 1])
    return float(np.exp(np.log(g[i - 1]) + t * (np.log(g[i]) - np.log(g[i - 1]))))


def fit_sigmoid(b, A, n50=400, nk=160, refine=3, lo=1.0, hi=1e9, klo=0.15, khi=4.0):
    """Least-squares A(b) = 1 / (1 + (b50 / b)^k), a logistic in log b with its ceiling at 1, so
    b50 is where it crosses 0.5. Grid search in (log b50, log k), then refined around the best."""
    b, A = np.asarray(b, float), np.asarray(A, float)
    l5, h5, lk, hk = np.log(lo), np.log(hi), np.log(klo), np.log(khi)
    best = (np.inf, 1.0, 1.0)
    for _ in range(refine + 1):
        b50 = np.exp(np.linspace(l5, h5, n50))[:, None, None]
        kk = np.exp(np.linspace(lk, hk, nk))[None, :, None]
        sse = ((1.0 / (1.0 + (b50 / b) ** kk) - A) ** 2).sum(-1)
        i, j = np.unravel_index(np.argmin(sse), sse.shape)
        if sse[i, j] < best[0]:
            best = (float(sse[i, j]), float(b50[i, 0, 0]), float(kk[0, j, 0]))
        w5, wk = (h5 - l5) / 8, (hk - lk) / 8
        l5, h5 = np.log(best[1]) - w5, np.log(best[1]) + w5
        lk, hk = max(np.log(klo), np.log(best[2]) - wk), min(np.log(khi), np.log(best[2]) + wk)
        n50, nk = 120, 100
    return {"b50": best[1], "k": best[2], "rms": float(np.sqrt(best[0] / len(A)))}


def half_budget(g, med, min_reach=0.05):
    """(b*, kind): the budget where the median curve reaches 0.5 -- 'measured' if it does within
    the grid, else 'extrapolated' by the sigmoid; 'not estimable' if it never exceeds min_reach."""
    m = measured_cross(g, med)
    if np.isfinite(m):
        return m, "measured"
    if not np.isfinite(med).any() or np.nanmax(med) < min_reach:
        return np.nan, "not estimable"
    ok = np.isfinite(med)
    return fit_sigmoid(np.asarray(g)[ok], med[ok])["b50"], "extrapolated"
