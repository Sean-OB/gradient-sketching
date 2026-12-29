"""How closely an estimated cosine matrix reproduces an exact one."""
from __future__ import annotations

import numpy as np


def cosine_matrix(G: np.ndarray) -> np.ndarray:
    """Cosines from a Gram matrix. A zero-norm row gets zero cosines rather than NaN."""
    d = np.sqrt(np.clip(np.diag(G), 1e-300, None))
    return G / np.outer(d, d)


def offdiag(M: np.ndarray) -> np.ndarray:
    return M[~np.eye(len(M), dtype=bool)]


def j_gram(C_exact: np.ndarray, C_est: np.ndarray) -> float:
    """Relative Frobenius error over off-diagonal cosines: 0 is exact, 1 is predicting all zeros."""
    e, s = offdiag(C_exact), offdiag(C_est)
    return float(np.linalg.norm(s - e) / np.linalg.norm(e))


def splithalf_se(C_exact: np.ndarray, C_est: np.ndarray, fn=j_gram, draws: int = 200,
                 seed: int = 0) -> float:
    """Standard error of fn(C_exact, C_est) at the full sample, from disjoint half-splits.

    The two halves are independent, so Var(full) = Var(half) / 2 = Var(a - b) / 4.
    """
    rng = np.random.default_rng(seed)
    n = len(C_exact)
    d = []
    for _ in range(draws):
        p = rng.permutation(n)
        a, b = p[: n // 2], p[n // 2:]
        d.append(fn(C_exact[np.ix_(a, a)], C_est[np.ix_(a, a)])
                 - fn(C_exact[np.ix_(b, b)], C_est[np.ix_(b, b)]))
    return float(np.std(d) / 2)
