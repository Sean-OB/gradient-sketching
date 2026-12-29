"""Does a sketched trajectory recover how far the run actually moved?

With m_i the Adam step at optimiser step i, ||sum_i m_i||^2 = sum_ij ||m_i|| ||m_j|| cos(m_i, m_j).
The step norms are recorded exactly, so an estimator only supplies the angles: rescale each
sketched step to its exact length and add them up. J_path compares the result with the exact
Adam-only displacement, taken from checkpoints and corrected for decoupled weight decay, which the
recorded steps do not contain.

Narrower widths are drawn by permuting a group's buckets before folding, which gives a different
but equally valid count-sketch; the spread over draws is the band. At the stored width the fold is
the identity, so that point is a single realisation.
"""
from __future__ import annotations

import numpy as np

from gradgeom import Trace

BUDGETS = (8, 16, 32, 64, 128, 256, 512, 1024)
FAMILIES = {"all parameters": "all", "lm_head only (eNTK)": "head",
            "last block only": "last_block"}
DRAWS = 8
SEED = 20260922


def j_path(trace: Trace, budgets=BUDGETS, draws: int = DRAWS, seed: int = SEED) -> dict:
    """J_path per family and width at every anchor, averaged over foldings."""
    m = trace.manifest
    sl, dims = m.slices(), dict(zip(m.groups, m.dims))
    anchors = sorted(trace.anchors.items(), key=lambda kv: kv[1]["optimizer_steps"])
    k_max = anchors[-1][1]["optimizer_steps"]
    G = trace["upd_grp"][:k_max].astype(np.float64)
    step = trace["lr"][:k_max] * trace.norms("upd")[:k_max]
    rng = np.random.default_rng(seed)
    perms = {(g, r): rng.permutation(dims[g]) for g in m.groups for r in range(draws)}
    out = {}
    for name, which in FAMILIES.items():
        groups = m.select(which)
        rows = []
        for d in budgets:
            if d > max(dims.values()):
                break
            J = np.zeros((draws, len(anchors)))
            for r in range(draws):
                V = np.concatenate([_fold(G[:, sl[g]][:, perms[(g, r)]], d) for g in groups], axis=1)
                n = np.linalg.norm(V, axis=1)
                V *= np.where(n > 0, step / np.maximum(n, 1e-300), 0.0)[:, None]
                acc, prev = np.zeros(V.shape[1]), 0
                for a, (t, ref) in enumerate(anchors):
                    k = ref["optimizer_steps"]
                    acc += V[prev:k].sum(0)
                    prev = k
                    J[r, a] = abs(1 - np.linalg.norm(acc) / ref["adam_displacement"])
            last = J[:, -1]
            half = 1.96 * last.std(ddof=1) / np.sqrt(draws)
            rows.append({"width": d, "stored": len(groups) * min(d, max(dims[g] for g in groups)),
                         "J": float(last.mean()), "lo": max(float(last.mean() - half), 1e-12),
                         "hi": float(last.mean() + half),
                         "per_anchor": {t: float(J[:, a].mean()) for a, (t, _) in enumerate(anchors)}})
        out[name] = rows
    return out


def _fold(B, d):
    return B.reshape(len(B), B.shape[1] // d, d).sum(1) if d < B.shape[1] else B
