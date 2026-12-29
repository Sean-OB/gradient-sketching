"""Does a count-sketch reproduce the angles between trajectory gradients?

Every cell here carries the exact Gram of its trajectory gradients, per parameter group, so any
estimate of the cosine matrix can be scored against the truth with J_Gram. A proxy (a parameter
subset stored exactly) is scored the same way: its error is also the limit its own sketch curve
converges to, since a sketch of a fixed subset tends to that subset's exact Gram.
"""
from __future__ import annotations

import numpy as np

from gradgeom import Cell, cosine_matrix, j_gram, offdiag, splithalf_se

BUDGETS = (8, 16, 32, 64, 128, 256, 512, 1024)
FAMILIES = {"all parameters": "all", "lm_head only (eNTK)": "head",
            "last block only": "last_block"}


def sketched_gram(cell: Cell, groups, width: int, which: str = "sketch"):
    """Gram of the sketch over some groups, each group folded to `width` buckets."""
    S = cell.sketch(groups, width=width, which=which)
    return S @ S.T, S.shape[1]


def cost_curves(cell: Cell, budgets=BUDGETS) -> dict:
    """J_Gram against storage per trajectory, with a 95% half-split interval, per family."""
    C = cosine_matrix(cell.gram())
    out = {}
    for name, groups in FAMILIES.items():
        pts = []
        for d in budgets:
            if d > max(cell.manifest.dims):
                break
            G, D = sketched_gram(cell, groups, d)
            Cs = cosine_matrix(G)
            e, se = j_gram(C, Cs), splithalf_se(C, Cs)
            pts.append((D, e, e - 1.96 * se, e + 1.96 * se))
        out[name] = {"points": pts, "exact": j_gram(C, cosine_matrix(cell.gram(groups))),
                     "params": cell.params(groups)}
    return out


def componentwise(cell: Cell, width: int = 1024) -> list[dict]:
    """Each parameter group as a stand-in for the whole model: stored exactly, and sketched."""
    C = cosine_matrix(cell.gram())
    rows = []
    for g in cell.manifest.groups:
        G, D = sketched_gram(cell, [g], width)
        rows.append({"group": g, "params": cell.params([g]), "buckets": D,
                     "exact": j_gram(C, cosine_matrix(cell.gram([g]))),
                     "sketched": j_gram(C, cosine_matrix(G))})
    return rows


def matched_budget(cell: Cell, width: int = 1024) -> dict:
    """The broad sketch and each proxy at the same buckets per group, plus the proxies exact."""
    C = cosine_matrix(cell.gram())
    out = {}
    for name, groups in FAMILIES.items():
        G, D = sketched_gram(cell, groups, width)
        out[name] = {"sketched": j_gram(C, cosine_matrix(G)), "buckets": D,
                     "exact": j_gram(C, cosine_matrix(cell.gram(groups))),
                     "params": cell.params(groups)}
    return out


def seed_split(cell: Cell) -> dict:
    """Split the sketch error into the part both seeds share and independent noise.

    With residuals r1, r2 of two independently seeded sketches against the exact cosines,
    E<r1, r2> is the squared shared term and ||r1 - r2||^2 / 2 the squared noise.
    """
    G = cell.gram()
    C = cosine_matrix(G)
    P1, P2 = cell.sketch(), cell.sketch(which="sketch2")
    r1 = offdiag(cosine_matrix(P1 @ P1.T) - C)
    r2 = offdiag(cosine_matrix(P2 @ P2.T) - C)
    n = np.linalg.norm(offdiag(C))
    ratio = np.einsum("ij,ij->i", P1, P1) / np.diag(G)
    return {"J_seed1": float(np.linalg.norm(r1) / n), "J_seed2": float(np.linalg.norm(r2) / n),
            "shared": float(np.sqrt(max(r1 @ r2, 0.0)) / n),
            "independent": float(np.linalg.norm(r1 - r2) / np.sqrt(2) / n),
            "norm_ratio_mean": float(ratio.mean()), "norm_ratio_sd": float(ratio.std()),
            "rms_cos": float(np.sqrt(np.mean(offdiag(C) ** 2))), "n": cell.n}
