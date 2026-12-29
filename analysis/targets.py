"""Target objectives (S1 Q3): which gradient each baseline or prompt weighting points at.

A prompt with n rollouts, outcomes c_i in {0, 1} and pass rate V = mean(c) contributes
sum_i w_i phi_i to a target's aggregate gradient, where phi_i is rollout i's score gradient.
Weights are divided by the group size, never by the group std (Dr. GRPO); a group with V in {0, 1}
contributes nothing to any group-baselined target:

    grpo         (c - V) / n                         pass@1
    fixedv:v     (c - v) / n                         fixed baseline v; fixedv:pop = pooled pass rate
    pos_only     c / n                               identical to fixedv:0.0
    neg_only     -(1 - c) / n                        identical to fixedv:1.0
    pos_grpo     c (1 - V) / n                       GRPO's term on the successes
    neg_grpo     -(1 - c) V / n                      GRPO's term on the failures
    passk:k      (1 - V)^(k-1) (c - V) / n           REINFORCE on 1 - (1 - p)^k
    allk:k       V^(k-1) (c - V) / n                 REINFORCE on p^k
    grpo_std     (c - V) / (n sqrt(V (1 - V)))       GRPO with std normalisation
    maxrl:T      (1 - (1 - V)^T) / V (c - V) / n     MaxRL truncated at T; T = inf is log p

With mu_S, mu_F the success and failure mean scores and phibar = V mu_S + (1 - V) mu_F, these hold
exactly at any sample size:

    grpo = pos_grpo + neg_grpo = passk:2 + allk:2
    pos_grpo - passk:2 = V (1 - V) phibar = -(neg_grpo - allk:2)

and E[phibar] = 0 (the score-function identity), so {pos_grpo, passk:2}, {neg_grpo, allk:2} and
{grpo, pos_only, neg_only} each share one population gradient.
"""
from __future__ import annotations

import numpy as np

from gradgeom.sketch import fold

FIXED = [0.0, 0.25, 0.5, 0.75, 1.0]
NAMES = (["grpo"] + [f"fixedv:{v}" for v in FIXED]
         + ["fixedv:pop", "pos_only", "neg_only", "pos_grpo", "neg_grpo",
            "passk:2", "passk:4", "passk:8", "allk:2", "grpo_std", "maxrl:16", "maxrl:inf"])
# objectives that weight prompts differently (S1-Q3-F1) and the GRPO family (S1-Q3-F4)
PROMPT_WEIGHTING = ["grpo", "grpo_std", "passk:2", "passk:4", "passk:8", "maxrl:16", "maxrl:inf",
                    "allk:2"]
FAMILY = ["grpo", "pos_grpo", "neg_grpo", "passk:2", "allk:2"]
DUPLICATES = {"pos_only", "neg_only"}         # = fixedv:0.0 and fixedv:1.0


def label(name):
    special = {"grpo": "GRPO", "fixedv:pop": "fixed V = pooled",
               "fixedv:0.0": "fixed V = 0 (positives only)",
               "fixedv:1.0": "fixed V = 1 (negatives only)",
               "pos_only": "positives only", "neg_only": "negatives only",
               "pos_grpo": "GRPO positives", "neg_grpo": "GRPO negatives",
               "grpo_std": "GRPO, std-normalized", "maxrl:inf": "log p (MaxRL, TailRL)"}
    if name in special:
        return special[name]
    kind, arg = name.split(":")
    return {"fixedv": f"fixed V = {arg}", "passk": f"pass@{arg}", "allk": f"all@{arg}",
            "maxrl": f"MaxRL, T = {arg}"}[kind]


def weights(name, c, V, Vpop=None):
    """Per-rollout weights of target `name` for one prompt (outcomes c, pass rate V)."""
    n = float(len(c))
    live = 0 < V < 1
    if name == "grpo":
        return (c - V) / n if live else np.zeros_like(c)
    if name.startswith("fixedv:"):
        v = Vpop if name == "fixedv:pop" else float(name.split(":")[1])
        return (c - v) / n
    if name == "pos_only":
        return c / n
    if name == "neg_only":
        return -(1 - c) / n
    if name == "pos_grpo":
        return c * (1 - V) / n
    if name == "neg_grpo":
        return -(1 - c) * V / n
    if not live:
        return np.zeros_like(c)
    kind, arg = name.split(":") if ":" in name else (name, "")
    if kind == "passk":
        return (1 - V) ** (float(arg) - 1) * (c - V) / n
    if kind == "allk":
        return V ** (float(arg) - 1) * (c - V) / n
    if kind == "grpo_std":
        return (c - V) / (n * np.sqrt(V * (1 - V)))
    if kind == "maxrl":
        scale = 1 / V if arg == "inf" else (1 - (1 - V) ** float(arg)) / V
        return scale * (c - V) / n
    raise ValueError(name)


def block(cell, rows, width=None, which="sketch", groups="all"):
    """Sketch rows of a cell as float64, each group folded to `width` buckets if given."""
    S = np.asarray(cell[which][rows], dtype=np.float64)
    names = cell.manifest.select(groups)
    if width is None and names == cell.manifest.groups:
        return S
    sl = cell.manifest.slices()
    parts = [S[:, sl[g]] for g in names]
    if width:
        parts = [fold(p, min(width, p.shape[1])) for p in parts]
    return np.concatenate(parts, axis=1)


def prompts(cell, width=None, which="sketch"):
    """(outcomes, sketch rows) of every prompt, in prompt-id order."""
    c_all = np.asarray(cell["correct"], dtype=np.float64)
    for _, rows in cell.prompts():
        yield c_all[rows], block(cell, rows, width, which)


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))


def build(cell, names=NAMES, width=None, seed=0):
    """Everything S1 Q3 reads from one cell, in one pass over its prompts.

    G            cosine between every pair of target aggregates, at full pool depth
    norms        aggregate norm per target
    reliability  split-half cosine per target: every prompt's pool split once at random (the same
                 split for every target), the target built on each half, the two compared
    V            pass rate per prompt
    pos_neg      per prompt, cos(sum of successes' scores, sum of failures' scores); NaN
                 unless the prompt has both outcomes
    """
    rng = np.random.default_rng(seed)
    Vpop = float(np.mean(cell["correct"]))
    T = len(names)
    agg, half_a, half_b = None, None, None
    Vs, pos_neg, depth = [], [], []
    for c, X in prompts(cell, width):
        if agg is None:
            agg, half_a, half_b = (np.zeros((T, X.shape[1])) for _ in range(3))
        V = float(c.mean())
        agg += np.stack([weights(nm, c, V, Vpop) for nm in names]) @ X
        perm = rng.permutation(len(c))
        for h, acc in ((perm[: len(c) // 2], half_a), (perm[len(c) // 2:], half_b)):
            Vh = float(c[h].mean())
            acc += np.stack([weights(nm, c[h], Vh, Vpop) for nm in names]) @ X[h]
        ok = 0 < V < 1
        pos_neg.append(cos(X[c > 0.5].sum(0), X[c < 0.5].sum(0)) if ok else np.nan)
        Vs.append(V)
        depth.append(len(c))
    norms = np.linalg.norm(agg, axis=1)
    U = agg / np.clip(norms, 1e-300, None)[:, None]
    return {"names": list(names), "G": U @ U.T, "norms": norms,
            "reliability": np.array([cos(a, b) for a, b in zip(half_a, half_b)]),
            "V": np.array(Vs), "pos_neg": np.array(pos_neg), "Vpop": Vpop,
            "n_prompt": len(Vs), "depth": int(min(depth))}


def select(res, names):
    """Rows / columns of the target Gram for `names`, in that order."""
    i = [res["names"].index(n) for n in names]
    return res["G"][np.ix_(i, i)]


def identities(res):
    """The exact finite-sample relations, from the Gram and norms alone (each should be 1)."""
    nm, G, nz = res["names"], res["G"], res["norms"]
    k = {n: i for i, n in enumerate(nm)}
    ip = lambda a, b: G[k[a], k[b]] * nz[k[a]] * nz[k[b]]
    sq = lambda a: nz[k[a]] ** 2
    plus = lambda a, b: np.sqrt(sq(a) + sq(b) + 2 * ip(a, b))
    minus = lambda a, b: np.sqrt(max(sq(a) + sq(b) - 2 * ip(a, b), 0.0))
    g = nz[k["grpo"]]
    return {"|pos_grpo + neg_grpo| / |grpo|": plus("pos_grpo", "neg_grpo") / g,
            "|passk:2 + allk:2| / |grpo|": plus("passk:2", "allk:2") / g,
            "|pos_grpo - passk:2| / |neg_grpo - allk:2|":
                minus("pos_grpo", "passk:2") / minus("neg_grpo", "allk:2"),
            "cos(pos_only, fixedv:0.0)": G[k["pos_only"], k["fixedv:0.0"]],
            "cos(neg_only, fixedv:1.0)": G[k["neg_only"], k["fixedv:1.0"]]}


def gaps(res, pairs=(("pos_grpo", "passk:2"), ("neg_grpo", "allk:2"),
                     ("fixedv:0.0", "grpo"), ("fixedv:1.0", "grpo"))):
    """For target pairs sharing a population gradient: observed cosine, the gap |a - b| relative
    to |b|, and the cosine predicted if the gap were noise orthogonal to b."""
    nm, G, nz = res["names"], res["G"], res["norms"]
    out = []
    for a, b in pairs:
        i, j = nm.index(a), nm.index(b)
        gap = np.sqrt(max(nz[i] ** 2 + nz[j] ** 2 - 2 * G[i, j] * nz[i] * nz[j], 0.0))
        out.append((a, b, G[i, j], gap / nz[j], nz[j] / np.hypot(nz[j], gap)))
    return out


def cross_half(cell, pairs, names=None, nsplit=16, seed=0, width=None):
    """Cosine between target a built on one half of every prompt's rollouts and target b built on
    the other half (no rollout shared), averaged over random splits and both orientations, and the
    same divided by sqrt(reliability_a reliability_b), the split-half cosines of a and b."""
    names = names or sorted({n for p in pairs for n in p})
    Vpop = float(np.mean(cell["correct"]))
    data = list(prompts(cell, width))
    rng = np.random.default_rng(seed)
    rel = {n: [] for n in names}
    cross = {p: [] for p in pairs}
    for _ in range(nsplit):
        perms = [rng.permutation(len(c)) for c, _ in data]
        A, B = {n: 0.0 for n in names}, {n: 0.0 for n in names}
        for (c, X), p in zip(data, perms):
            for h, acc in ((p[: len(p) // 2], A), (p[len(p) // 2:], B)):
                Vh = float(c[h].mean())
                for n in names:
                    acc[n] = acc[n] + weights(n, c[h], Vh, Vpop) @ X[h]
        for n in names:
            rel[n].append(cos(A[n], B[n]))
        for a, b in pairs:
            cross[(a, b)] += [cos(A[a], B[b]), cos(B[a], A[b])]
    R = {n: float(np.mean(v)) for n, v in rel.items()}
    return {p: (float(np.mean(v)), float(np.mean(v)) / np.sqrt(R[p[0]] * R[p[1]]))
            for p, v in cross.items()}, R
