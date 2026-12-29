"""Rollout allocation (S1 Q4): how well a batch of P prompts x R rollouts per prompt estimates the
full-pool GRPO gradient, at a fixed total budget P R.

Each split halves every prompt's rollouts at random. One half builds the TARGET,
sum_p (1/h) sum_i (c_i - V_p) phi_i, the GRPO gradient of every prompt at half the pool depth.
The other half is the POOL designs draw from: a design draws P prompts with replacement and R
rollouts per prompt with replacement from that prompt's pool half, and its gradient is the sum
over prompts of the GRPO mean (1/R) sum_r (c_r - V) phi_r, V the drawn group's own pass rate. A
group whose drawn outcomes are all equal contributes zero; a design with no usable group has no
direction and is left out of the average (the conditional convention).

A batch of designs is a sparse weight matrix W over pool rows, so the design gradients are W @ X.
Only two numbers per design are needed: the projection on the target, W @ (X t), and the squared
norm |W @ X|^2, which is accumulated over column blocks of X so memory stays bounded. This is exact;
the Monte-Carlo is the only approximation.

ALLOCATION RULES (rules) spend a total budget B unevenly across prompts, with the TRUE pass rate
V_p of each prompt (from all its rollouts) as an oracle; the estimator itself is unchanged GRPO.
Every rule funds only prompts with 0 < V_p < 1, splits B in proportion to its weight by
water-filling under a cap of min(pool, max(nmin, capmult B / P)) rollouts per prompt, and drops
any prompt left with fewer than nmin rollouts:

    uniform_all   1
    inv_v         1 / max(V, eps)
    inv_gap       1 / max(min(V, 1 - V), eps)
    target_k      min(k / max(min(V, 1 - V), eps), pool)    enough for k of the rarer outcome
    neyman        sqrt(V (1 - V))                            Neyman allocation, oracle V
    neyman_grad   sqrt(V (1 - V)) |g_p|                      times the prompt's gradient norm
"""
from __future__ import annotations

import numpy as np

from .targets import block

LADDER = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024])
RULES = ["uniform_all", "inv_v", "inv_gap", "target_k", "neyman", "neyman_grad"]
RULE_BUDGETS = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]


class Pool:
    """A cell's sketch rows, outcomes and per-prompt row ids, as float32 for the matmuls. With
    `first`, only each prompt's first `first` rollouts are used (in a merged breadth cell, whose
    rows are generation-major within a prompt, first=512 selects the first generation)."""

    def __init__(self, cell, width=None, first=None):
        prompt = np.asarray(cell["prompt"])
        per = [np.flatnonzero(prompt == p)[:first] for p in np.unique(prompt)]
        rows = np.concatenate(per)
        self.X = (np.asarray(cell["sketch"][rows], np.float32) if width is None
                  else block(cell, rows, width).astype(np.float32))
        self.c = np.asarray(cell["correct"], np.float64)[rows]
        off = np.cumsum([0] + [len(r) for r in per])
        self.rows = [np.arange(a, b) for a, b in zip(off[:-1], off[1:])]
        self.depth = min(len(r) for r in self.rows)

    def split(self, s):
        """Target gradient and pool rows (P, h) of split s: every prompt's rows shuffled, the first
        half to the target, the rest to the pool."""
        rng = np.random.default_rng(9000 + s)
        tw = np.zeros(len(self.c))
        pool = []
        for r in self.rows:
            j = r.copy()
            rng.shuffle(j)
            h = len(j) // 2
            ca = self.c[j[:h]]
            tw[j[:h]] = (ca - ca.mean()) / h
            pool.append(j[h:])
        tgt = _matvec_t(self.X, tw)
        return tgt, np.stack(pool)


def _matvec_t(X, w, block_rows=1 << 16):
    """w @ X in float64, over row blocks."""
    out = np.zeros(X.shape[1])
    for r0 in range(0, len(X), block_rows):
        out += w[r0:r0 + block_rows] @ X[r0:r0 + block_rows].astype(np.float64)
    return out


def _matvec(X, t, block_rows=1 << 16):
    """X @ t in float64, over row blocks."""
    return np.concatenate([X[r0:r0 + block_rows].astype(np.float64) @ t
                           for r0 in range(0, len(X), block_rows)])


def project(idx, w, Xp, tp, cols=8192):
    """For a batch of designs, idx (M, K) pool-row ids with weights w (M, K): the projection of
    each design gradient on the target (tp = Xp @ target) and its squared norm."""
    M, npool = len(idx), len(Xp)
    dot = np.einsum("mk,mk->m", w, tp[idx])
    if idx.size * 4 >= npool:                     # dense over the whole pool: no row gather
        u, col, width = None, idx, npool
    else:
        u, col = np.unique(idx, return_inverse=True)
        col, width = col.reshape(idx.shape), len(u)
    W = np.zeros(M * width, np.float32)
    np.add.at(W, (np.arange(M)[:, None] * width + col).ravel(), w.ravel().astype(np.float32))
    W = W.reshape(M, width)
    sq = np.zeros(M)
    for c0 in range(0, Xp.shape[1], cols):
        B = Xp[:, c0:c0 + cols] if u is None else Xp[u, c0:c0 + cols]
        A = W @ B
        sq += np.einsum("ij,ij->i", A, A, dtype=np.float64)
    return dot, sq


def _grpo_weights(C):
    """GRPO weights (C - V) / R of drawn groups C (..., R); zero for an all-equal group."""
    V = C.mean(-1, keepdims=True)
    return np.where((V > 0) & (V < 1), (C - V) / C.shape[-1], 0.0)


class Stats:
    """Running sums of cos per cell of a grid, per split."""

    def __init__(self, shape, nsplit):
        self.s1, self.s2, self.n = (np.zeros(shape + (nsplit,)) for _ in range(3))

    def add(self, key, s, cosv):
        self.s1[key + (s,)] += cosv.sum()
        self.s2[key + (s,)] += (cosv ** 2).sum()
        self.n[key + (s,)] += len(cosv)

    def result(self):
        n = self.n.sum(-1)
        Z = self.s1.sum(-1) / np.maximum(n, 1)
        SE = np.sqrt(np.maximum(self.s2.sum(-1) / np.maximum(n, 1) - Z ** 2, 0) / np.maximum(n, 1))
        per_split = self.s1 / np.maximum(self.n, 1)
        return Z, SE, per_split.std(-1) / np.sqrt(self.n.shape[-1]), n


def _designs(state, draw, per, designs, max_draws, rng, stats, key, s):
    """Draw `designs` designs of `per` rollouts each, in batches of at most max_draws rollouts,
    and record their cosines with the target."""
    tgt_norm, _, _, Xp, tp = state
    m = max(1, min(designs, max_draws // max(per, 1)))
    done = 0
    while done < designs:
        k = min(m, designs - done)
        idx, w = draw(rng, k)
        dot, sq = project(idx, w, Xp, tp)
        ok = sq > 0
        stats.add(key, s, dot[ok] / (np.sqrt(sq[ok]) * tgt_norm))
        done += k


def _state(P, s):
    tgt, pool = P.split(s)
    flat = pool.ravel()
    Xp = P.X[flat]
    return np.linalg.norm(tgt), pool, P.c[flat], Xp, _matvec(Xp, tgt)


def surface(cell, nsplit=6, designs=2000, width=None, first=None, prompts=None, rollouts=None,
            seed=0, max_draws=1 << 24):
    """E[cos] of the design gradient with the target over a (prompts x rollouts per prompt) grid."""
    P = Pool(cell, width, first)
    BP = np.array(prompts if prompts is not None else LADDER[LADDER <= len(P.rows)])
    BR = np.array(rollouts if rollouts is not None else LADDER[LADDER <= P.depth // 2])
    stats = Stats((len(BP), len(BR)), nsplit)
    for s in range(nsplit):
        st = _state(P, s)
        pool, cp = st[1], st[2]
        npr, h = pool.shape
        for a, bp in enumerate(BP):
            for b, br in enumerate(BR):
                def draw(rng, k, bp=int(bp), br=int(br)):
                    pr = rng.integers(0, npr, (k, bp))
                    idx = pr[:, :, None] * h + rng.integers(0, h, (k, bp, br), dtype=np.int32)
                    return idx.reshape(k, -1), _grpo_weights(cp[idx]).reshape(k, -1)
                rng = np.random.default_rng((seed, s, int(bp), int(br)))
                _designs(st, draw, int(bp * br), designs, max_draws, rng, stats, (a, b), s)
    Z, SE, SE_split, n = stats.result()
    return {"prompts": BP, "rollouts": BR, "Z": Z, "SE": SE, "SE_split": SE_split, "n": n,
            "n_prompt": len(P.rows), "depth": P.depth, "D": P.X.shape[1]}


def slices(surf, min_points=3):
    """{budget: (rollouts per prompt, E[cos], SE)} for budgets hit exactly by >= min_points grid
    points. The two grids are the same geometric ladder, so many products coincide."""
    acc = {}
    for i, bp in enumerate(surf["prompts"]):
        for j, br in enumerate(surf["rollouts"]):
            if surf["n"][i, j] > 0:
                acc.setdefault(int(bp) * int(br), []).append((int(br), surf["Z"][i, j],
                                                              surf["SE"][i, j]))
    return {b: tuple(np.array(v) for v in zip(*sorted(pts)))
            for b, pts in sorted(acc.items()) if len(pts) >= min_points}


def classify(br, bp, i, BR, BP):
    """Where the best split i of a budget line sits: ('interior', '') or ('edge', reason). An edge
    optimum is censored, the true optimum may lie off the line."""
    if 0 < i < len(br) - 1:
        return "interior", ""
    if i == 0:                                   # fewest rollouts per prompt on the line
        if bp[0] >= BP.max():
            return "edge", "prompt ceiling"
        if br[0] <= BR.min():
            return "edge", "min rollouts per prompt"
        return "edge", "grid spacing (next split not on the grid)"
    if br[-1] >= BR.max():
        return "edge", "rollout ceiling"
    if bp[-1] <= BP.min():
        return "edge", "min prompts"
    return "edge", "grid spacing (next split not on the grid)"


def optima(surf, min_points=3):
    """Per budget: best rollouts per prompt, its prompts, E[cos], SE, position, reason, and the
    range of rollouts per prompt within 2 combined SE of the best."""
    BP, BR = np.asarray(surf["prompts"]), np.asarray(surf["rollouts"])
    out = []
    for B, (br, z, se) in slices(surf, min_points).items():
        i = int(np.argmax(z))
        where, why = classify(br, B // br, i, BR, BP)
        near = np.abs(z - z[i]) <= 2 * np.sqrt(se ** 2 + se[i] ** 2)
        out.append({"budget": B, "rollouts": int(br[i]), "prompts": int(B // br[i]), "E_cos": z[i],
                    "SE": se[i], "position": where, "reason": why, "near_lo": int(br[near].min()),
                    "near_hi": int(br[near].max()), "points": len(br)})
    return out


def allocate(rule, B, V, gnorm, pool, depth, nmin=2, capmult=8.0, k=4.0):
    """Rollouts per prompt (int array) that `rule` spends of a total budget B, with at most `pool`
    per prompt; V is resolved to one rollout in 2 x depth."""
    P = len(V)
    eps = 1.0 / max(2 * depth, 64)
    live = (V > 0) & (V < 1)
    w = {"uniform_all": lambda: np.ones(P),
         "inv_v": lambda: 1 / np.maximum(V, eps),
         "inv_gap": lambda: 1 / np.maximum(np.minimum(V, 1 - V), eps),
         "target_k": lambda: np.minimum(k / np.maximum(np.minimum(V, 1 - V), eps), pool),
         "neyman": lambda: np.sqrt(np.maximum(V * (1 - V), 0)),
         "neyman_grad": lambda: np.sqrt(np.maximum(V * (1 - V), 0)) * gnorm}[rule]()
    w = np.where(live, w, 0.0)
    n = np.zeros(P, np.int64)
    if w.sum() <= 0:
        return n
    cap = min(pool, max(nmin, int(capmult * B / P)))
    active, left = w > 0, B
    for _ in range(40):                          # water-filling: re-spend what the cap frees
        if left <= 0 or not active.any():
            break
        add = np.floor(left * w * active / (w * active).sum()).astype(np.int64)
        add = np.minimum(add, cap - n)
        add[~active] = 0
        if add.sum() == 0:
            break
        n += add
        left -= int(add.sum())
        active &= n < cap
    n[n < nmin] = 0
    return np.minimum(n, pool)


def rules(cell, rules=RULES, budgets=RULE_BUDGETS, nsplit=6, designs=400, width=None, first=None,
          seed=0, max_draws=1 << 24, **alloc_kw):
    """E[cos] with the target per allocation rule and total budget, on the splits of surface()."""
    P = Pool(cell, width, first)
    V = np.array([P.c[r].mean() for r in P.rows])
    gnorm = np.array([np.linalg.norm(_matvec_t(P.X[r], P.c[r] - P.c[r].mean())) / len(r)
                      for r in P.rows])
    stats = Stats((len(rules), len(budgets)), nsplit)
    nalloc = np.zeros((len(rules), len(budgets), len(V)), np.int64)
    for s in range(nsplit):
        st = _state(P, s)
        pool, cp = st[1], st[2]
        h = pool.shape[1]
        for a, rule in enumerate(rules):
            for b, B in enumerate(budgets):
                n = allocate(rule, int(B), V, gnorm, h, P.depth, **alloc_kw)
                nalloc[a, b] = n
                act = np.flatnonzero(n)
                if act.size == 0:
                    continue
                cnt = n[act]
                slot = np.repeat(np.arange(act.size), cnt)            # draw column -> group
                base = np.repeat(act * h, cnt)
                start = np.concatenate([[0], np.cumsum(cnt)[:-1]])

                def draw(rng, k, slot=slot, base=base, start=start, cnt=cnt):
                    idx = base + rng.integers(0, h, (k, len(base)), dtype=np.int32)
                    C = cp[idx]
                    Vd = (np.add.reduceat(C, start, axis=1) / cnt)[:, slot]
                    return idx, np.where((Vd > 0) & (Vd < 1), (C - Vd) / cnt[slot], 0.0)
                rng = np.random.default_rng((seed, s, a, int(B)))
                _designs(st, draw, len(base), designs, max_draws, rng, stats, (a, b), s)
    Z, SE, SE_split, cnt = stats.result()
    return {"rules": list(rules), "budgets": np.array(budgets), "Z": Z, "SE": SE,
            "SE_split": SE_split, "n": cnt, "nalloc": nalloc, "V": V, "gnorm": gnorm}
