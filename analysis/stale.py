"""One step of staleness (appendix QA): recovering the on-policy gradient from stale rollouts.

Two cells of the same prompts. `on`: trajectories sampled by checkpoint t+1, scored at t+1.
`stale`: trajectories sampled by checkpoint t, scored with the parameters of t+1. Per replicate:

    target     GRPO gradient of a random half of each prompt's on-policy rollouts (token IS stream)
    on-policy  b rollouts from the other half: the same estimator with no staleness
    stale      b rollouts of the stale cell under a correction rule

Rules, each a stream of the stale cell and a per-rollout weight. r = exp(logp_policy - logp_prev) is
the clean sequence ratio (training stack at t+1 over training stack at t), r_s = exp(logp_policy -
logp_sample) the ratio a trainer forms against the sampler's log-probabilities, L the length:

    none            sketch_raw   1
    token_is        sketch       1       token-level IS, applied inside the per-token sum
    token_is_trunc  sketch_tis   1       the same, each token ratio truncated at tis_clip
    seq_is          sketch_raw   r
    seq_is_sampler  sketch_raw   r_s
    seq_ppo         sketch_raw   r, zeroed where PPO clips (eps 0.2)
    gspo            sketch_raw   r^(1/L)
    gspo_clip       sketch_raw   r^(1/L), zeroed where it clips (eps 3e-4)

PPO zeroes a rollout only on the side that would leave the trust region: ratio > 1 + eps on a
success, ratio < 1 - eps on a failure. With binary rewards the advantage's sign is the outcome's,
so these masks are per-rollout constants, independent of which subset a rollout lands in.

Every arm is Dr. GRPO on the drawn subset: w_i (c_i - V) / b, V the subset's (unweighted) pass rate.
Only token-level rules need their own stream, because the sketch sums over tokens; sequence-level
rules are scalars per rollout. Each arm also gets a self split-half (two disjoint b-subsets of its
own pool), which measures its precision without reference to the target.
"""
from __future__ import annotations

import numpy as np

ON, ON_RAW = "on_policy", "on_policy_raw"
RULES = ["none", "token_is", "token_is_trunc", "seq_is", "seq_is_sampler", "seq_ppo", "gspo",
         "gspo_clip"]
LABEL = {ON: "on-policy", ON_RAW: "on-policy, unweighted", "none": "no correction",
         "token_is": "token IS", "token_is_trunc": "token IS, truncated at 2",
         "seq_is": "sequence IS", "seq_is_sampler": "sequence IS, sampler ratio",
         "seq_ppo": "sequence PPO, clip 0.2", "gspo": "GSPO",
         "gspo_clip": "GSPO, clip 3×10⁻⁴"}


def budget_grid(half, n=14):
    return np.unique(np.round(np.geomspace(2, half, n)).astype(int))


def rule_weights(stale, eps_ppo=0.2, eps_gspo=3e-4):
    """{rule: (stream, per-rollout weight)} over the rows of the stale cell."""
    c = np.asarray(stale["correct"], bool)
    r = np.exp(stale["logp_policy"] - stale["logp_prev"])
    r_s = np.exp(stale["logp_policy"] - stale["logp_sample"])
    g = np.exp((stale["logp_policy"] - stale["logp_prev"]) / stale["length"])

    def keep(ratio, eps):
        return ~(((ratio > 1 + eps) & c) | ((ratio < 1 - eps) & ~c))

    one = np.ones(len(c))
    return {"none": ("sketch_raw", one), "token_is": ("sketch", one),
            "token_is_trunc": ("sketch_tis", one), "seq_is": ("sketch_raw", r),
            "seq_is_sampler": ("sketch_raw", r_s), "seq_ppo": ("sketch_raw", r * keep(r, eps_ppo)),
            "gspo": ("sketch_raw", g), "gspo_clip": ("sketch_raw", g * keep(g, eps_gspo))}


def usable_prompts(on, stale):
    """Prompt ids present in both cells with both outcomes in both, in id order."""
    out = []
    for p in np.intersect1d(np.unique(on["prompt"]), np.unique(stale["prompt"])):
        v1 = on["correct"][on["prompt"] == p].mean()
        v0 = stale["correct"][stale["prompt"] == p].mean()
        if 0 < v1 < 1 and 0 < v0 < 1:
            out.append(int(p))
    return out


def _grpo(sel, c, w, grid, first, n):
    """Weights (ndraw, nb, n) of the GRPO estimate on the b-subset of each draw's permutation:
    sel[d, :b] if first else sel[d, b:2b] (all zero when the pool is too small)."""
    ndraw, pool = sel.shape
    M = np.zeros((ndraw, len(grid), n))
    for j, b in enumerate(grid):
        lo = 0 if first else b
        if lo + b <= pool:
            np.put_along_axis(M[:, j], sel[:, lo:lo + b], 1.0, axis=1)
    V = (M * c).sum(-1, keepdims=True) / grid[None, :, None]
    return M * w * (c - V) / grid[None, :, None]


def run(on, stale, ndraw=128, seed=0, drop=(), eps_ppo=0.2, eps_gspo=3e-4, half=None):
    """Monte-Carlo over `ndraw` replicates. Returns, per arm, (ndraw, budgets) arrays of the cosine
    with the target (`cos`, a zero estimate counts as 0), the arm's own split-half cosine
    (`self`, NaN where undefined) and its gradient norm (`norm`)."""
    rng = np.random.default_rng(seed)
    prompts = [p for i, p in enumerate(usable_prompts(on, stale)) if i not in set(drop)]
    W = rule_weights(stale, eps_ppo, eps_gspo)
    arms = [a for a in RULES if W[a][0] in stale.a] + [ON] + ([ON_RAW] if "sketch_raw" in on.a
                                                              else [])
    half = half or min(np.bincount(on["prompt"])[prompts]) // 2
    grid = budget_grid(half)
    nb = len(grid)
    acc = {a: 0.0 for a in arms}
    acc_b = dict(acc)
    tgt = 0.0
    for p in prompts:
        i1, i0 = np.flatnonzero(on["prompt"] == p), np.flatnonzero(stale["prompt"] == p)
        c1, c0 = on["correct"][i1].astype(float), stale["correct"][i0].astype(float)
        P1 = np.stack([rng.permutation(len(i1)) for _ in range(ndraw)])
        P0 = np.stack([rng.permutation(len(i0)) for _ in range(ndraw)])
        Mt = np.zeros((ndraw, len(i1)))
        np.put_along_axis(Mt, P1[:, :half], 1.0, axis=1)
        Mt = Mt * (c1 - (Mt * c1).sum(1, keepdims=True) / half) / half
        tgt = tgt + (Mt @ np.asarray(on["sketch"][i1], np.float64)).astype(np.float32)
        for a in arms:
            if a in (ON, ON_RAW):
                sel, c, w = P1[:, half:], c1, np.ones(len(i1))
                Phi = np.asarray(on["sketch" if a == ON else "sketch_raw"][i1], np.float64)
            else:
                stream, wa = W[a]
                sel, c, w = P0, c0, wa[i0]
                Phi = np.asarray(stale[stream][i0], np.float64)
            n = len(c)
            # the main estimate is also the first half of the arm's own split-half
            for store, first in ((acc, True), (acc_b, False)):
                A = _grpo(sel, c, w, grid, first, n).reshape(-1, n) @ Phi
                store[a] = store[a] + A.astype(np.float32)
    tn = np.linalg.norm(tgt, axis=1)
    out = {"grid": grid, "arms": arms, "n_prompts": len(prompts), "tnorm": tn,
           "cos": {}, "self": {}, "norm": {}}
    for a in arms:
        A = acc[a].reshape(ndraw, nb, -1)
        B = acc_b[a].reshape(ndraw, nb, -1)
        na, nb_ = np.linalg.norm(A, axis=2), np.linalg.norm(B, axis=2)
        num = np.einsum("dbi,di->db", A, tgt)
        out["cos"][a] = np.where((na > 0) & (tn[:, None] > 0),
                                 num / np.maximum(na * tn[:, None], 1e-30), 0.0)
        good = (na > 0) & (nb_ > 0)
        out["self"][a] = np.where(good, np.einsum("dbi,dbi->db", A, B)
                                  / np.maximum(na * nb_, 1e-30), np.nan)
        out["norm"][a] = na
    return out


def curve(res, arm):
    """Mean cosine with the target per budget, and its Monte-Carlo SE."""
    A = res["cos"][arm]
    return A.mean(0), A.std(0, ddof=1) / np.sqrt(len(A))


def clipped_mass(res, reference="none", pairs=(("token_is_trunc", "token_is"),
                                               ("seq_ppo", "seq_is"), ("gspo_clip", "gspo")),
                 rules=("token_is", "token_is_trunc", "seq_is", "seq_ppo", "gspo", "gspo_clip")):
    """At the largest budget: each rule's norm relative to no correction (reweighting and clipping
    together), and the fraction of norm the clip alone removes relative to its unclipped
    counterpart. Rows (kind, rule, mean over replicates, SE)."""
    nrm = {a: v[:, -1] for a, v in res["norm"].items()}
    rows = []
    for r in rules:
        q = nrm[r] / np.maximum(nrm[reference], 1e-30)
        rows.append(("relative to no correction", r, q.mean(), q.std(ddof=1) / np.sqrt(len(q))))
    for clipped, unclipped in pairs:
        q = 1 - nrm[clipped] / np.maximum(nrm[unclipped], 1e-30)
        rows.append(("removed by the clip", clipped, q.mean(), q.std(ddof=1) / np.sqrt(len(q))))
    return rows


def crossover(grid, d):
    """Budget of the last + to - sign change of d, log-linear interpolation; NaN if none."""
    k = [i for i in range(1, len(d)) if d[i - 1] > 0 >= d[i]]
    if not k:
        return np.nan
    i = k[-1]
    t = d[i - 1] / (d[i - 1] - d[i])
    return float(np.exp(np.log(grid[i - 1]) + t * (np.log(grid[i]) - np.log(grid[i - 1]))))


def lead(res, arm="none"):
    """Mean cosine of `arm` minus that of on-policy, per budget."""
    return res["cos"][arm].mean(0) - res["cos"][ON].mean(0)


def decompose(res, arm, b_prec=256, rho_min=0.25):
    """(precision, asymptotic alignment) of an arm. cos(arm, target) = rho_arm(b) rho_target
    alignment, with rho_arm(b) = sqrt(own split-half cosine) and rho_target = sqrt(on-policy
    cosine at the largest budget), where both sides are half-pool on-policy estimates. The
    alignment is averaged over budgets with rho_arm >= rho_min; precision is rho_arm at b_prec."""
    g = res["grid"].astype(float)
    S = res["self"][arm]
    n = np.isfinite(S).sum(0)
    rho = np.sqrt(np.clip(np.where(n > 0, np.nansum(S, 0) / np.maximum(n, 1), np.nan), 0, None))
    c = res["cos"][arm].mean(0)
    rho_t = np.sqrt(res["cos"][ON].mean(0)[-1])
    ok = np.isfinite(rho) & (rho >= rho_min)
    align = float(np.mean(c[ok] / (rho[ok] * rho_t))) if ok.any() else np.nan
    fin = np.isfinite(rho)
    return float(np.interp(np.log(b_prec), np.log(g[fin]), rho[fin])), align


def jackknife(values):
    """Leave-one-out standard error from the statistic of each fold."""
    t = np.asarray(values, float)
    n = len(t)
    return np.sqrt((n - 1) / n * ((t - t.mean(0)) ** 2).sum(0))
