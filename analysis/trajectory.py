"""Geometry of an optimizer trajectory, from per-step count-sketches and exact norms.

The sketch is linear, so the sketched displacement after k steps is the sum of the sketched steps
-lr_t upd_t. Each step is rescaled to its exact length lr_t ||upd_t||, so the sketch supplies only
directions. Decoupled weight decay is not in the update stream and is left out.

Besides lr, wd and the exact per-group norms sq_<s>, a trace read here holds

    <s>        (T, F)   a count-sketch of stream s over all parameters at once
    upd_grp    (T, D)   per-group count-sketches of the update, laid out by the manifest
    clip       (T,)     the gradient-norm clipping factor of each step (1 when not clipped)

with streams upd (the Adam step m_hat / sqrt(v_hat)), g (the clipped gradient), g_v
(g / sqrt(v_hat)) and m (the first moment, not bias corrected).
"""
from __future__ import annotations

import numpy as np

from gradgeom import Trace

BETA1 = 0.9


def _cos(a, b):
    """Row-wise cosines; rows with a zero vector are dropped."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ok = (na > 0) & (nb > 0)
    return np.einsum("...i,...i->...", a[ok], b[ok]) / (na[ok] * nb[ok])


def _rescale(S, lengths):
    n = np.linalg.norm(S, axis=-1)
    return S * np.where(n > 0, lengths / np.maximum(n, 1e-300), 0.0)[..., None]


def step_lengths(trace: Trace, groups="all") -> np.ndarray:
    """Exact length lr_t ||upd_t|| of each step."""
    return trace["lr"] * trace.norms("upd", groups)


def steps(trace: Trace) -> np.ndarray:
    """Displacement steps -lr upd from the flat sketch, each rescaled to its exact length."""
    return -_rescale(trace["upd"].astype(np.float64), step_lengths(trace))


def group_steps(trace: Trace) -> np.ndarray:
    """Displacement steps per group, (T, G, d), each rescaled to the group's exact length."""
    m = trace.manifest
    if len(set(m.dims)) != 1:
        raise ValueError("groups have unequal sketch widths")
    S = trace.sketch("upd").reshape(trace.steps, len(m.groups), m.dims[0])
    return -_rescale(S, trace["lr"][:, None] * np.sqrt(trace["sq_upd"]))


def path(S: np.ndarray) -> np.ndarray:
    """Cumulative displacement: P[0] = 0 and P[k] = the sum of the first k steps."""
    return np.concatenate([np.zeros((1,) + S.shape[1:]), np.cumsum(S, axis=0)])


def straight_line_ratio(S: np.ndarray) -> float:
    """Net displacement over the random-walk expectation sqrt(sum ||step||^2).

    1 for uncorrelated steps, sqrt(n) for n equal steps along one line.
    """
    S = S.reshape(len(S), -1)
    return float(np.linalg.norm(S.sum(0)) / np.sqrt((S ** 2).sum()))


def growth_exponent(P: np.ndarray, every: int = 1, first: int | None = None) -> float:
    """Slope of log ||P_t|| against log t: 0.5 for a random walk, 1 for a straight line.

    Fitted at t = every, 2 every, ... up to the end of P, over t >= first
    (default max(5, n // 10) for a path of n steps).
    """
    n = len(P) - 1
    t = np.arange(every, n + 1, every)
    r = np.linalg.norm(P[t], axis=1)
    m = (t >= (max(5, n // 10) if first is None else first)) & (r > 0)
    return float(np.polyfit(np.log(t[m]), np.log(r[m]), 1)[0])


def summary(S: np.ndarray, n: int | None = None) -> dict:
    """Net displacement, arc length, efficiency, growth exponent and straight-line ratio of the
    first n steps."""
    S = S[:n]
    P = path(S)
    arc = np.linalg.norm(S, axis=1).sum()
    disp = float(np.linalg.norm(P[-1]))
    return {"steps": len(S), "disp": disp, "arc": float(arc), "efficiency": disp / arc,
            "alpha": growth_exponent(P), "straight_line": straight_line_ratio(S)}


def window_cosines(X: np.ndarray, L: int) -> np.ndarray:
    """Cosines between the sums of two adjacent disjoint windows of L rows, for windows starting
    every max(1, L // 2) rows."""
    C = path(X)
    s = np.arange(0, len(X) - 2 * L + 1, max(1, L // 2))
    return _cos(C[s + L] - C[s], C[s + 2 * L] - C[s + L])


def persistence(X: np.ndarray, lengths=(1, 4, 16, 64, 256), skip: int = 320) -> dict:
    """Mean cosine between adjacent disjoint windows of L steps, after dropping `skip` steps.

    X is a per-step sketch, e.g. trace["g"]. A direction that survives averaging over L
    steps gives a positive value; uncorrelated steps give 0.
    """
    X = X[skip:].astype(np.float64)
    return {L: float(window_cosines(X, L).mean()) if 2 * L <= len(X) else np.nan
            for L in lengths}


def alignment(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Cosine of each step's displacement direction -x_t with the unit vector u.

    The optimizer displaces by -lr upd and descends along -g, so this is positive for a step
    that moves toward u.
    """
    X = X.astype(np.float64)
    return -(X @ u) / np.maximum(np.linalg.norm(X, axis=1), 1e-30)


def final_axis(P: np.ndarray) -> np.ndarray:
    return P[-1] / np.linalg.norm(P[-1])


def profile(P: np.ndarray, a: int = 0, b: int | None = None) -> np.ndarray:
    """Progress along a segment's own final axis, p(s) = <P_s - P_a, v> / <P_b - P_a, v> for
    s = a..b, with v the direction of P_b - P_a.

    Anchored at the start of training, a = 0. A random walk, with or without a constant drift,
    gives p(s) = (s - a) / (b - a) in expectation.
    """
    b = len(P) - 1 if b is None else b
    Q = P[a:b + 1] - P[a]
    v = final_axis(Q)
    return (Q @ v) / (Q[-1] @ v)


def profile_area(p: np.ndarray) -> float:
    """Area under p minus 1/2. Positive when progress along the final axis is front-loaded,
    negative when it is back-loaded. Equal to 1/2 minus the progress-weighted mean time."""
    return float((1.0 / (len(p) - 1) * (p[1:] + p[:-1]) / 2.0).sum() - 0.5)


def axis_contributions(S: np.ndarray, v: np.ndarray, pieces: int = 4) -> list[float]:
    """Mean per-step progress <step, v> in each of `pieces` equal stretches of the run."""
    c, n = S @ v, len(S)
    return [float(c[i * n // pieces:(i + 1) * n // pieces].mean()) for i in range(pieces)]


def momentum_persistence(trace: Trace, groups="all", skip: int = 320,
                         stop: int | None = None) -> np.ndarray:
    """rho_t = ||upd_t||^2 / ||g_v_t||^2 per step, from the exact norms, for steps skip..stop.

    upd and g_v share one preconditioner and differ only by m_hat against g. A gradient that is
    white noise over the momentum window gives (1 - b1) / (1 + b1); a constant one gives 1.
    """
    return (trace.norms("upd", groups)[skip:stop] ** 2
            / trace.norms("g_v", groups)[skip:stop] ** 2)


def white_noise_rho(beta1: float = BETA1) -> float:
    return (1 - beta1) / (1 + beta1)


def batch_means(trace: Trace, stream: str, unclip: bool = False) -> np.ndarray:
    """Mean sketch of a stream over each rollout batch, optionally undoing gradient clipping."""
    k = trace.manifest.info["steps_per_batch"]
    X = trace[stream].astype(np.float64)
    if unclip:                                    # clipping is a per-step scalar: undo it
        c = trace["clip"]
        X = X / np.where(c > 0, c, 1.0)[:, None]
    n = len(X) // k
    return X[:n * k].reshape(n, k, -1).mean(1)


def noise_scale(trace: Trace, stream: str = "g", lengths=(8, 16, 32, 64),
                skip: int = 20) -> dict | None:
    """Gradient noise scale B_simple = tr(Sigma) / |G|^2 (McCandlish et al. 2018), in prompts.

    Each rollout batch is split into disjoint minibatches, one per optimizer step, so the mean
    gradient over a batch is a full-batch gradient. For iid batches of B prompts, the cosine
    between the means of two adjacent windows of L batches is 1 / (1 + B_simple / (L B)): 1/cos
    is linear in 1/L with slope B_simple / B and intercept 1, and the fit tests the model.
    Windows with a non-positive mean cosine are left out; the first `skip` batches are dropped.
    """
    info = trace.manifest.info
    B = info["prompts_per_step"] * info["steps_per_batch"]
    G = batch_means(trace, stream, unclip=stream == "g")[skip:]
    pts = [(L, window_cosines(G, L).mean()) for L in lengths if 2 * L <= len(G)]
    pts = [(L, c) for L, c in pts if c > 0]
    if len(pts) < 2:
        return None
    x = np.array([1.0 / L for L, _ in pts])
    y = np.array([1.0 / c for _, c in pts])
    slope, icept = np.polyfit(x, y, 1)
    r2 = 1 - ((y - (slope * x + icept)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30)
    return {"b_simple": float(slope * B), "intercept": float(icept), "r2": float(r2),
            "per_L": {L: float(B * L * (1 / c - 1)) for L, c in pts}}


def held_out_alignment(trace: Trace, pair=("g", "m"), windows=(8, 16, 32), skip: int = 20,
                       gap: int = 2) -> dict:
    """How well three candidate directions predict the mean gradient of a later, disjoint window.

    Per rollout batch t (batch means of each stream), the reference is the mean of pair[0] over
    batches t + gap .. t + gap + W - 1. Candidates: the batch's own pair[0], the optimizer's
    averaged stream pair[1] (m for raw space, upd for Adam space, with pair[0] = g_v), and the
    trailing mean of pair[0] over batches t - W + 1 .. t (at least 4 of them).
    """
    G = batch_means(trace, pair[0], unclip=False)[skip:]
    M = batch_means(trace, pair[1], unclip=False)[skip:]
    C = path(G)
    out = {}
    for W in windows:
        t = np.arange(0, len(G) - W - gap)
        ref = C[t + gap + W] - C[t + gap]
        lo = np.maximum(0, t - W + 1)
        ok = t - lo >= 3
        out[W] = {"single": float(_cos(G[t], ref).mean()), "averaged": float(_cos(M[t], ref).mean()),
                  "trailing": float(_cos((C[t + 1] - C[lo])[ok], ref[ok]).mean())}
    return out


def part(group: str) -> str:
    """attn, mlp or norm for a block's groups; the group's own name otherwise (embed, lm_head,
    and final_norm)."""
    return group.split(".")[1] if group.startswith("layer_") else group


PARTS = {"attn": ("attn",), "mlp": ("mlp",), "body": ("attn", "mlp"), "embed": ("embed",),
         "lm_head": ("lm_head",), "all": None}


def components(trace: Trace, n: int | None = None, parts=PARTS) -> dict:
    """Per part, over the first n steps: the straight-line ratio of its pooled displacement, and
    its shares of the parameters, of the update energy sum ||lr upd||^2 and of the squared net
    displacement (sum over groups of ||displacement_g||^2).

    Every group's step is rescaled to its own exact length, so the per-group sketches supply only
    directions. A part pools its groups' coordinates.
    """
    m = trace.manifest
    V = group_steps(trace)[:n]
    D2 = (V.sum(0) ** 2).sum(1)
    E = ((trace["lr"][:, None] * np.sqrt(trace["sq_upd"]))[:n] ** 2).sum(0)
    params = np.array(m.params, dtype=np.float64)
    names = [part(g) for g in m.groups]
    out = {}
    for p, members in parts.items():
        js = [j for j, q in enumerate(names) if members is None or q in members]
        if not js:
            continue
        out[p] = {"straight_line": float(np.sqrt(D2[js].sum() / E[js].sum())),
                  "disp": float(np.sqrt(D2[js].sum())), "groups": len(js),
                  "param_share": float(params[js].sum() / params.sum()),
                  "update_share": float(E[js].sum() / E.sum()),
                  "disp_share": float(D2[js].sum() / D2.sum())}
    return out
