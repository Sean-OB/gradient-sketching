"""S1-Q2-F2: per-prompt gradient norms and how they track pass rate.

Norms are relative to the checkpoint's median prompt. Hero (Qwen3-4B step 200): (a) histogram,
(b) norm against pass rate with the median in pass-rate bins of 0.1 and a V(1-V) fitted through the
origin. Grid: panel (b) for every breadth checkpoint, the fit drawn over the observed pass rates.

The plain norm of a finite-pool estimate is biased upward by sampling noise. The check replaces
|g|^2 with the split-half inner product <g_A, g_B> (unbiased) and reports, per checkpoint, the
share of the squared norm that is noise, the rank correlation of the implied success-failure gap
|g| / V(1-V) with |V - 0.5|, and the fitted scale, for both norms.

    python -m figures.s1q2_f2_norms --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis import prompts as Q
from analysis import reliability as R
from figures import _s1 as S
from figures.s1q2_f1_gram_heatmap import gradients
from gradgeom import plot as P


def norms(out, path):
    d = gradients(out, path)
    n = np.linalg.norm(d["g"], axis=1)
    return n / np.median(n), d


def scatter(ax, V, r, full_range):
    ax.scatter(V, r, s=6, color=P.BLUE, alpha=0.5, edgecolor="none")
    cx, cy = Q.binned_median(V, r)
    ax.plot(cx, cy, "-o", color=P.ORANGE, ms=2.8, lw=1.1, mec="white", mew=0.5, label="binned median")
    a, r2 = Q.v1v_fit(V, r)
    vv = np.linspace(0, 1, 201) if full_range else np.linspace(V.min(), V.max(), 201)
    ax.plot(vv, a * vv * (1 - vv), color=P.INK, lw=1.0, ls=(0, (4, 2)), label="scaled V(1−V)")
    return a, r2


def splithalf(out, path):
    """Plain against split-half norms for one checkpoint."""
    r, d = norms(out, path)
    u2 = S.cached(out, "splithalf", lambda c: {"u2": Q.splithalf_sqnorms(c)}, path)["u2"]
    n2 = (d["g"] ** 2).sum(1)
    V, x = d["V"], d["V"] * (1 - d["V"])
    y = np.sqrt(np.clip(u2, 0, None)) / np.median(np.sqrt(n2))
    ext, mid = (V < 0.1) | (V > 0.9), (V > 0.2) & (V < 0.8)
    noise = 1 - np.clip(u2, 0, None) / n2
    med = lambda m: np.median(noise[m]) if m.any() else ""
    return [path.stem, len(V), int((u2 <= 0).sum()), med(ext), med(mid),
            R.spearman(r / x, np.abs(V - 0.5)), R.spearman(y / x, np.abs(V - 0.5)), Q.v1v_fit(V, r)[0],
            Q.v1v_fit(V, y)[0]]


def main():
    a = S.arguments()
    hero = S.hero(a.data, "breadth")
    if hero is not None:
        r, d = norms(a.out, hero)
        V = d["V"]
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.5), layout="constrained")
        P.style(ax, "gradient norm (relative to the median prompt)", "prompts")
        ax.hist(r, bins=np.geomspace(r.min() * 0.95, r.max() * 1.05, 26), color=P.BLUE, alpha=0.85,
                edgecolor="white", linewidth=0.5)
        ax.set_xscale("log")
        ax.axvline(1, color=P.GREY, lw=0.8, ls=":")
        ax.set_title(S.title(hero), loc="left")
        P.style(bx, "pass rate", "gradient norm (relative to median)")
        scatter(bx, V, r, full_range=True)
        bx.set_xlim(0, 1)
        bx.set_ylim(0, r.max() * 1.2)
        bx.legend(loc="upper center", ncol=2)
        x = V * (1 - V)
        P.save(fig, a.out / "s1q2_f2_norms",
               [[hero.stem, int(p), q, v] for p, q, v in zip(d["prompt"], r, V)],
               ["cell", "prompt", "norm_rel_median", "pass_rate"])
        P.table(a.out / "s1q2_f2_norms_stats",
                [[hero.stem, len(V), R.pearson(V, r), R.pearson(x, r), R.spearman(x, r)]],
                ["cell", "prompts", "pearson_pass_rate", "pearson_V(1-V)", "spearman_V(1-V)"])

    grid = S.grid(a.data, "breadth")
    if not grid:
        return
    fig, axes = plt.subplots(len(grid), 2, figsize=(P.WIDTH, 1.8 * len(grid)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    rows, fits, checks, ymax, first = [], [], [], 0, None
    for i, (_, cells) in enumerate(grid):
        for j, (_, path) in enumerate(cells):
            P.style(axes[i, j])
            if path is None:
                continue
            first = first or axes[i, j]
            r, d = norms(a.out, path)
            ymax = max(ymax, r.max())
            fit = scatter(axes[i, j], d["V"], r, full_range=False)
            fits.append([path.stem, len(r), int(d["depth"]), fit[0], fit[1]])
            rows += [[path.stem, int(p), q, v] for p, q, v in zip(d["prompt"], r, d["V"])]
            checks.append(splithalf(a.out, path))
    S.label_grid(axes, grid, "breadth", title_all=True)
    axes[0, 0].set_xlim(0, 1)
    axes[0, 0].set_ylim(0, ymax * 1.05)
    first.legend(loc="upper left")
    fig.supxlabel("pass rate", fontsize=8)
    fig.supylabel("gradient norm (relative to the median prompt)", fontsize=8)
    P.save(fig, a.out / "s1q2_f2_norms_grid", rows, ["cell", "prompt", "norm_rel_median", "pass_rate"])
    P.table(a.out / "s1q2_f2_norms_fit", fits, ["cell", "n_prompts", "depth", "scale_a", "R2"])
    P.table(a.out / "s1q2_f2_norms_splithalf", checks,
            ["cell", "prompts", "splithalf_sqnorm_nonpositive", "noise_share_extreme_V", "noise_share_mid_V",
             "spearman_gap_vs_|V-0.5|_plain", "spearman_gap_vs_|V-0.5|_splithalf", "scale_a_plain",
             "scale_a_splithalf"])


if __name__ == "__main__":
    main()
