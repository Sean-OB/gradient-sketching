"""S1-Q1-F2: distribution over prompts of the reliability at every other power-of-two budget
(256 draws per prompt), medians joined, for the hero checkpoint and every depth checkpoint; both
conventions (`_uncond`: a degenerate half counts as 0).

    python -m figures.s1q1_f2_violins --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis import reliability as R
from figures import _s1 as S
from figures.s1q1_f1_reliability_curves import CONVENTIONS, YLABEL
from gradgeom.plot import BLUE, GREY, WIDTH, save, style

HEADER = ["cell", "rollouts", "median", "pct25", "pct75", "n_prompts"]


def reliability_pow2(out, path):
    return S.cached(out, "reliability_pow2", lambda c: R.curves(c, grid="pow2", draws=256), path)


def draw(ax, d):
    g = d["grid"]
    keep = list(range(0, len(g), 2))
    if keep[-1] != len(g) - 1:
        keep.append(len(g) - 1)
    data = [d["A"][:, j][np.isfinite(d["A"][:, j])] for j in keep]
    pos = np.arange(len(keep))
    vp = ax.violinplot(data, positions=pos, widths=0.78, showextrema=False)
    for b in vp["bodies"]:
        b.set_facecolor(BLUE)
        b.set_alpha(0.3)
        b.set_edgecolor("none")
    ax.plot(pos, [np.median(v) for v in data], "-o", color=BLUE, ms=3, mec="white", mew=0.5)
    ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
    ax.set_xticks(pos, [str(g[j]) for j in keep])
    ax.set_ylim(-0.05, 1)
    return [[int(g[j]), np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v)]
            for j, v in zip(keep, data)]


def main():
    a = S.arguments()
    for which, suf in CONVENTIONS:
        path = S.hero(a.data, "depth")
        if path is not None:
            fig, ax = plt.subplots(figsize=(4.6, 2.6))
            rows = draw(ax, R.estimand(reliability_pow2(a.out, path), which))
            style(ax, "rollouts per prompt", YLABEL)
            ax.set_title(S.title(path), loc="left")
            save(fig, a.out / f"s1q1_f2_violins{suf}", [[path.stem] + r for r in rows], HEADER)

        rows = S.grid(a.data, "depth")
        fig, axes = plt.subplots(len(rows), 3, figsize=(WIDTH, 1.85 * len(rows)), sharex=True,
                                 sharey=True, squeeze=False, layout="constrained")
        table = []
        for r, (_, cells) in enumerate(rows):
            for j, (_, p) in enumerate(cells):
                style(axes[r, j])
                if p is not None:
                    d = R.estimand(reliability_pow2(a.out, p), which)
                    table += [[p.stem] + x for x in draw(axes[r, j], d)]
        S.label_grid(axes, rows, "depth")
        fig.supxlabel("rollouts per prompt", fontsize=8)
        fig.supylabel(YLABEL, fontsize=8)
        save(fig, a.out / f"s1q1_f2_violins{suf}_grid", table, HEADER)


if __name__ == "__main__":
    main()
