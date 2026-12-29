"""S1-Q1-F1: per-prompt reliability E[cos] against rollouts per prompt, median and percentile bands
over prompts, for the hero checkpoint and every depth checkpoint. Written for both conventions:
conditioned on non-degenerate halves (primary) and `_uncond` (a degenerate half counts as 0).

    python -m figures.s1q1_f1_reliability_curves --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from analysis import reliability as R
from figures import _s1 as S
from gradgeom.plot import BLUE, GREY, WIDTH, save, style

YLABEL = "E[cos] with held-out estimate"
CONVENTIONS = (("a_cond", ""), ("a_uncond", "_uncond"))
HEADER = ["cell", "rollouts", "median", "pct25", "pct75", "pct10", "pct90"]


def reliability(out, path):
    """Curves on the geometric budget grid, 1,024 nested draws per prompt."""
    return S.cached(out, "reliability", R.curves, path)


def draw(ax, d):
    g, A = d["grid"], d["A"]
    q = {p: np.nanpercentile(A, p, 0) for p in (10, 25, 50, 75, 90)}
    ax.fill_between(g, q[10], q[90], color=BLUE, alpha=0.12, lw=0)
    ax.fill_between(g, q[25], q[75], color=BLUE, alpha=0.25, lw=0)
    ax.plot(g, q[50], "-o", color=BLUE, ms=2.5, mec="white", mew=0.5)
    ax.axhline(0.5, color=GREY, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(g[0], g[-1])
    ax.set_ylim(0, 1)
    return [[int(b)] + [q[p][j] for p in (50, 25, 75, 10, 90)] for j, b in enumerate(g)]


def hero(a, which, suf):
    path = S.hero(a.data, "depth")
    if path is None:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    rows = draw(ax, R.estimand(reliability(a.out, path), which))
    style(ax, "rollouts per prompt", YLABEL)
    ax.set_title(S.title(path), loc="left")
    ax.legend(handles=[plt.Line2D([], [], color=BLUE, marker="o", ms=3, label="median over prompts"),
                       Patch(color=BLUE, alpha=0.25, label="25th-75th percentile"),
                       Patch(color=BLUE, alpha=0.12, label="10th-90th percentile")], loc="upper left")
    save(fig, a.out / f"s1q1_f1_reliability_curves{suf}", [[path.stem] + r for r in rows], HEADER)


def grid(a, which, suf):
    rows = S.grid(a.data, "depth")
    fig, axes = plt.subplots(len(rows), 3, figsize=(WIDTH, 1.45 * len(rows) + 0.4), sharex=True,
                             sharey=True, squeeze=False, layout="constrained")
    table = []
    for r, (_, cells) in enumerate(rows):
        for j, (_, path) in enumerate(cells):
            style(axes[r, j])
            if path is not None:
                d = R.estimand(reliability(a.out, path), which)
                table += [[path.stem] + x for x in draw(axes[r, j], d)]
                axes[r, j].set_yticks([0, 0.5, 1])
    S.label_grid(axes, rows, "depth")
    fig.supxlabel("rollouts per prompt", fontsize=8)
    fig.supylabel(YLABEL, fontsize=8)
    save(fig, a.out / f"s1q1_f1_reliability_curves{suf}_grid", table, HEADER)


def main():
    a = S.arguments()
    for which, suf in CONVENTIONS:
        hero(a, which, suf)
        grid(a, which, suf)


if __name__ == "__main__":
    main()
