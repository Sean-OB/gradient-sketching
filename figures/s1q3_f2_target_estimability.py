"""S1-Q3-F2: how well each target objective can be estimated at all -- the split-half cosine of its
aggregate gradient, beside the aggregate's norm; hero cell and appendix grid.

    python -m figures.s1q3_f2_target_estimability --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import targets as T
from figures.s1q3_f1_target_gram import CELLS, HERO, results
from gradgeom.plot import BLUE, WIDTH, save, style

NAMES = [n for n in T.NAMES if n not in T.DUPLICATES]


def pick(r):
    i = [r["names"].index(n) for n in NAMES]
    return r["reliability"][i], r["norms"][i]


def hero_figure(r, path):
    rel, nz = pick(r)
    order = np.argsort(-rel)
    y = np.arange(len(order))[::-1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.0, 2.7), sharey=True,
                                 gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.12})
    style(ax, "split-half cosine of the aggregate")
    ax.barh(y, rel[order], 0.66, color=BLUE, zorder=3)
    ax.set_yticks(y, [T.label(NAMES[i]) for i in order], fontsize=6)
    ax.set_xlim(min(0.0, rel.min() * 1.1), 1.0)
    style(bx, "aggregate norm / largest")
    bx.plot(nz[order] / nz.max(), y, "o", ms=3.4, color=BLUE, mec="white", mew=0.5, zorder=5)
    bx.set_xlim(0, 1.05)
    for a in (ax, bx):
        a.tick_params(axis="y", length=0)
        a.grid(False, axis="y")
    ax.set_title(r["title"], loc="left")
    save(fig, path, [[T.label(n), rel[i], nz[i]] for i, n in enumerate(NAMES)],
         ["target", "split_half_cosine", "aggregate_norm"])


def grid_figure(res, path):
    cells = [c for c in CELLS if res.get(c) is not None]
    if len(cells) < 2:
        return
    nrow = (len(cells) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(WIDTH, 2.15 * nrow), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    rows = []
    y = np.arange(len(NAMES))[::-1]
    for ax, c in zip(axes.ravel(), cells):
        rel, nz = pick(res[c])
        style(ax)
        ax.barh(y, rel, 0.66, color=BLUE, zorder=3)
        ax.set_yticks(y, [T.label(n) for n in NAMES], fontsize=6.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(False, axis="y")
        ax.set_title(res[c]["title"], loc="left")
        g = nz[NAMES.index("grpo")]
        rows += [[c, T.label(n), rel[i], nz[i] / g] for i, n in enumerate(NAMES)]
    for ax in axes.ravel()[len(cells):]:
        ax.axis("off")
    axes[0, 0].set_xlim(0, 1)
    fig.supxlabel("split-half cosine of the aggregate gradient", fontsize=8)
    save(fig, path, rows, ["cell", "target", "split_half_cosine", "norm_relative_to_grpo"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    hero_figure(res[HERO], out / "s1q3_f2_target_estimability")
    grid_figure(res, out / "s1q3_f2_grid")


if __name__ == "__main__":
    main()
