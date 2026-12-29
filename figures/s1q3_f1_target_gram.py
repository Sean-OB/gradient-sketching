"""S1-Q3-F1: cosine between the aggregate gradients of objectives that weight prompts differently,
on the hero cell, and the same on every breadth cell (appendix grid).

    python -m figures.s1q3_f1_target_gram --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from analysis import targets as T
from gradgeom import load_cell
from gradgeom.plot import DIVERGING, INK, RAMP, WIDTH, save

HERO = "qwen3-4b_step200_breadth"
CELLS = ["qwen3-0.6b_base_breadth", "qwen3-0.6b_step200_breadth", "qwen3-1.7b_base_breadth",
         "qwen3-1.7b_step200_breadth", "qwen3-4b_base_breadth", "qwen3-4b_step200_breadth",
         "llama-3.1-8b-instruct_base_breadth", "llama-3.1-8b-instruct_step90_breadth"]
DIAGONAL = "#d6d5d0"


def results(data, name, out):
    """analysis.targets.build of one cell (None if absent), cached in <out>/cache."""
    path = Path(data, "cells", f"{name}.npz")
    if not path.exists():
        return None
    st = path.stat()
    cache = Path(out, "cache", f"targets_{name}_{st.st_size}_{int(st.st_mtime)}.npz")
    if cache.exists():
        with np.load(cache) as z:
            r = {k: z[k] for k in z.files}
        r["names"] = [str(n) for n in r["names"]]
        r["title"] = str(r["title"])
        return r
    cell = load_cell(path)
    r = T.build(cell)
    r["title"] = f"{cell.manifest.info['model']}, {cell.manifest.info['stage']}"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k: np.asarray(v) for k, v in r.items()})
    return r


def colours(G):
    """Sequential blue on [0, 1] when no off-diagonal entry is negative, else diverging."""
    off = G[np.triu_indices(len(G), 1)]
    if off.min() >= 0:
        return LinearSegmentedColormap.from_list("seq", ["#f4f8fd"] + RAMP), 0.0, 1.0
    return LinearSegmentedColormap.from_list("div", list(DIVERGING)), -1.0, 1.0


def draw(ax, G, labels, cmap, vmin, vmax, fs_tick=8, fs_cell=7.5, xlabels=True, ylabels=True):
    """Upper triangle of a target Gram, the same targets on both axes; diagonal grayed out."""
    n = len(labels)
    im = ax.imshow(np.where(np.triu(np.ones((n, n), bool), 1), G, np.nan), cmap=cmap, vmin=vmin,
                   vmax=vmax)
    for i in range(n):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor=DIAGONAL, edgecolor="none"))
        for j in range(i + 1, n):
            dark = (G[i, j] - vmin) / (vmax - vmin) > 0.6 if vmin >= 0 else abs(G[i, j]) > 0.6
            ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=fs_cell,
                    color="white" if dark else INK)
    ax.set_xticks(range(n), labels if xlabels else [], rotation=90, fontsize=fs_tick)
    ax.set_yticks(range(n), labels if ylabels else [], fontsize=fs_tick)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def hero_figure(r, names, path, size):
    G = T.select(r, names)
    labels = [T.label(n) for n in names]
    cmap, vmin, vmax = colours(G)
    fig, ax = plt.subplots(figsize=size)
    im = draw(ax, G, labels, cmap, vmin, vmax)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("cosine between target gradients")
    cb.outline.set_visible(False)
    ax.set_title(r["title"], loc="left")
    save(fig, path, [[labels[i], labels[j], G[i, j]] for i in range(len(names))
                     for j in range(len(names))], ["target_a", "target_b", "cosine"])


def grid_figure(res, names, path, height):
    cells = [c for c in CELLS if res.get(c) is not None]
    if len(cells) < 2:
        return
    mats = {c: T.select(res[c], names) for c in cells}
    cmap, vmin, vmax = colours(np.min(np.stack(list(mats.values())), 0))
    labels = [T.label(n) for n in names]
    nrow = (len(cells) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(WIDTH, height * nrow / 4), squeeze=False,
                             layout="constrained")
    rows = []
    for k, (ax, c) in enumerate(zip(axes.ravel(), cells)):
        im = draw(ax, mats[c], labels, cmap, vmin, vmax, fs_tick=6.5, fs_cell=5.5,
                  xlabels=k >= 2 * (nrow - 1), ylabels=k % 2 == 0)
        ax.set_title(res[c]["title"], loc="left")
        G = mats[c]
        rows += [[c, labels[i], labels[j], G[i, j]] for i in range(len(names))
                 for j in range(i + 1, len(names))]
    for ax in axes.ravel()[len(cells):]:
        ax.axis("off")
    cb = fig.colorbar(im, ax=axes, shrink=0.35, aspect=30)
    cb.set_label("cosine between target gradients")
    cb.outline.set_visible(False)
    save(fig, path, rows, ["cell", "target_a", "target_b", "cosine"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    hero_figure(res[HERO], T.PROMPT_WEIGHTING, out / "s1q3_f1_target_gram",
                (WIDTH * 0.78, WIDTH * 0.66))
    grid_figure(res, T.PROMPT_WEIGHTING, out / "s1q3_f1_grid", 9.0)


if __name__ == "__main__":
    main()
