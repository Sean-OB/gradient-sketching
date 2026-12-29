"""S1-Q2-F1: cosine Gram of the per-prompt GRPO gradients, prompts with both outcomes only.

Hero (Qwen3-4B base and step 200): ordered by pass rate with the pass rate drawn above, and ordered
along the Fiedler vector (`_spectral`); symmetric colour scale at the 99th percentile of |cos|,
diagonal masked. Grid: every breadth checkpoint on one shared scale, and `_perpanel` with each
panel on its own. Off-diagonal statistics per panel go to CSV.

    python -m figures.s1q2_f1_gram_heatmap --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

from analysis import prompts as Q
from figures import _s1 as S
from gradgeom import plot as P

CMAP = LinearSegmentedColormap.from_list("diverging", list(P.DIVERGING)).with_extremes(bad="white")
HEADER = ["cell", "n_prompts", "depth", "mean_offdiag", "median_offdiag", "sd_offdiag",
          "frac_positive", "sketch_noise_floor", "colour_limit", "sketch_width"]


def gradients(out, path):
    return S.cached(out, "gradients", Q.prompt_gradients, path)


def heatmap(ax, C, order, vmax, V=None):
    M = C[np.ix_(order, order)].copy()
    np.fill_diagonal(M, np.nan)
    im = ax.imshow(M, cmap=CMAP, vmin=-vmax, vmax=vmax, interpolation="nearest", origin="lower")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    div, sx = make_axes_locatable(ax), None
    if V is not None:
        sx = div.append_axes("top", size="10%", pad=0.04, sharex=ax)
        Vo = V[order]
        sx.fill_between(np.arange(len(Vo)), 0, Vo, color=P.BLUE, alpha=0.35, lw=0)
        sx.plot(np.arange(len(Vo)), Vo, color=P.BLUE, lw=0.8)
        sx.set_ylim(0, 1)
        sx.set_yticks([0, 1])
        sx.set_ylabel("pass\nrate", rotation=0, ha="right", va="center", fontsize=6)
        sx.tick_params(labelsize=5.5, bottom=False, labelbottom=False)
        for s in ("top", "right", "bottom"):
            sx.spines[s].set_visible(False)
    return im, div, sx


def stats(path, d, C, vmax):
    s = Q.coherence(C)
    D = d["g"].shape[1]
    return [path.stem, len(C), int(d["depth"]), s["mean"], s["median"], s["sd"], s["frac_positive"],
            1 / np.sqrt(D), vmax, D]


def hero(a, path, spectral):
    d = gradients(a.out, path)
    C, V = Q.cosines(d["g"]), d["V"]
    vmax = Q.coherence(C)["q99_abs"]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    order = Q.spectral_order(C) if spectral else np.argsort(V, kind="stable")
    im, div, sx = heatmap(ax, C, order, vmax, None if spectral else V)
    ax.set_xlabel("prompts, Fiedler order" if spectral else "prompts, ordered by pass rate")
    (sx or ax).set_title(S.title(path), loc="left")
    cb = fig.colorbar(im, cax=div.append_axes("right", size="4%", pad=0.06))
    cb.set_label("cosine between per-prompt gradients", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    cb.outline.set_visible(False)
    stage = path.stem.split("_")[1]
    P.save(fig, a.out / f"s1q2_f1_gram_heatmap_{stage}{'_spectral' if spectral else ''}",
           [stats(path, d, C, vmax)], HEADER)


def grid(a, per_panel):
    rows = S.grid(a.data, "breadth")
    if not rows:
        return
    data = {p: gradients(a.out, p) for _, row in rows for _, p in row if p is not None}
    C = {p: Q.cosines(d["g"]) for p, d in data.items()}
    shared = max(Q.coherence(c)["q99_abs"] for c in C.values())
    fig, axes = plt.subplots(len(rows), 2, figsize=(P.WIDTH, 2.15 * len(rows)), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=0.2)        # room for the titles on the appended strips
    table, im = [], None
    for r, (model, cells) in enumerate(rows):
        for j, (stage, path) in enumerate(cells):
            ax = axes[r, j]
            if path is None:
                ax.axis("off")
                continue
            vmax = Q.coherence(C[path])["q99_abs"] if per_panel else shared
            V = data[path]["V"]
            im, div, sx = heatmap(ax, C[path], np.argsort(V, kind="stable"), vmax, V)
            if per_panel:
                cb = fig.colorbar(im, cax=div.append_axes("right", size="4%", pad=0.04))
                cb.ax.tick_params(labelsize=6)
                cb.outline.set_visible(False)
            sx.set_title(stage)
            if j == 0:
                ax.set_ylabel(model)
            table.append(stats(path, data[path], C[path], vmax))
    fig.supxlabel("prompts, ordered by pass rate", fontsize=8)
    if not per_panel and im is not None:
        cb = fig.colorbar(im, ax=axes, location="right", shrink=0.35, aspect=30, pad=0.04)
        cb.set_label("cosine between per-prompt gradients")
        cb.outline.set_visible(False)
    P.save(fig, a.out / f"s1q2_f1_gram_heatmap_grid{'_perpanel' if per_panel else ''}", table, HEADER)


def main():
    a = S.arguments()
    for stage in S.STAGES["breadth"][S.HERO["breadth"][0]]:
        path = a.data / "cells" / f"{S.cell_name(S.HERO['breadth'][0], stage, 'breadth')}.npz"
        if path.exists():
            for spectral in (False, True):
                hero(a, path, spectral)
    for per_panel in (False, True):
        grid(a, per_panel)


if __name__ == "__main__":
    main()
