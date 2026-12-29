"""S1-Q4-F2: the allocation surface over (rollouts per prompt, prompts). Fill is E[cos] over its
maximum; each dashed line is a fixed total budget, the marker its best split and the white curve
the isocline through that split, so each budget line is tangent to its own isocline at its optimum.
A triangle marks an optimum at the largest prompt count the collection has (the solid line).

    python -m figures.s1q4_f2_alloc_surface --data data/mini --out results [--designs 500]

On the full data pass the per-group first-generation dataset root as --breadth-data (see S1-Q4-F1).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from figures.s1q4_f1_alloc_slices import HERO, arguments, surface_for
from gradgeom.plot import GREY, INK, ORANGE, RAMP, log_ticks, save, style

BUDGETS = [64, 256, 1024, 4096, 16384]


def panel(ax, s, legend=False, ms=4.2, mults=(1, 2, 5)):
    BP, BR = np.asarray(s["prompts"], float), np.asarray(s["rollouts"], float)
    Z = np.where(np.asarray(s["n"]) > 0, s["Z"], np.nan)
    zmax = float(np.nanmax(Z))
    XX, YY = np.meshgrid(BR, BP)
    cf = ax.contourf(XX, YY, Z / zmax, levels=np.linspace(0, 1, 21), antialiased=False,
                     cmap=LinearSegmentedColormap.from_list("seq", ["#ffffff"] + RAMP))
    rows = []
    for B in BUDGETS:
        ax.plot(BR[[0, -1]], B / BR[[0, -1]], ls=(0, (4, 2.5)), color=INK, lw=0.7, zorder=4)
        on = [(Z[i, j], BR[j], BP[i]) for i in range(len(BP)) for j in range(len(BR))
              if int(BP[i]) * int(BR[j]) == B and np.isfinite(Z[i, j])]
        if not on:
            continue
        z, br, bp = max(on)
        ax.contour(XX, YY, Z / zmax, levels=[z / zmax], colors="white", linewidths=0.8, zorder=5)
        ceiling = bp >= BP.max()
        ax.plot([br], [bp], "^" if ceiling else "o", ms=ms, color=ORANGE, mec="white", mew=0.7,
                zorder=8)
        rows.append([B, int(br), int(bp), z, int(ceiling)])
    ax.axhline(BP.max(), color=GREY, lw=0.8, zorder=6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(BR.min(), BR.max())
    ax.set_ylim(BP.min(), BP.max())
    log_ticks(ax.xaxis, BR.min(), BR.max(), mults)
    log_ticks(ax.yaxis, BP.min(), BP.max(), mults)
    if legend:
        ax.legend(handles=[
            Line2D([], [], marker="o", color="none", mfc=ORANGE, mec="white", ms=4,
                   label="best split"),
            Line2D([], [], marker="^", color="none", mfc=ORANGE, mec="white", ms=4,
                   label="best split, at the prompt ceiling"),
            Line2D([], [], ls=(0, (4, 2.5)), color=INK, lw=0.7, label="fixed total budget"),
            Line2D([], [], color="white", lw=0.8, label="isocline through the best split")],
            loc="lower left", fontsize=5.5, framealpha=0.75, facecolor="white", edgecolor="none")
    return cf, zmax, rows


def main():
    a = arguments()
    out = Path(a.out)
    s = surface_for(a.breadth_data, HERO, out, a.designs)
    fig, ax = plt.subplots(figsize=(3.7, 3.0))
    style(ax, "rollouts per prompt", "prompts", grid=False)
    cf, zmax, rows = panel(ax, s, legend=True)
    cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("E[cos] / its maximum")
    cb.outline.set_visible(False)
    ax.set_title(str(s["title"]), loc="left")
    save(fig, out / "s1q4_f2_alloc_surface", rows + [["max", "", "", zmax, ""]],
         ["budget", "rollouts_per_prompt", "prompts", "E_cos", "at_prompt_ceiling"])


if __name__ == "__main__":
    main()
