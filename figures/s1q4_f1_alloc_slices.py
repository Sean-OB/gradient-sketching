"""S1-Q4-F1: fixed-budget slices through the allocation surface -- E[cos] with the full-pool GRPO
gradient against rollouts per prompt, one curve per total budget, best split marked (circle:
interior; triangle: at an end of its budget line, i.e. censored by the collection or the grid).

The hero is the first 512-rollout generation of the Qwen3-4B step-200 breadth cell. The paper's
surface uses its per-group sketch: on the full data pass that dataset's root as --breadth-data.

    python -m figures.s1q4_f1_alloc_slices --data data/mini --out results [--designs 500]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis import allocation as A
from gradgeom import load_cell
from gradgeom.plot import GREY, RAMP, log_ticks, save, style

HERO = "qwen3-4b_step200_breadth"
WANT = [64, 192, 576, 1536, 4608]


def arguments():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--breadth-data", default=None,
                    help="dataset root for the breadth cells (default: --data)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--designs", type=int, default=500, help="designs per split (paper: 2000)")
    a = ap.parse_args()
    a.breadth_data = a.breadth_data or a.data
    return a


def surface_for(data, name, out, designs=500, nsplit=6):
    """analysis.allocation.surface of <data>/cells/<name>.npz, cached in <out>/cache; None if the
    cell is absent. A breadth cell is restricted to each prompt's first 512 rollouts, its first
    generation (merged cells store generations in order within each prompt)."""
    path = Path(data, "cells", f"{name}.npz")
    if not path.exists():
        return None
    first = None if name.endswith("_depth") else 512
    st = path.stat()
    key = f"{name}_{designs}x{nsplit}_{st.st_size}_{int(st.st_mtime)}"
    cache = Path(out, "cache", f"surface_{key}.npz")
    if cache.exists():
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    cell = load_cell(path)
    s = A.surface(cell, nsplit=nsplit, designs=designs, first=first)
    s["title"] = f"{cell.manifest.info['model']}, {cell.manifest.info['stage']}"
    s["sketch"] = f"{len(cell.manifest.groups)} groups, D={sum(cell.manifest.dims)}"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k: np.asarray(v) for k, v in s.items()})
    return s


def pick(sl, want):
    """The wanted budgets, each replaced by the nearest realized one if the grid misses it."""
    out = []
    for b in want:
        c = b if b in sl else min(sl, key=lambda x: abs(np.log(x) - np.log(b)))
        if c not in out:
            out.append(c)
    return sorted(out)


def draw(ax, s, budgets, ms=3.0, best_ms=6.0, mults=(1, 2, 5)):
    """Fixed-budget curves of one surface. Returns CSV rows and the budgets drawn."""
    sl = A.slices(s)
    BP, BR = np.asarray(s["prompts"]), np.asarray(s["rollouts"])
    colour = {b: RAMP[k % len(RAMP)] for k, b in enumerate(budgets)}
    budgets = [b for b in budgets if b in sl]
    rows = []
    for k, b in enumerate(budgets):
        br, z, se = sl[b]
        ax.errorbar(br, z, yerr=se, color=colour[b], lw=1.2, marker="o", ms=ms, mec="white",
                    mew=0.6, elinewidth=0.6, capsize=0, zorder=3 + k)
        j = int(np.argmax(z))
        where, _ = A.classify(br, b // br, j, BR, BP)
        ax.plot([br[j]], [z[j]], marker="o" if where == "interior" else "^", ms=best_ms,
                mfc="none", mec=colour[b], mew=1.0, zorder=9)
        rows += [[b, int(x), y, e, int(x == br[j]), where] for x, y, e in zip(br, z, se)]
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.xaxis, BR.min(), BR.max(), mults)
    log_ticks(ax.yaxis, *ax.get_ylim())
    return rows, budgets


def legend(ax, budgets, **kw):
    hs = [Line2D([], [], color=RAMP[k % len(RAMP)], lw=1.2, label=f"{b:,}")
          for k, b in enumerate(budgets)]
    hs += [Line2D([], [], ls="none", marker=m, ms=6, mfc="none", mec=GREY, mew=1.0, label=t)
           for m, t in (("o", "best split, interior"), ("^", "best split, at an edge"))]
    ax.legend(handles=hs, title="total rollouts", **kw)


def main():
    a = arguments()
    out = Path(a.out)
    s = surface_for(a.breadth_data, HERO, out, a.designs)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    style(ax, "rollouts per prompt", "E[cos] to held-out population gradient")
    rows, budgets = draw(ax, s, pick(A.slices(s), WANT))
    legend(ax, budgets, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title(str(s["title"]), loc="left")
    save(fig, out / "s1q4_f1_alloc_slices", rows,
         ["budget", "rollouts_per_prompt", "E_cos", "SE", "is_argmax", "optimum_position"])


if __name__ == "__main__":
    main()
