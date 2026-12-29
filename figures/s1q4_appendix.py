"""S1-Q4 appendix: the allocation surface on every cell -- fixed-budget slices (breadth and depth
grids), the surfaces themselves, and the best rollouts per prompt for every realised budget with
whether that optimum is interior or censored at an edge of its budget line (alloc_optima).

    python -m figures.s1q4_appendix --data data/mini --out results [--designs 500]

Breadth cells are read from --breadth-data (default --data): on the full data, the paper used the
first-generation per-group sketch for the Qwen breadth cells (and the flat one for Llama). Every
surface is a Monte-Carlo (analysis.allocation.surface), cached in <out>/cache and shared with
S1-Q4-F1/F2. On full-scale data this is the slow script: hours per per-group breadth cell.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import allocation as A
from figures.s1q4_f1_alloc_slices import WANT, arguments, draw, legend, pick, surface_for
from figures.s1q4_f2_alloc_surface import panel
from gradgeom.plot import WIDTH, save, table

MODELS = ["qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "llama-3.1-8b-instruct"]
BREADTH = [[f"{m}_{s}_breadth" for s in ("base", "step90" if m.startswith("llama") else "step200")]
           for m in MODELS]
DEPTH = [[f"{m}_{s}_depth" for s in ("base", "step20", "step90" if m.startswith("llama")
                                     else "step200")] for m in MODELS]
WANT_DEPTH = [64, 192, 576, 1536, 4096]


def slice_grid(surf, layout, want, path):
    rows = [[c for c in r if surf.get(c) is not None] for r in layout]
    rows = [r for r in rows if r]
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(len(rows), ncol, figsize=(WIDTH, 1.75 * len(rows)), squeeze=False,
                             sharex=True, layout="constrained")
    out = []
    for i, r in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(r):
                ax.axis("off")
                continue
            s = surf[r[j]]
            got, budgets = draw(ax, s, pick(A.slices(s), want), ms=2.2, best_ms=4.5, mults=(1,))
            out += [[r[j]] + x for x in got]
            ax.set_title(str(s["title"]), loc="left")
            ax.grid(True, color="#e6e5e1", zorder=0)
    legend(axes[0, -1], budgets, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6)
    fig.supxlabel("rollouts per prompt", fontsize=8)
    fig.supylabel("E[cos] to held-out population gradient", fontsize=8)
    save(fig, path, out, ["cell", "budget", "rollouts_per_prompt", "E_cos", "SE", "is_argmax",
                          "optimum_position"])


def surface_grid(surf, path):
    cells = [c for c in surf if surf[c] is not None]
    ncol = 5
    nrow = (len(cells) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(WIDTH, 1.25 * nrow), squeeze=False,
                             layout="constrained")
    rows = []
    for ax, c in zip(axes.ravel(), cells):
        _, zmax, r = panel(ax, surf[c], ms=3.0, mults=(1,))
        ax.set_title(f"{surf[c]['title']}\n{'depth' if c.endswith('depth') else 'breadth'}, "
                     f"max {zmax:.2f}", fontsize=5.5)
        ax.tick_params(labelsize=5)
        rows += [[c] + x for x in r]
    for ax in axes.ravel()[len(cells):]:
        ax.axis("off")
    fig.supxlabel("rollouts per prompt", fontsize=7)
    fig.supylabel("prompts", fontsize=7)
    save(fig, path, rows, ["cell", "budget", "rollouts_per_prompt", "prompts", "E_cos",
                           "at_prompt_ceiling"])


def optima_tables(surf, out):
    rows, summary = [], []
    for c, s in surf.items():
        if s is None:
            continue
        BP, BR = np.asarray(s["prompts"]), np.asarray(s["rollouts"])
        design = "depth" if c.endswith("_depth") else "breadth"
        sketch = str(s["sketch"])
        common = [c, str(s["title"]), design, sketch, int(BP.max()), int(BR.max())]
        opt = A.optima(s)
        best = [o["rollouts"] for o in opt if o["position"] == "interior"]
        rows += [common + [o["budget"], o["rollouts"], o["prompts"], o["E_cos"], o["SE"],
                           o["position"], o["reason"], o["near_lo"], o["near_hi"], o["points"]]
                 for o in opt]
        summary.append(common + [len(opt), len(best),
                                 float(np.median(best)) if best else "",
                                 min(best) if best else "", max(best) if best else ""])
    head = ["cell", "checkpoint", "design", "sketch", "prompts_available",
            "max_rollouts_per_prompt"]
    table(out / "alloc_optima", rows, head + [
        "total_budget", "best_rollouts_per_prompt", "best_prompts", "E_cos", "SE",
        "optimum_position", "edge_reason", "near_opt_br_lo", "near_opt_br_hi", "splits_on_line"])
    table(out / "alloc_optima_summary", summary, head + [
        "budgets", "budgets_interior", "median_best_rollouts_interior",
        "min_best_rollouts_interior", "max_best_rollouts_interior"])


def main():
    a = arguments()
    out = Path(a.out)
    surf = {c: surface_for(a.breadth_data, c, out, a.designs) for r in BREADTH for c in r}
    surf.update({c: surface_for(a.data, c, out, a.designs) for r in DEPTH for c in r})
    slice_grid(surf, BREADTH, WANT, out / "s1q4_f1_grid")
    slice_grid(surf, DEPTH, WANT_DEPTH, out / "s1q4_f1_grid_depth")
    surface_grid(surf, out / "s1q4_f2_alloc_surface_grid")
    optima_tables(surf, out)


if __name__ == "__main__":
    main()
