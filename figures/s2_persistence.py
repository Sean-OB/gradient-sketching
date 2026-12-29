"""Persistence of the gradient direction.

    python -m figures.s2_persistence --data data/mini --out results

Cosine between the mean raw gradients of two adjacent, disjoint windows of L optimiser steps,
after the first 320 steps (twice the warmup), over each run's whole trace. A direction that
survives averaging is what makes a path straight.
"""
import numpy as np

from analysis import trajectory as tj
from figures._s2 import STYLE, label, load, parse
from gradgeom.plot import GREY, WIDTH, plt, save, style

LENGTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def main():
    data, out = parse(__doc__)
    runs = load(data)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
    ax.axhline(0, color=GREY, lw=0.6)
    rows = []
    for name, t in runs.items():
        per = tj.persistence(t["g"], LENGTHS)
        L = [k for k, v in per.items() if np.isfinite(v)]
        c, ls = STYLE[name]
        ax.plot(L, [per[k] for k in L], color=c, ls=ls, marker="o", ms=2.5, label=label(t))
        rows += [[name, k, per[k]] for k in L]
    ax.set_xscale("log", base=2)
    ax.set_xticks(LENGTHS)
    ax.set_xticklabels([str(k) for k in LENGTHS])
    ax.minorticks_off()
    style(ax, "window length L (optimiser steps)", "cosine between adjacent windows")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside right center")
    save(fig, out / "s2_persistence", rows, ["run", "window_steps", "persistence"])


if __name__ == "__main__":
    main()
