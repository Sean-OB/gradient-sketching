"""Where along the run the progress toward the final point was made.

    python -m figures.s2_projection_profile --data data/mini --out results

Left: p(s) - s/T, with p(s) the displacement along the run's own base-to-final axis at step s,
normalised to end at 1, at a matched T. A random walk, with or without a constant drift, gives 0
in expectation; above 0 is front-loaded, below back-loaded. Right: the anchored area under p
minus 1/2 with the endpoint moved to t, i.e. what the left panel gives had the run stopped at t.
"""
import numpy as np

from analysis import trajectory as tj
from figures._s2 import STYLE, label, load, parse
from gradgeom.plot import GREY, WIDTH, plt, save, style

FIRST, EVERY = 200, 25


def main():
    data, out = parse(__doc__)
    runs = load(data)
    n = min(t.steps for t in runs.values())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.1), layout="constrained")
    rows = []
    for name, t in runs.items():
        P = tj.path(tj.steps(t))[:n + 1]
        c, ls = STYLE[name]
        x = np.arange(n + 1) / n
        r = tj.profile(P) - x
        ax.plot(x, r, color=c, ls=ls, label=label(t))
        ends = np.arange(FIRST, n + 1, EVERY)
        area = [tj.profile_area(tj.profile(P, 0, e)) for e in ends]
        bx.plot(ends, area, color=c, ls=ls)
        rows += [[name, "residual", xi, v] for xi, v in zip(x[::5], r[::5])]
        rows += [[name, "anchored_area", int(e), v] for e, v in zip(ends, area)]
    for axis in (ax, bx):
        axis.axhline(0, color=GREY, lw=0.6)
    style(ax, "fraction of the run, s / T", "p(s) - s / T")
    style(bx, "endpoint t (optimiser steps)", "area under p - 1/2")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
    save(fig, out / "s2_projection_profile", rows, ["run", "panel", "x", "y"])


if __name__ == "__main__":
    main()
