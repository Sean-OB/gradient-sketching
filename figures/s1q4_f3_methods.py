"""S1-Q4-F3: E[cos] with the full-pool GRPO gradient per allocation rule against the total
budget: uniform, Neyman allocation with the oracle pass rate, and Neyman weighted by the prompt's
gradient norm (also oracle). The estimator is GRPO in every arm; only the spend differs. A rule is
exactly zero until it can give a prompt two rollouts; zeros are in the CSV, not on the log axis.

    python -m figures.s1q4_f3_methods --data data/mini --out results [--designs 400]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analysis import allocation as A
from gradgeom import load_cell
from gradgeom.plot import AQUA, BLUE, ORANGE, log_ticks, save, style

CELL = "qwen3-1.7b_step200_breadth"
SHOW = {"uniform_all": ("uniform", BLUE), "neyman": ("Neyman (oracle V)", ORANGE),
        "neyman_grad": ("Neyman by gradient norm (oracle)", AQUA)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    ap.add_argument("--designs", type=int, default=400, help="designs per split (paper: 400)")
    a = ap.parse_args()
    out = Path(a.out)
    cell = load_cell(Path(a.data, "cells", f"{CELL}.npz"))
    # the first 512-rollout generation, as in the paper
    r = A.rules(cell, designs=a.designs, first=512)
    fig, ax = plt.subplots(figsize=(3.7, 2.7))
    style(ax, "total rollouts", "E[cos] to held-out population gradient")
    for name, (lab, col) in SHOW.items():
        i = r["rules"].index(name)
        m = r["Z"][i] > 0
        ax.errorbar(r["budgets"][m], r["Z"][i][m], yerr=r["SE"][i][m], color=col, lw=1.2,
                    marker="o", ms=3.0, mec="white", mew=0.6, elinewidth=0.6, capsize=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    log_ticks(ax.yaxis, *ax.get_ylim())
    log_ticks(ax.xaxis, *ax.get_xlim(), mults=(1,))
    ax.legend(handles=[Line2D([], [], color=c, lw=1.2, label=l) for l, c in SHOW.values()],
              loc="upper left")
    ax.set_title(f"{cell.manifest.info['model']}, {cell.manifest.info['stage']}", loc="left")
    save(fig, out / "s1q4_f3_methods",
         [[rule, int(b), r["Z"][i][k], r["SE"][i][k]] for i, rule in enumerate(r["rules"])
          for k, b in enumerate(r["budgets"])], ["rule", "budget", "E_cos", "SE"])


if __name__ == "__main__":
    main()
