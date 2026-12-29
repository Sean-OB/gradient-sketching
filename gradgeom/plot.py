"""Shared figure style: plain axes, one palette, a CSV of the numbers beside every figure."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "lines.linewidth": 1.1, "grid.linewidth": 0.4, "grid.alpha": 0.35,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

WIDTH = 5.5                                                 # inches, one text column
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"        # the only categorical colours
GREY, INK = "#7a7974", "#1a1a19"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]   # ordered series, light to dark
DIVERGING = ("#d03b3b", "#f0efec", "#1c5cab")                  # negative, zero, positive


def style(ax, xlabel=None, ylabel=None, grid=True):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if grid:
        ax.grid(True, color="#e6e5e1", zorder=0)
        ax.set_axisbelow(True)
    return ax


def log_ticks(axis, lo, hi, mults=(1, 2, 5)):
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    vals = [m * 10.0 ** e for e in range(-8, 8) for m in mults if lo <= m * 10.0 ** e <= hi]
    axis.set_major_locator(FixedLocator(vals))
    axis.set_major_formatter(FixedFormatter([f"{v:g}" for v in vals]))
    axis.set_minor_locator(NullLocator())


def table(path, rows, header=None):
    """Write rows to <path>.csv."""
    path = Path(path).with_suffix(".csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(header)
        w.writerows([[f"{v:.6g}" if isinstance(v, float) else v for v in r] for r in rows])


def save(fig, path, rows=None, header=None):
    """Write <path>.png and, if rows are given, <path>.csv with the plotted numbers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), facecolor="white")
    plt.close(fig)
    if rows is not None:
        table(path, rows, header)
