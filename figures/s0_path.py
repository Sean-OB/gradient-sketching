"""S0 path consistency: can a sketched trajectory recover how far the run moved?

    python -m figures.s0_path --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import path_consistency as pc
from analysis import sketch_validation as sv
from figures.s0_sketch import COLORS, HERO, draw_cost, title
from gradgeom import load_cell, load_trace
from gradgeom.plot import GREY, WIDTH, save, style

YLABEL = r"path consistency $J_\mathrm{path}$"


def draw_path(ax, result):
    rows = []
    for name, pts in result.items():
        D = np.array([p["stored"] for p in pts])
        J = np.array([p["J"] for p in pts])
        lo = np.array([p["lo"] for p in pts])
        hi = np.array([p["hi"] for p in pts])
        c = COLORS[name]
        ax.fill_between(D[:-1], lo[:-1], hi[:-1], color=c, alpha=0.16, lw=0)
        ax.plot(D, J, "-o", color=c, ms=3, label=name)
        rows += [[name, p["width"], p["stored"], p["J"], p["lo"], p["hi"]] for p in pts]
    ax.set_xscale("log")
    ax.set_yscale("log")
    return rows


def path_title(trace):
    last = max(trace.anchors, key=lambda t: trace.anchors[t]["optimizer_steps"])
    return f"{trace.manifest.info['model']}, path to step {last}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    traces = {p.stem: load_trace(p) for p in sorted(Path(a.data, "traces").glob("*_path.npz"))}
    results = {n: pc.j_path(t) for n, t in traces.items()}

    fig, axes = plt.subplots(1, len(traces), figsize=(WIDTH, 2.3), squeeze=False)
    rows = []
    for ax, (n, t) in zip(axes[0], traces.items()):
        rows += [[n] + r for r in draw_path(ax, results[n])]
        style(ax, "numbers stored per step")
        ax.set_title(path_title(t), loc="left")
    axes[0, 0].set_ylabel(YLABEL)
    axes[0, 0].legend(loc="lower left", fontsize=6)
    save(fig, out / "s0_path", rows, ["run", "family", "width", "stored", "J_path", "lo", "hi"])

    cells = {p.stem: load_cell(p) for p in sorted(Path(a.data, "s0").glob("*.npz"))}
    if HERO in cells and traces:
        hero = next((n for n in traces if n.startswith("qwen3-4b")), next(iter(traces)))
        fig, (l, r) = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
        draw_cost(l, sv.cost_curves(cells[HERO]))
        style(l, "numbers stored per trajectory", r"Gram error $J_\mathrm{Gram}$")
        l.set_title("(a) " + title(cells[HERO]), loc="left")
        draw_path(r, results[hero])
        style(r, "numbers stored per step", YLABEL)
        r.set_title("(b) " + path_title(traces[hero]), loc="left")
        l.plot([], [], "D", color=GREY, ms=4, ls="none", label="stored exactly")
        l.legend(loc="lower left", fontsize=6)
        save(fig, out / "s0_cost_curves_combined")


if __name__ == "__main__":
    main()
