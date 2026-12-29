"""S0 figures and tables: Gram error of the sketch against proxies stored exactly.

    python -m figures.s0_sketch --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import sketch_validation as sv
from gradgeom import load_cell
from gradgeom.plot import AQUA, BLUE, GREY, ORANGE, WIDTH, save, style, table

COLORS = dict(zip(sv.FAMILIES, (BLUE, ORANGE, AQUA)))
HERO = "qwen3-4b_step200"
YLABEL = r"Gram error $J_\mathrm{Gram}$"


def title(cell):
    info = cell.manifest.info
    return f"{info['model']}, {info['stage']}"


def draw_cost(ax, curves):
    for name, f in curves.items():
        D, e, lo, hi = map(np.array, zip(*f["points"]))
        c = COLORS[name]
        ax.fill_between(D, np.maximum(lo, 1e-2), hi, color=c, alpha=0.16, lw=0)
        ax.plot(D, e, "-o", color=c, ms=3, label=name)
        if name != "all parameters":
            ax.plot([D[-1], f["params"]], [f["exact"]] * 2, ls=(0, (3, 2)), color=c, lw=0.9)
            ax.plot([f["params"]], [f["exact"]], "D", ms=4, color=c, mec="white", mew=0.6)
    ax.axhline(1.0, color=GREY, lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    return [[n, D, e, lo, hi, f["exact"], f["params"]]
            for n, f in curves.items() for D, e, lo, hi in f["points"]]


def cost_figure(cells, out):
    cell = cells[HERO] if HERO in cells else next(iter(cells.values()))
    fig, ax = plt.subplots(figsize=(3.9, 2.8))
    rows = draw_cost(ax, sv.cost_curves(cell))
    style(ax, "numbers stored per trajectory", YLABEL)
    ax.plot([], [], "D", color=GREY, ms=4, ls="none", label="stored exactly")
    ax.legend(loc="upper right")
    ax.set_title(title(cell), loc="left")
    save(fig, out / "s0_cost_curves", rows,
         ["family", "stored", "J_gram", "lo", "hi", "exact", "params"])


def cost_grid(cells, out):
    names = sorted(cells)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.0), sharey=True,
                             gridspec_kw={"hspace": 0.5, "wspace": 0.12})
    rows = []
    for ax, name in zip(axes.ravel(), names):
        rows += [[name] + r for r in draw_cost(ax, sv.cost_curves(cells[name]))]
        style(ax)
        ax.set_title(title(cells[name]), loc="left")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes[1, 1].set_xlabel("numbers stored per trajectory")
    axes[0, 0].set_ylabel(YLABEL)
    axes[1, 0].set_ylabel(YLABEL)
    axes[0, 0].legend(loc="lower left", fontsize=6)
    save(fig, out / "s0_cost_grid", rows,
         ["cell", "family", "stored", "J_gram", "lo", "hi", "exact", "params"])


def componentwise_figure(cells, out, name="qwen3-0.6b_step200"):
    cell = cells[name]
    rows = sv.componentwise(cell, width=min(1024, max(cell.manifest.dims)))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
    x = np.arange(len(rows))
    ax.plot(x, [r["exact"] for r in rows], "-o", color=BLUE, ms=3, label="component stored exactly")
    ax.plot(x, [r["sketched"] for r in rows], "-s", color=ORANGE, ms=3,
            label=f"count-sketched to {rows[0]['buckets']} numbers")
    ax.axhline(1.0, color=GREY, lw=0.7, ls=":")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([r["group"].replace("layer_", "").replace("final_norm", "final norm") for r in rows],
                       rotation=90, fontsize=6)
    style(ax, "component", YLABEL)
    ax.legend(loc="upper center", ncol=2)
    ax.set_title(title(cell), loc="left")
    save(fig, out / "s0_componentwise",
         [[r["group"], r["params"], r["exact"], r["sketched"]] for r in rows],
         ["group", "params", "exact", "sketched"])


def componentwise_grid(cells, out):
    names = sorted(cells)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.2), sharey=True,
                             gridspec_kw={"hspace": 0.75, "wspace": 0.12})
    rows = []
    for ax, name in zip(axes.ravel(), names):
        cell = cells[name]
        comp = sv.componentwise(cell, width=min(1024, max(cell.manifest.dims)))
        x = np.arange(len(comp))
        ax.plot(x, [r["exact"] for r in comp], "-o", color=BLUE, ms=1.8, lw=0.8)
        ax.plot(x, [r["sketched"] for r in comp], "-s", color=ORANGE, ms=1.8, lw=0.8)
        ax.axhline(1.0, color=GREY, lw=0.7, ls=":")
        ax.set_yscale("log")
        blocks = sum(r["group"].startswith("layer_") for r in comp)
        ax.set_xticks([0, 1 + blocks // 2, blocks + 1])
        ax.set_xticklabels(["embed", f"block {blocks // 2}", "lm_head"], rotation=90, fontsize=6)
        style(ax)
        ax.set_title(title(cell), loc="left")
        rows += [[name, r["group"], r["params"], r["buckets"], r["exact"], r["sketched"]]
                 for r in comp]
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    axes[0, 0].set_ylabel(YLABEL)
    axes[1, 0].set_ylabel(YLABEL)
    marks = [(BLUE, "o", "component stored exactly"), (ORANGE, "s", "component count-sketched")]
    fig.legend(handles=[plt.Line2D([], [], color=c, marker=m, ms=3, label=t) for c, m, t in marks],
               loc="upper center", ncol=2)
    save(fig, out / "s0_componentwise_grid", rows,
         ["cell", "group", "params", "buckets", "exact", "sketched"])


def matched_budget_figure(cells, out):
    names = sorted(cells, key=lambda n: (float(n.split("_")[0].split("-")[1][:-1]), n))
    recs = {n: sv.matched_budget(cells[n], width=min(1024, max(cells[n].manifest.dims)))
            for n in names}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    x = np.arange(len(names))
    for i, fam in enumerate(sv.FAMILIES):
        key = "sketched" if fam == "all parameters" else "exact"
        ax.bar(x + (i - 1) * 0.26, [recs[n][fam][key] for n in names], 0.24,
               color=COLORS[fam], label=fam + ("" if key == "sketched" else ", stored exactly"))
    ax.axhline(1.0, color=GREY, lw=0.7, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([title(cells[n]).replace(", ", "\n") for n in names], fontsize=6.5)
    style(ax, None, YLABEL)
    ax.legend(loc="upper left", fontsize=6)
    save(fig, out / "s0_matched_budget",
         [[n, f, r["sketched"], r["exact"], r["buckets"], r["params"]]
          for n in names for f, r in recs[n].items()],
         ["cell", "family", "sketched", "exact", "stored", "params"])


def seed_table(cells, out):
    rows = []
    for n in sorted(cells):
        if "sketch2" in cells[n].a:
            s = sv.seed_split(cells[n])
            rows.append([n] + [s[k] for k in ("J_seed1", "J_seed2", "shared", "independent",
                                               "norm_ratio_mean", "norm_ratio_sd", "rms_cos")])
    table(out / "s0_seed_split", rows,
         ["cell", "J_seed1", "J_seed2", "shared", "independent", "norm_ratio_mean",
          "norm_ratio_sd", "rms_cos"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cells = {p.stem: load_cell(p) for p in sorted(Path(a.data, "s0").glob("*.npz"))}
    out = Path(a.out)
    cost_figure(cells, out)
    cost_grid(cells, out)
    componentwise_figure(cells, out)
    componentwise_grid(cells, out)
    matched_budget_figure(cells, out)
    seed_table(cells, out)


if __name__ == "__main__":
    main()
