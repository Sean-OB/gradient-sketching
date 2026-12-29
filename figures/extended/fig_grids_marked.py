"""Figures 14 and 15 (appendix grids) with each objective's split-half reliability on the diagonal
and cells that involve an objective below 0.2 hatched, as in Figure 4.

Cosines: the published same-rollout cosines (s1q3_f1_grid.csv, s1q3_f4_grid.csv).
Reliability: the split-half reliability of Table 16 (s1q3_f2_grid.csv, one split shared by all targets).

Usage, from the repository root: python figures/extended/fig_grids_marked.py OUT_DIR
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

D = "paper/data/"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
for f in font_manager.findSystemFonts():
    if "texgyretermes" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "pdf.fonttype": 42})

BLUE, MID, RED = (48 / 255, 106 / 255, 177 / 255), (240 / 255, 238 / 255, 235 / 255), (210 / 255, 67 / 255, 67 / 255)
GREY, INK, MUTED = (214 / 255, 213 / 255, 208 / 255), (26 / 255, 26 / 255, 25 / 255), (92 / 255, 92 / 255, 88 / 255)
cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])

ROWS = [("Qwen3-0.6B", "big_q06_base_breadth_d1024", "big_q06_l200_breadth_d1024", "step 200"),
        ("Qwen3-1.7B", "big_q17_base_breadth_d1024", "big_q17_l200_breadth_d1024", "step 200"),
        ("Qwen3-4B", "big_q4b_base_breadth_d2048", "big_q4b_l200_breadth_d2048", "step 200"),
        ("Llama-3.1-8B-\nInstruct", "big_l8b_base_breadth", "big_l8b_l90_breadth", "step 90")]
NAMES = {"GRPO": "GRPO", "GRPO, std-normalized": "GRPO, std-normalized", "pass@2": "pass@2", "pass@4": "pass@4",
         "pass@8": "pass@8", "MaxRL, T = 16": r"MaxRL ($T = 16$)", "log p (MaxRL, TailRL)": r"log $V$ (MaxRL/TailRL)",
         "all@2": "all@2", "GRPO positives": r"GRPO$^{+}$", "GRPO negatives": r"GRPO$^{-}$"}

rel = defaultdict(dict)
for r in csv.DictReader(open(D + "s1q3_f2_grid.csv")):
    rel[r["cell"]][r["target"]] = float(r["split_half_cosine"])


def load(name):
    pair = defaultdict(dict)
    for r in csv.DictReader(open(D + name)):
        pair[r["cell"]][frozenset((r["target_a"], r["target_b"]))] = float(r["cosine"])
    return pair


def panel(ax, cell, pair, targets, fs, boxes=(), xlabels=False, ylabels=False):
    n = len(targets)
    R = rel[cell]
    for i, a in enumerate(targets):
        for j, b in enumerate(targets):
            if j > i:
                continue
            if i == j:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=GREY, edgecolor="none"))
                ax.text(j + 0.5, i + 0.5, f"{R[a]:.2f}", ha="center", va="center", fontsize=fs - 0.6,
                        color=MUTED, style="italic")
                continue
            v = pair[cell][frozenset((a, b))]
            flag = min(R[a], R[b]) < 0.2
            c = cmap((max(-1.0, min(1.0, v)) + 1) / 2)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=c, edgecolor="white", linewidth=0.6))
            if flag:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=(1, 1, 1, 0.6), hatch="///",
                                       linewidth=0))
            dark = abs(v) > 0.62
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=fs,
                    color="white" if dark else INK,
                    bbox=dict(boxstyle="square,pad=0.06", facecolor=c, edgecolor="none") if flag else None)
    for a, b in boxes:
        i, j = targets.index(a), targets.index(b)
        ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=INK, linewidth=1.6))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks([k + 0.5 for k in range(n)])
    ax.set_yticks([k + 0.5 for k in range(n)])
    ax.set_xticklabels([NAMES[t] for t in targets] if xlabels else [], rotation=90, fontsize=fs + 1.5)
    ax.set_yticklabels([NAMES[t] for t in targets] if ylabels else [], fontsize=fs + 1.5)
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)


def grid(pair, targets, name, cell_in, left, bottom, fs, boxes=()):
    n = len(targets)
    P = n * cell_in
    gapx, gapy, top, right = 0.24, 0.22, 0.36, 0.95
    W = left + 2 * P + gapx + right
    H = bottom + 4 * P + 3 * gapy + top
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
    for r, (model, c0, c1, stage) in enumerate(ROWS):
        y = bottom + (3 - r) * (P + gapy)
        for k, (cell, title) in enumerate(((c0, "base"), (c1, stage))):
            ax = fig.add_axes(box(left + k * (P + gapx), y, P, P))
            panel(ax, cell, pair, targets, fs, boxes, xlabels=(r == 3), ylabels=(k == 0))
            if r == 0 or (k == 1 and stage != ROWS[r - 1][3]):
                ax.set_title(title, fontsize=fs + 2.5, color=INK, pad=4)
        fig.text((left + 2 * P + gapx + 0.12) / W, (y + P / 2) / H, model, rotation=270, ha="left", va="center",
                 fontsize=fs + 2.5, color=INK)
    cax = fig.add_axes(box(left + 2 * P + gapx + 0.55, bottom + 1.5 * P, 0.1, P * 1.6))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
    cb = fig.colorbar(sm, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fs + 1.5, length=3, color=MUTED)
    cb.set_label("cosine", fontsize=fs + 1.5, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print("wrote", name, round(W, 2), round(H, 2))


T14 = ["GRPO", "GRPO, std-normalized", "pass@2", "pass@4", "pass@8", "MaxRL, T = 16", "log p (MaxRL, TailRL)", "all@2"]
T15 = ["GRPO", "GRPO positives", "GRPO negatives", "pass@2", "all@2"]
grid(load("s1q3_f1_grid.csv"), T14, "s1q3_f1_grid_marked", 0.158, 1.12, 1.0, 6.2)
grid(load("s1q3_f4_grid.csv"), T15, "s1q3_f4_grid_marked", 0.25, 0.55, 0.5, 6.8,
     boxes=[("pass@2", "GRPO positives"), ("all@2", "GRPO negatives")])


def grid_wide(pair, targets, name, cell_in, left, bottom, fs, boxes=()):
    """Two rows (base, final) by four columns (models): the layout of Figure 15. It overwrites the
    four-row version of s1q3_f4_grid_marked written above."""
    n = len(targets)
    P = n * cell_in
    gapx, gapy, top, right = 0.16, 0.30, 0.42, 0.95
    W = left + 4 * P + 3 * gapx + right
    H = bottom + 2 * P + gapy + top
    fig = plt.figure(figsize=(W, H), facecolor="white")
    box = lambda x, y, w, h: [x / W, y / H, w / W, h / H]
    for k, (model, c0, c1, stage) in enumerate(ROWS):
        for r, cell in enumerate((c0, c1)):
            y = bottom + (1 - r) * (P + gapy)
            ax = fig.add_axes(box(left + k * (P + gapx), y, P, P))
            panel(ax, cell, pair, targets, fs, boxes, xlabels=(r == 1), ylabels=(k == 0))
            if r == 0:
                ax.set_title(model.replace("\n", ""), fontsize=fs + 2, color=INK, pad=4)
            if r == 1 and stage == "step 90":
                ax.set_title("step 90", fontsize=fs + 2, color=INK, pad=4)
    for r, lab in enumerate(("base", "step 200")):
        y = bottom + (1 - r) * (P + gapy)
        fig.text((left + 4 * P + 3 * gapx + 0.1) / W, (y + P / 2) / H, lab, rotation=270, ha="left", va="center",
                 fontsize=fs + 2, color=INK)
    cax = fig.add_axes(box(left + 4 * P + 3 * gapx + 0.5, bottom + 0.15 * P, 0.1, 1.7 * P))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
    cb = fig.colorbar(sm, cax=cax, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fs + 1.5, length=3, color=MUTED)
    cb.set_label("cosine", fontsize=fs + 1.5, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    print("wrote", name, round(W, 2), round(H, 2))


grid_wide(load("s1q3_f4_grid.csv"), T15, "s1q3_f4_grid_marked", 0.205, 0.5, 0.55, 6.3,
          boxes=[("pass@2", "GRPO positives"), ("all@2", "GRPO negatives")])
