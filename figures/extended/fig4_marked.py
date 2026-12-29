"""Figure 4 with split-half reliabilities on the diagonal and low-reliability cells hatched.

Values: the published same-rollout cosines (s1q3_objectives_print.csv). Diagonal: each objective's
split-half reliability from Table 18's split (s1q3_f2_grid.csv). Hatched: an objective below 0.2.
(Earlier version of this script drew noise-corrected values.)

Corrected cosine = cross-half cosine / sqrt(rel_x * rel_y), from item_4_3_crosshalf.csv
(32 random half splits). The diagonal shows each target's split-half reliability.
Cells where either target has reliability below 0.2 are hatched.

Usage, from the repository root: python figures/extended/fig4_marked.py OUT_DIR [CELL]
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

D = "paper/data/"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
CELL = sys.argv[2] if len(sys.argv) > 2 else "qwen3-4b_step200_breadth"

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "font.size": 13,
                     "pdf.fonttype": 42})

BLUE, MID, RED = (48 / 255, 106 / 255, 177 / 255), (240 / 255, 238 / 255, 235 / 255), (210 / 255, 67 / 255, 67 / 255)
GREY, INK, MUTED = (214 / 255, 213 / 255, 208 / 255), (26 / 255, 26 / 255, 25 / 255), (92 / 255, 92 / 255, 88 / 255)
cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])

pair = {}
for r in csv.DictReader(open(D + "s1q3_objectives_print.csv")):
    pair[frozenset((r["target_a"], r["target_b"]))] = float(r["cosine"])
rel = {r["target"]: float(r["split_half_cosine"]) for r in csv.DictReader(open(D + "s1q3_f2_grid.csv"))
       if r["cell"] == "big_q4b_l200_breadth_d2048"}

NAMES = {"GRPO": "GRPO", "GRPO, std-normalized": "GRPO, std-normalized", "pass@2": "pass@2", "pass@4": "pass@4",
         "pass@8": "pass@8", "MaxRL, T = 16": r"MaxRL ($T = 16$)", "log p (MaxRL, TailRL)": r"log $V$ (MaxRL/TailRL)",
         "all@2": "all@2", "GRPO positives": r"GRPO$^{+}$", "GRPO negatives": r"GRPO$^{-}$"}
PANEL_A = ["GRPO", "GRPO, std-normalized", "pass@2", "pass@4", "pass@8", "MaxRL, T = 16", "log p (MaxRL, TailRL)", "all@2"]
PANEL_B = ["GRPO", "GRPO positives", "GRPO negatives", "pass@2", "all@2"]
BOXES_B = [("pass@2", "GRPO positives"), ("all@2", "GRPO negatives")]


def panel(ax, targets, letter, boxes=()):
    n = len(targets)
    for i, a in enumerate(targets):
        for j, b in enumerate(targets):
            if j > i:
                continue
            if i == j:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=GREY, edgecolor="none"))
                ax.text(j + 0.5, i + 0.5, f"{rel[a]:.2f}", ha="center", va="center", fontsize=11.5,
                        color=MUTED, style="italic")
                continue
            v = pair[frozenset((a, b))]
            flag = min(rel[a], rel[b]) < 0.2
            c = cmap((max(-1.0, min(1.0, v)) + 1) / 2)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=c, edgecolor="white", linewidth=0.8))
            if flag:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=(1, 1, 1, 0.6), hatch="///",
                                       linewidth=0))
            dark = abs(v) > 0.62
            ax.text(j + 0.5, i + 0.5, f"{v:.2f}", ha="center", va="center", fontsize=12.5,
                    color="white" if dark else INK,
                    bbox=dict(boxstyle="square,pad=0.08", facecolor=c, edgecolor="none") if flag else None)
    for a, b in boxes:
        i, j = targets.index(a), targets.index(b)
        ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=INK, linewidth=2.2))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    ax.set_xticks([k + 0.5 for k in range(n)])
    ax.set_yticks([k + 0.5 for k in range(n)])
    ax.set_xticklabels([NAMES[t] for t in targets], rotation=45, ha="right", rotation_mode="anchor", fontsize=15)
    ax.set_yticklabels([NAMES[t] for t in targets], fontsize=15)
    ax.tick_params(length=0, pad=3)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(n - 0.1, 0.35, f"({letter})", ha="right", va="center", fontsize=15, color=INK)


# Layout in inches. Panel b's 5x5 grid uses larger cells (K) so both grids span the same height,
# top and bottom aligned; no empty band under panel b.
C = 0.355                      # panel a cell size (in)
K = float(sys.argv[3]) if len(sys.argv) > 3 else 1.6
LEFT_A, BOTTOM, GAP_B, CB_GAP, CB_W = 2.15, 1.45, 1.35, 0.12, 0.13
H_GRID = 8 * C
FIG_W = LEFT_A + 8 * C + GAP_B + 5 * K * C + CB_GAP + CB_W + 0.75
FIG_H = BOTTOM + H_GRID + 0.08
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
def box(x, y, w, h):
    return [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]
axa = fig.add_axes(box(LEFT_A, BOTTOM, 8 * C, H_GRID))
xb = LEFT_A + 8 * C + GAP_B
yb = BOTTOM + H_GRID - 5 * K * C          # top-aligned; equals BOTTOM when K = 1.6
axb = fig.add_axes(box(xb, yb, 5 * K * C, 5 * K * C))
panel(axa, PANEL_A, "a")
panel(axb, PANEL_B, "b", BOXES_B)
cax = fig.add_axes(box(xb + 5 * K * C + CB_GAP, yb, CB_W, 5 * K * C))
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1))
cb = fig.colorbar(sm, cax=cax, ticks=[-1, 0, 1])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=14, length=4, color=MUTED)
cb.set_label("cosine", fontsize=14, color=MUTED)
name = "s1q3_objectives_print_marked"
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.03)
print("wrote", name)
