"""Figure 3(b): Neyman allocation over uniform allocation at the same total budget.

Median over the eight model-checkpoint pairs (Qwen3-0.6B/1.7B/4B base and step 200, Llama-3.1-8B
base and step 90) of the ratio E[cos] under Neyman allocation / E[cos] under uniform allocation, for
oracle pass rates and for the two-stage pilot rule (half the budget uniform, the rest by the pilot
estimate). Shaded: range over the eight pairs. Source: allocation_gain.csv, source = matched (the
values of the former table in Figure 3(b)), budgets 1,024-16,384.

Usage, from the repository root: python figures/extended/fig3b_ratio.py OUT_DIR
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

D = "paper/data/"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "font.size": 9.6,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})

CELLS = ["big_q06_base_breadth", "big_q06_l200_breadth", "big_q17_base_breadth", "big_q17_l200_breadth",
         "big_q4b_base_breadth", "big_q4b_l200_breadth", "big_l8b_base_breadth", "big_l8b_l90_breadth"]
BUDGETS = [1024, 2048, 4096, 8192, 16384]
RULES = [("neyman", "oracle $V$", "#1c5cab", "-"), ("two_stage:0.5", "pilot $\\hat V$", "#5598e7", "--")]
GREY, MUTED, GRID = "#7a7974", "#5c5c58", "#e6e5e1"

g = defaultdict(dict)
for r in csv.DictReader(open(D + "allocation_gain.csv")):
    if r["source"] == "matched" and r["cell"] in CELLS:
        g[(r["rule"], r["cell"])][int(r["budget"])] = float(r["gain_over_uniform"])

fig, ax = plt.subplots(figsize=(2.3, 1.6), dpi=300)
fig.subplots_adjust(left=0.19, right=0.76, bottom=0.235, top=0.975)
ax.axhline(1.0, color=GREY, lw=0.8, ls=":", zorder=1)
rows = []
for rule, label, col, ls in RULES:
    M = np.array([[g[(rule, c)][b] for b in BUDGETS] for c in CELLS])
    med, lo, hi = np.median(M, 0), M.min(0), M.max(0)
    ax.fill_between(BUDGETS, lo, hi, color=col, alpha=0.13, lw=0, zorder=2)
    ax.plot(BUDGETS, med, color=col, ls=ls, lw=1.4, marker="o", ms=3.2, mec="white", mew=0.5, zorder=4)
    for b, m, l, h in zip(BUDGETS, med, lo, hi):
        rows.append([rule, b, round(m, 4), round(l, 4), round(h, 4)])
    ax.annotate(label, (BUDGETS[-1], med[-1]), xytext=(5, 7 if rule == "neyman" else -7), textcoords="offset points",
                va="center", ha="left", color=col, fontsize=9.6)
ax.set_xscale("log", base=2)
ax.set_xticks([1024, 4096, 16384])
ax.set_xticklabels(["1,024", "4,096", "16,384"])
ax.minorticks_off()
ax.set_xlim(900, 18500)
ax.set_ylim(0.8, 1.32)
ax.set_yticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
ax.grid(True, color=GRID, lw=0.4, zorder=0)
ax.set_axisbelow(True)
ax.set_xlabel("total rollouts", color=MUTED)
ax.set_ylabel("Neyman / uniform", color=MUTED)
ax.tick_params(colors=MUTED, labelsize=9.2, length=2.5, width=0.5)
for s in ("left", "bottom"):
    ax.spines[s].set_color(GREY)
fig.savefig(f"{OUT}/s1q4_f1_neyman_ratio.png", dpi=300, facecolor="white")
fig.savefig(f"{OUT}/s1q4_f1_neyman_ratio.pdf", facecolor="white")
with open(f"{OUT}/s1q4_f1_neyman_ratio.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rule", "budget", "median_ratio", "min_ratio", "max_ratio"])
    w.writerows(rows)
for r in rows:
    print(r)
