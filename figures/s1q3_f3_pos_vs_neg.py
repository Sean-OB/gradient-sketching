"""S1-Q3-F3: within a prompt, cos(sum of the successes' scores, sum of the failures' scores) -- no
advantage sign applied, so a negative value means the two already pull apart; hero cell and
appendix grid (with a per-cell summary table).

    python -m figures.s1q3_f3_pos_vs_neg --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures.s1q3_f1_target_gram import CELLS, HERO, results
from gradgeom.plot import BLUE, GREY, WIDTH, save, style, table


def scatter(ax, V, cos, s=7):
    ax.scatter(V, cos, s=s, color=BLUE, alpha=0.5, edgecolor="none", zorder=3)
    ax.axhline(0.0, color=GREY, lw=0.7, ls=":")


def hero_figure(r, path):
    V, cos = r["V"], r["pos_neg"]
    ok = np.isfinite(cos)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.2, 2.4))
    style(ax, "cos(successes, failures) within a prompt", "prompts")
    ax.hist(cos[ok], bins=26, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color=GREY, lw=0.8, ls=":")
    style(bx, "pass rate", "cos(successes, failures)")
    scatter(bx, V[ok], cos[ok])
    ax.set_title(r["title"], loc="left")
    fig.tight_layout()
    save(fig, path, [[v, c if np.isfinite(c) else ""] for v, c in zip(V, cos)],
         ["pass_rate", "cos_pos_neg"])


def grid_figure(res, out):
    cells = [c for c in CELLS if res.get(c) is not None]
    if len(cells) < 2:
        return
    nrow = (len(cells) + 1) // 2
    fig, axes = plt.subplots(nrow, 2, figsize=(WIDTH, 1.8 * nrow), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    rows, summary = [], []
    for ax, c in zip(axes.ravel(), cells):
        V, cos = res[c]["V"], res[c]["pos_neg"]
        ok = np.isfinite(cos)
        style(ax)
        scatter(ax, V[ok], cos[ok], s=5)
        ax.set_title(res[c]["title"], loc="left")
        rows += [[c, v, x] for v, x in zip(V[ok], cos[ok])]
        summary.append([c, int(ok.sum()), len(ok), float(np.median(cos[ok])),
                        float((cos[ok] < 0).mean())])
    for ax in axes.ravel()[len(cells):]:
        ax.axis("off")
    axes[0, 0].set_xlim(0, 1)
    fig.supxlabel("pass rate", fontsize=8)
    fig.supylabel("cos(successes, failures) within a prompt", fontsize=8)
    save(fig, out / "s1q3_f3_grid", rows, ["cell", "pass_rate", "cos_pos_neg"])
    table(out / "s1q3_f3_grid_summary", summary,
          ["cell", "prompts_with_both_outcomes", "prompts", "median_cos", "fraction_negative"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    hero_figure(res[HERO], out / "s1q3_f3_pos_vs_neg")
    grid_figure(res, out)


if __name__ == "__main__":
    main()
