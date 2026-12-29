"""Straight-line ratio of every run at a matched number of optimizer steps.

    python -m figures.s2_straight_line --data data/mini --out results

Left: the whole model, from the flat sketch. The ratio is net displacement over sqrt(sum of
squared step lengths), 1 for a random walk and sqrt(n) for a straight line (both drawn dotted).
Right: the same per part (the blocks' attention + MLP, the embedding, the lm_head), each group's
steps rescaled to their own exact lengths. The CSV adds displacement, arc length, efficiency and
the growth exponent.
"""
import numpy as np

from analysis import trajectory as tj
from figures._s2 import STYLE, label, load, parse
from gradgeom.plot import GREY, INK, WIDTH, log_ticks, plt, save, style

PARTS = (("body", "o", INK, INK, 0.2), ("embed", "s", GREY, "white", 0.0),
         ("lm_head", "^", INK, "white", -0.2))


def main():
    data, out = parse(__doc__)
    runs = load(data)
    n = min(t.steps for t in runs.values())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")
    rows = []
    ys = np.arange(len(runs))[::-1]
    for y, (name, t) in zip(ys, runs.items()):
        s = tj.summary(tj.steps(t), n)
        comp = tj.components(t, n)
        ax.plot([s["straight_line"]], [y], "o", color=STYLE[name][0], ms=5, zorder=3)
        for p, mk, col, face, dy in PARTS:
            bx.plot([comp[p]["straight_line"]], [y + dy], mk, color=col, mfc=face, ms=4, zorder=3)
        rows.append([name, n] + [s[k] for k in ("disp", "arc", "efficiency", "alpha",
                                                 "straight_line")]
                    + [comp[p]["straight_line"] for p, *_ in PARTS] + [comp["lm_head"]["disp_share"]])
    for axis in (ax, bx):
        for x in (1.0, np.sqrt(n)):
            axis.axvline(x, color=GREY, lw=0.6, ls=":")
        axis.set_xscale("log")
        axis.set_xlim(0.8, 60)
        log_ticks(axis.xaxis, 1, 50)
        style(axis, "straight-line ratio")
    ax.set_yticks(ys)
    ax.set_yticklabels([label(t) for t in runs.values()])
    ax.set_title("whole model", loc="left")
    bx.set_title("per part", loc="left")
    bx.legend(handles=[plt.Line2D([], [], ls="", marker=mk, color=col, mfc=face, label=p)
                       for p, mk, col, face, _ in PARTS], loc="upper right")
    save(fig, out / "s2_straight_line", rows,
         ["run", "steps", "disp", "arc", "efficiency", "alpha", "straight_line", "body_ratio",
          "embed_ratio", "lm_head_ratio", "lm_head_disp_share"])


if __name__ == "__main__":
    main()
