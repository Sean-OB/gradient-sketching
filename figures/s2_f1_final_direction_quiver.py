"""S2-F1: how much of each step points at where training ends up.

    python -m figures.s2_f1_final_direction_quiver --data data/mini --out results

With u the unit vector from the base model to the final point, the line is progress along u,
(theta_t - theta_0) . u, normalised to end at 1. The arrows are per-step cosines with u of the
displacement direction of the raw gradient (-g) and of the Adam update (-upd), every 40th step,
on one shared scale of 2.5 y-units per unit cosine. The CSV holds the mean, standard error and
spread of both cosines over all steps. The offline GRPO trace is not drawn; add it to RUNS to see it.
"""
import numpy as np
from matplotlib.lines import Line2D

from analysis import trajectory as tj
from figures._s2 import load, parse
from gradgeom.plot import BLUE, GREY, INK, ORANGE, WIDTH, plt, save, style

STRIDE, SCALE = 40, 2.5
RUNS = ["qwen3-4b_grpo_online", "qwen3-4b_positives_online", "qwen3-4b_positives_offline"]


def series(trace):
    P = tj.path(tj.steps(trace))
    u = tj.final_axis(P)
    y = (P @ u) / (P[-1] @ u)
    return y, tj.alignment(trace["g"], u), tj.alignment(trace["upd"], u)


def main():
    data, out = parse(__doc__)
    runs = load(data, RUNS)
    fig, axes = plt.subplots(1, len(runs), figsize=(WIDTH, 2.3), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    rows = []
    for ax, (name, t) in zip(axes.ravel(), runs.items()):
        y, ga, ua = series(t)
        ax.plot(np.arange(len(y)), y, color=INK, lw=1.0, zorder=5)
        s = slice(0, len(ga), STRIDE)
        ts, yy = np.arange(len(ga))[s], y[1:][s]
        for al, c, z in ((ga, BLUE, 3), (ua, ORANGE, 4)):
            ax.quiver(ts, yy, np.zeros_like(al[s]), al[s] * SCALE, angles="xy", scale_units="y",
                      scale=1.0, width=0.004, color=c, zorder=z, headwidth=3, headlength=4)
        ax.axhline(0, color=GREY, lw=0.5)
        ax.set_ylim(-0.22, 1.42)
        style(ax, grid=False)
        ax.set_title(t.manifest.info["run"].replace(", ", "\n"), loc="left")
        n = len(ga)
        rows.append([name, ga.mean(), ga.std(ddof=1) / np.sqrt(n), ga.std(), ua.mean(),
                     ua.std(ddof=1) / np.sqrt(n), ua.std(), 1 / np.sqrt(t["g"].shape[1]), n])
    for ax in axes[0]:
        ax.set_xlabel("optimiser step")
    axes[0, 0].set_ylabel("displacement along\nthe base-to-final axis")
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.0, label="progress along the final direction"),
                        Line2D([], [], color=BLUE, lw=1.4, label="gradient step alignment"),
                        Line2D([], [], color=ORANGE, lw=1.4, label="Adam update alignment")],
               loc="outside upper center", ncol=3)
    save(fig, out / "s2_f1_final_direction_quiver", rows,
         ["run", "grad_align_mean", "grad_align_se", "grad_align_sd", "adam_align_mean",
          "adam_align_se", "adam_align_sd", "per_step_sketch_sd", "n_steps"])


if __name__ == "__main__":
    main()
