"""S1-Q1-F4: the per-prompt noise scale B_simple against the measured rollouts to E[cos] = 0.5.

Hero: (a) measured crossing against B_simple, with the parameter-free model's crossing as a function
of B (dotted), the B at which the model crosses exactly at the largest budget (vertical) and that
budget (horizontal); prompts that never cross are open markers at the top; (b) predicted against
measured E[cos] at every budget. Grid: panel (a) for every depth checkpoint. Per-prompt numbers and
a per-cell summary go to CSV.

    python -m figures.s1q1_f4_noise_scale --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis import noise_scale as N
from analysis import reliability as R
from figures import _s1 as S
from figures.s1q1_f1_reliability_curves import reliability
from gradgeom import plot as P

XLIM = (10.0, 1e6)


def join(out, path):
    d = R.estimand(reliability(out, path))
    z = S.cached(out, "noise", N.cell_noise, path)
    at = {int(p): i for i, p in enumerate(z["prompt"])}
    bmax = float(d["grid"][-1])
    rows = []
    for p, A in zip(d["prompt"], d["A"]):
        i = at[int(p)]
        B, n = float(z["B"][i]), int(z["n"][i])
        rows.append({"prompt": int(p), "V": float(z["V"][i]), "n": n, "B": B, "A": A,
                     "meas": R.crossing(d["grid"], A), "pred": N.predicted_crossing(B, n, bmax),
                     "A_model": N.model_curve(d["grid"], B, n)})
    return rows, bmax


def panel_a(ax, rows, bmax, ms=4):
    n = rows[0]["n"]
    for r in rows:
        if not np.isfinite(r["B"]):
            continue
        x = np.clip(r["B"], *XLIM)
        if np.isfinite(r["meas"]):
            ax.plot([x], [r["meas"]], "o", ms=ms, color=P.BLUE, mec="white", mew=0.5)
        else:
            ax.plot([x], [bmax * 1.6], "o", ms=ms, mfc="none", mec=P.BLUE, mew=0.9)
    lim = N.censoring_limit(n, bmax)
    Bs = np.geomspace(XLIM[0], lim, 300)
    ax.plot(Bs, [N.predicted_crossing(B, n, bmax * 1.0001) for B in Bs], color=P.GREY, lw=0.9, ls=":")
    ax.axhline(bmax, color="#e6e5e1", lw=0.8, zorder=0)
    ax.axvline(lim, color="#e6e5e1", lw=0.8, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(2, bmax * 2.2)


def summary(name, rows):
    meas, pred = np.array([r["meas"] for r in rows]), np.array([r["pred"] for r in rows])
    both = np.isfinite(meas) & np.isfinite(pred)
    ratio = np.log10(meas[both] / pred[both])
    diff = np.concatenate([(r["A"] - r["A_model"])[np.isfinite(r["A"])] for r in rows])
    B = np.array([r["B"] for r in rows])
    return [name, len(rows), np.median(B[np.isfinite(B)]), int(np.isfinite(meas).sum()),
            int(np.isfinite(pred).sum()), int(both.sum()), np.median(ratio) if both.any() else "",
            int((np.isfinite(meas) == np.isfinite(pred)).sum()), np.median(np.abs(diff)), np.median(diff)]


def per_prompt(name, rows):
    f = lambda v: v if np.isfinite(v) else ""
    return [[name, r["prompt"], r["V"], r["n"], f(r["B"]), f(r["meas"]), f(r["pred"]),
             np.nanmax(r["A"]) if np.isfinite(r["A"]).any() else "", r["A_model"][-1]] for r in rows]


def main():
    a = S.arguments()
    hero = S.hero(a.data, "depth")
    if hero is not None:
        rows, bmax = join(a.out, hero)
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(P.WIDTH, 2.6), layout="constrained")
        P.style(ax, "noise scale $B_\\mathrm{simple}$ (rollouts)", "rollouts to E[cos] = 0.5")
        panel_a(ax, rows, bmax)
        fig.suptitle(S.title(hero), x=0.02, ha="left", fontsize=8)
        dot = dict(ls="none", marker="o", ms=4)
        ax.legend(handles=[plt.Line2D([], [], color=P.BLUE, label="measured crossing", **dot),
                           plt.Line2D([], [], mfc="none", mec=P.BLUE, label="not reached by $b_{\\max}$", **dot),
                           plt.Line2D([], [], color=P.GREY, lw=0.9, ls=":",
                                      label="prediction from $B_\\mathrm{simple}$")], loc="lower right")
        P.style(bx, "predicted from $B_\\mathrm{simple}$", "measured")
        for r in rows:
            ok = np.isfinite(r["A"])
            bx.plot(r["A_model"][ok], r["A"][ok], "-o", ms=2.2, lw=0.6, color=P.BLUE, alpha=0.6, mew=0)
        bx.plot([0, 1], [0, 1], color=P.GREY, lw=0.7, ls=":")
        bx.set_xlim(0, 1)
        bx.set_ylim(0, 1)
        P.save(fig, a.out / "s1q1_f4_noise_scale")

    grid = S.grid(a.data, "depth")
    fig, axes = plt.subplots(len(grid), 3, figsize=(P.WIDTH, 1.8 * len(grid)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    table, summ = [], []
    for r_, (_, cells) in enumerate(grid):
        for j, (_, path) in enumerate(cells):
            P.style(axes[r_, j])
            if path is None:
                continue
            rows, bmax = join(a.out, path)
            panel_a(axes[r_, j], rows, bmax, ms=3.2)
            table += per_prompt(path.stem, rows)
            summ.append(summary(path.stem, rows))
    S.label_grid(axes, grid, "depth")
    fig.supxlabel("noise scale $B_\\mathrm{simple}$ (rollouts)", fontsize=8)
    fig.supylabel("measured rollouts per prompt to E[cos] = 0.5", fontsize=8)
    P.save(fig, a.out / "s1q1_f4_noise_scale_grid", table,
           ["cell", "prompt", "pass_rate", "rollouts", "B_simple_rollouts", "n05_measured",
            "n05_predicted", "A_max_measured", "A_bmax_predicted"])
    P.table(a.out / "s1q1_f4_noise_scale_summary", summ,
                ["cell", "prompts", "median_B_simple", "measured_crossings", "predicted_crossings",
                 "both_cross", "median_log10_ratio_meas_over_pred", "prompts_agreeing_on_censoring",
                 "curve_median_abs_diff", "curve_bias_meas_minus_model"])


if __name__ == "__main__":
    main()
