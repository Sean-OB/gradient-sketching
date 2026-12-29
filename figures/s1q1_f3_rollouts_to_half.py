"""S1-Q1-F3: rollouts a prompt needs to reach E[cos] = 0.5, and reliability against pass rate.

Hero: (a) every prompt's crossing budget, sorted, prompts that never reach 0.5 drawn open past the
measured range; (b) reliability at the largest budget against pass rate, same encoding; the
correlations of (b) go to `_stats.csv`. Grid: one strip of crossing budgets per depth checkpoint.
Both conventions (`_uncond`: a degenerate half counts as 0).

    python -m figures.s1q1_f3_rollouts_to_half --data data/mini --out results
"""
import matplotlib.pyplot as plt
import numpy as np

from analysis import reliability as R
from figures import _s1 as S
from figures.s1q1_f1_reliability_curves import CONVENTIONS, reliability
from gradgeom.plot import BLUE, GREY, save, style, table

PAD = 2.2          # censored prompts are drawn this factor past the largest budget
LIGHT = "#e6e5e1"


def crossings(d):
    return np.array([R.crossing(d["grid"], a) for a in d["A"]])


def censor_axis(axis, set_lim, bmax):
    pin = bmax * PAD
    set_lim(1.6, pin * 1.25)
    ticks = [t for t in (2, 8, 32, 128, 512) if t <= bmax] + [pin]
    axis.set_ticks(ticks, [f"{t:g}" for t in ticks[:-1]] + [f"> {bmax:g}"])
    axis.set_minor_locator(plt.NullLocator())
    return pin


def dots(ax, x, y, filled):
    ax.plot(x[filled], y[filled], "o", ms=3.4, color=BLUE, mec="white", mew=0.5)
    ax.plot(x[~filled], y[~filled], "o", ms=3.4, mfc="white", mec=BLUE, mew=0.9)


def hero(a, which, suf):
    path = S.hero(a.data, "depth")
    if path is None:
        return
    d = R.estimand(reliability(a.out, path), which)
    c, V, A = crossings(d), d["pass_rate"], d["A"][:, -1]
    ok, bmax = np.isfinite(c), float(d["grid"][-1])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1, 1.15]},
                                 layout="constrained")
    ax.set_xscale("log")
    pin = censor_axis(ax.xaxis, ax.set_xlim, bmax)
    order = np.argsort(np.where(ok, c, np.inf), kind="stable")
    dots(ax, np.where(ok, c, pin)[order], np.arange(len(c))[::-1].astype(float), ok[order])
    ax.axvline(bmax, color=LIGHT, lw=0.8)
    ax.set_yticks([])
    style(ax, "rollouts to reach E[cos] = 0.5", "prompts, sorted")
    ax.set_title(S.title(path), loc="left")
    fin = np.isfinite(A)
    dots(bx, V[fin], A[fin], ok[fin])
    bx.axhline(0.5, color=GREY, lw=0.7, ls=":")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    style(bx, "pass rate", f"E[cos] at {int(bmax)} rollouts")
    save(fig, a.out / f"s1q1_f3_rollouts_to_half{suf}",
         [[path.stem, int(p), "" if np.isnan(x) else x, v, y] for p, x, v, y in zip(d["prompt"], c, V, A)],
         ["cell", "prompt", "rollouts_to_0.5", "pass_rate", "reliability_at_max_budget"])
    x = V * (1 - V)
    table(a.out / f"s1q1_f3_rollouts_to_half{suf}_stats",
          [[path.stem, int(fin.sum()), R.pearson(V[fin], A[fin]), R.pearson(x[fin], A[fin]),
            R.spearman(x[fin], A[fin])]],
          ["cell", "prompts", "pearson_pass_rate", "pearson_V(1-V)", "spearman_V(1-V)"])


def grid(a, which, suf):
    cells = [(m, s, p) for m, row in S.grid(a.data, "depth") for s, p in row if p is not None]
    res = {p: R.estimand(reliability(a.out, p), which) for _, _, p in cells}
    bmax = max(float(d["grid"][-1]) for d in res.values())
    fig, ax = plt.subplots(figsize=(5.6, 2.7), layout="constrained")
    ax.set_yscale("log")
    pin = censor_axis(ax.yaxis, ax.set_ylim, bmax)
    rng = np.random.default_rng(0)
    x, last, ticks, groups, rows = 0.0, None, [], {}, []
    for model, stage, path in cells:
        c = crossings(res[path])
        ok = np.isfinite(c)
        if last is not None and model != last:
            x += 0.7
        groups.setdefault(model, []).append(x)
        last = model
        dots(ax, x + rng.uniform(-0.18, 0.18, len(c)), np.where(ok, c, pin), ok)
        ticks.append((x, stage))
        rows.append([path.stem, int(ok.sum()), len(c), np.median(c[ok]) if ok.any() else "",
                     int(res[path]["grid"][-1])])
        x += 1
    ax.axhline(bmax, color=LIGHT, lw=0.8)
    ax.set_xticks([t for t, _ in ticks], [s.replace(" ", "\n") for _, s in ticks], fontsize=6)
    ax.set_xlim(-0.6, x - 0.4)
    ax.tick_params(axis="x", length=0)
    for m, xs in groups.items():
        ax.text(np.mean(xs), -0.2, m, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7)
    style(ax, None, "rollouts to reach E[cos] = 0.5")
    save(fig, a.out / f"s1q1_f3_rollouts_to_half{suf}_grid", rows,
         ["cell", "prompts_reaching_0.5", "prompts", "median_crossing_of_those", "max_budget"])


def main():
    a = S.arguments()
    for which, suf in CONVENTIONS:
        hero(a, which, suf)
        grid(a, which, suf)


if __name__ == "__main__":
    main()
