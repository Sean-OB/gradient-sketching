"""S1-Q2-F3: E[cos] between a multi-prompt GRPO estimate and the held-out population gradient,
against total rollouts, at a fixed number of rollouts per prompt (4, 16, 64): three rows of the
allocation surface (analysis.allocation.surface), a Monte Carlo over random designs and random
target halvings.

    python -m figures.s1q2_f3_multiprompt --data data/mini --out results [--designs 400]

--designs is per target halving; there are 6 halvings.
"""
import matplotlib.pyplot as plt

from analysis import allocation as A
from figures import _s1 as S
from gradgeom import plot as P

ROLLOUTS = (4, 16, 64)
COLOURS = (P.BLUE, P.ORANGE, P.AQUA)


def surface(out, path, designs):
    return S.cached(out, f"multiprompt{designs}",
                    lambda c: A.surface(c, designs=designs, rollouts=ROLLOUTS), path)


def draw(ax, m, name):
    rows = []
    for k, br in enumerate(m["rollouts"]):
        ok = (m["n"][:, k] > 0) & (m["Z"][:, k] > 0)
        b = m["prompts"][ok] * br
        ax.plot(b, m["Z"][ok, k], "-o", color=COLOURS[k], ms=2.6, lw=1.0,
                mec="white", mew=0.5, label=f"{br} rollouts/prompt")
        rows += [[name, int(x), int(br), z, s]
                 for x, z, s in zip(b, m["Z"][ok, k], m["SE"][ok, k])]
    ax.set_xscale("log")
    ax.set_yscale("log")
    return rows


def main():
    a = S.arguments(designs=400)
    header = ["cell", "budget", "rollouts_per_prompt", "E_cos", "SE"]
    hero = S.hero(a.data, "breadth")
    if hero is not None:
        fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
        P.style(ax, "total rollouts", "E[cos] to population gradient")
        rows = draw(ax, surface(a.out, hero, a.designs), hero.stem)
        ax.legend(loc="upper left")
        ax.set_title(S.title(hero), loc="left")
        P.save(fig, a.out / "s1q2_f3_multiprompt", rows, header)

    grid = S.grid(a.data, "breadth")
    if not grid:
        return
    fig, axes = plt.subplots(len(grid), 2, figsize=(P.WIDTH, 1.8 * len(grid)), sharex=True, sharey=True,
                             squeeze=False, layout="constrained")
    table = []
    for i, (_, cells) in enumerate(grid):
        for j, (_, path) in enumerate(cells):
            P.style(axes[i, j])
            if path is not None:
                table += draw(axes[i, j], surface(a.out, path, a.designs), path.stem)
    S.label_grid(axes, grid, "breadth", title_all=True)
    lo = min(r[3] for r in table)
    axes[0, 0].set_ylim(lo * 0.8, 1)
    P.log_ticks(axes[0, 0].yaxis, lo * 0.8, 1)
    fig.supxlabel("total rollouts", fontsize=8)
    fig.supylabel("E[cos] to population gradient", fontsize=8)
    fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", ms=3, label=f"{br} rollouts/prompt")
                        for c, br in zip(COLOURS, ROLLOUTS)], loc="outside upper center", ncol=3)
    P.save(fig, a.out / "s1q2_f3_multiprompt_grid", table, header)


if __name__ == "__main__":
    main()
