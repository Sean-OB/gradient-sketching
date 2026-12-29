"""S1 Q1/Q2 tables as CSV, from the same computations as the figures.

    s1_reliability_budget      median-prompt E[cos] at the powers-of-two budgets (256 draws), both
                               conventions, with quartiles and prompt counts, every depth checkpoint
    s1_rollouts_to_half        prompts whose own curve reaches 0.5; median E[cos] at the largest
                               budget; where the median curve crosses 0.5 (measured, or extrapolated
                               by a sigmoid in log b with ceiling 1)
    s1_reliability_per_prompt  every prompt's curve on the geometric grid (1,024 draws)
    s1_coherence               cross-prompt cosines: mean, sd, share positive, every breadth checkpoint

    python -m figures.s1_tables --data data/mini --out results
"""
import numpy as np

from analysis import prompts as Q
from analysis import reliability as R
from figures import _s1 as S
from figures.s1q1_f1_reliability_curves import reliability
from figures.s1q1_f2_violins import reliability_pow2
from figures.s1q2_f1_gram_heatmap import gradients
from gradgeom.plot import table


def budget_rows(out, path):
    rows = []
    for which in ("a_cond", "a_uncond"):
        d = R.estimand(reliability_pow2(out, path), which)
        for j, b in enumerate(d["grid"]):
            col = d["A"][:, j][np.isfinite(d["A"][:, j])]
            rows.append([path.stem, which, int(b), np.median(col), np.percentile(col, 25),
                         np.percentile(col, 75), len(col), len(d["A"])])
    return rows


def half_row(out, path):
    d = R.estimand(reliability(out, path))
    med = np.nanmedian(d["A"], 0)
    reach = np.isfinite([R.crossing(d["grid"], x) for x in d["A"]])
    b, extrapolated = R.median_crossing(d["grid"], med)
    return [path.stem, int(reach.sum()), len(d["A"]), med[-1], int(d["grid"][-1]),
            "" if np.isnan(b) else b, int(extrapolated)]


def per_prompt_rows(out, path):
    res = reliability(out, path)
    rows = []
    for i, p in enumerate(res["prompt"]):
        V = res["pass_rate"][i]
        for j, g in enumerate(res["grid"]):
            ac = res["a_cond"][i, j]
            rows.append([path.stem, int(p), V, int(res["depth"]), int(g), "" if np.isnan(ac) else ac,
                         res["a_uncond"][i, j], res["p_nondeg"][i, j], res["se"][i, j], int(0 < V < 1),
                         int(j < len(res["grid"]) - 1)])
    return rows


def coherence_row(out, path):
    d = gradients(out, path)
    s = Q.coherence(Q.cosines(d["g"]))
    return [path.stem, len(d["V"]), int(d["n_all"]), int(d["depth"]), s["mean"], s["median"], s["sd"],
            s["frac_positive"], d["g"].shape[1]]


def main():
    a = S.arguments()
    depth = [p for _, row in S.grid(a.data, "depth") for _, p in row if p is not None]
    breadth = [p for _, row in S.grid(a.data, "breadth") for _, p in row if p is not None]
    table(a.out / "s1_reliability_budget", [r for p in depth for r in budget_rows(a.out, p)],
          ["cell", "convention", "rollouts_per_prompt", "median", "p25", "p75", "prompts_with_value",
           "prompts_with_estimand"])
    table(a.out / "s1_rollouts_to_half", [half_row(a.out, p) for p in depth],
          ["cell", "prompts_reaching_0.5", "prompts_with_estimand", "median_A_at_max_budget",
           "max_budget", "median_curve_crosses_0.5_at", "extrapolated"])
    table(a.out / "s1_reliability_per_prompt", [r for p in depth for r in per_prompt_rows(a.out, p)],
          ["cell", "prompt", "pass_rate", "pool_rollouts", "rollouts_per_prompt", "a_cond", "a_uncond",
           "p_nondeg", "se_uncond", "has_estimand", "in_figures"])
    table(a.out / "s1_coherence", [coherence_row(a.out, p) for p in breadth],
          ["cell", "prompts_with_both_outcomes", "prompts", "rollouts_per_prompt", "mean_cos",
           "median_cos", "sd_cos", "frac_positive", "sketch_width"])


if __name__ == "__main__":
    main()
