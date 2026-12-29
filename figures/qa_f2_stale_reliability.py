"""QA-F2: recovering the on-policy gradient from one-step-stale rollouts -- E[cos] with the
on-policy target against rollouts per prompt, per correction rule. Variance shows as a slow rise,
bias as a low plateau. Truncated token IS coincides with token IS and GSPO with no correction;
both are in the CSV. Also writes the summary numbers of the caption: the stale-vs-fresh lead and
its crossover, with every prompt left out in turn, and each rule's precision and asymptotic
alignment with leave-one-prompt-out intervals.

    python -m figures.qa_f2_stale_reliability --data data/mini --out results
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import stale as S
from gradgeom import load_cell
from gradgeom.plot import AQUA, BLUE, INK, ORANGE, save, style, table

ON, STALE = "qwen3-4b_step21", "qwen3-4b_step20_scored_step21"
DRAW = {S.ON: (INK, "--"), "none": (BLUE, "-"), "token_is": (ORANGE, "-"),
        "seq_ppo": (AQUA, "-")}
CONTRASTS = [("token_is", "none"), ("seq_is", "none"), ("seq_is_sampler", "seq_is"),
             ("seq_ppo", "seq_is"), ("gspo_clip", "gspo"), ("none", S.ON)]


def cells(data):
    return (load_cell(Path(data, "cells", f"{ON}.npz")),
            load_cell(Path(data, "cells", f"{STALE}.npz")))


def replay(data, out, ndraw=128, drop=()):
    """analysis.stale.run on the step-21 / step-20 pair, cached in <out>/cache."""
    paths = [Path(data, "cells", f"{n}.npz") for n in (ON, STALE)]
    key = "_".join(f"{p.stat().st_size}-{int(p.stat().st_mtime)}" for p in paths)
    key += f"_{ndraw}_" + "-".join(map(str, drop))
    cache = Path(out, "cache", f"stale_{key}.npz")
    if cache.exists():
        with np.load(cache) as z:
            arms = [str(x) for x in z["arms"]]
            return {"grid": z["grid"], "arms": arms, "n_prompts": int(z["n_prompts"]),
                    **{k: {a: z[f"{k}::{a}"] for a in arms} for k in ("cos", "self", "norm")}}
    res = S.run(*cells(data), ndraw=ndraw, drop=drop)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, grid=res["grid"], arms=np.array(res["arms"]), n_prompts=res["n_prompts"],
             **{f"{k}::{a}": res[k][a] for k in ("cos", "self", "norm") for a in res["arms"]})
    return res


def summary(res, folds, out):
    g = res["grid"]
    at = lambda b: int(np.argmin(abs(g - b)))
    rows = [["all prompts", "", S.lead(res)[at(64)], S.crossover(g, S.lead(res))]]
    rows += [["prompt left out", i, S.lead(f)[at(64)], S.crossover(g, S.lead(f))]
             for i, f in enumerate(folds)]
    table(out / "qa_stale_lead", rows, ["fold", "prompt_index", "lead_at_64", "crossover"])
    dec = {a: np.array(S.decompose(res, a)) for a in res["arms"]}
    jk = {a: S.jackknife([S.decompose(f, a) for f in folds]) for a in res["arms"]}
    table(out / "qa_stale_bias_precision",
          [[S.LABEL[a], dec[a][0], 1.96 * jk[a][0], dec[a][1], 1.96 * jk[a][1]]
           for a in res["arms"]],
          ["rule", "precision_b256", "ci95_halfwidth", "asymptotic_alignment", "ci95_halfwidth"])
    rows = []
    for x, y in CONTRASTS:
        d = dec[x] - dec[y]
        se = S.jackknife([np.subtract(S.decompose(f, x), S.decompose(f, y)) for f in folds])
        rows += [[f"{S.LABEL[x]} - {S.LABEL[y]}", q, d[k], d[k] - 1.96 * se[k], d[k] + 1.96 * se[k]]
                 for k, q in enumerate(("precision", "alignment"))]
    table(out / "qa_stale_contrasts", rows, ["contrast", "quantity", "difference", "lo95", "hi95"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ndraw", type=int, default=128)
    a = ap.parse_args()
    out = Path(a.out)
    res = replay(a.data, out, a.ndraw)
    g = res["grid"]
    fig, ax = plt.subplots(figsize=(3.8, 2.8))
    style(ax, "rollouts per prompt", "E[cos] with the on-policy gradient")
    rows = []
    for arm in res["arms"]:
        m, se = S.curve(res, arm)
        rows += [[S.LABEL[arm], int(b), v, e] for b, v, e in zip(g, m, se)]
        if arm in DRAW:
            c, ls = DRAW[arm]
            label = "token IS (± truncation)" if arm == "token_is" else S.LABEL[arm]
            ax.plot(g, m, ls, color=c, lw=1.2, marker="o", ms=2.8, mec="white", mew=0.5,
                    label=label)
    ax.set_xscale("log")
    ax.legend(fontsize=6, loc="upper left")
    ax.set_title("Qwen3-4B, one step stale", loc="left")
    save(fig, out / "qa_f2_stale_reliability", rows, ["arm", "rollouts_per_prompt", "E_cos", "SE"])
    folds = [replay(a.data, out, a.ndraw, drop=(i,)) for i in range(res["n_prompts"])]
    summary(res, folds, out)


if __name__ == "__main__":
    main()
