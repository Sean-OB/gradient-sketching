"""Tables: does the group-mean baseline beat fixed baselines? Per-prompt reliability of estimators
that differ only in their baseline (analysis.baselines), median over prompts with both outcomes,
on the depth cells (16 prompts x 2,048 rollouts).

    tab_baselines         hero checkpoint, estimators x rollouts per prompt, both conventions
    tab_baselines_models  every checkpoint at the training group size (16 rollouts per prompt)
    tab_baselines_n05     rollouts per prompt at which the median prompt reaches E[cos] = 0.5:
                          read off the curve if it gets there, else extrapolated by a logistic in
                          log b with ceiling 1 ('extrapolated'; beyond 1e4 is only 'far beyond')
    baseline_reliability  every prompt, estimator and budget

    python -m figures.s1_baselines_tables --data data/mini --out results
"""
import argparse
from pathlib import Path

import numpy as np

from analysis import baselines as B
from gradgeom import load_cell
from gradgeom.plot import table

HERO = "qwen3-4b_step20_depth"
CELLS = [f"{m}_{s}_depth" for m in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-4b", "llama-3.1-8b-instruct")
         for s in ("base", "step20", "step90" if m.startswith("llama") else "step200")]
CONVENTIONS = ["a_cond", "a_uncond"]
CAP = 1e4


def results(data, name, out):
    """analysis.baselines.compute of one cell (None if absent), cached in <out>/cache."""
    path = Path(data, "cells", f"{name}.npz")
    if not path.exists():
        return None
    st = path.stat()
    cache = Path(out, "cache", f"baselines_{name}_{st.st_size}_{int(st.st_mtime)}.npz")
    if cache.exists():
        with np.load(cache) as z:
            r = {k: z[k] for k in z.files}
        r["estimators"] = [str(e) for e in r["estimators"]]
        return r
    r = B.compute(load_cell(path))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **{k: np.asarray(v) for k, v in r.items()})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mini")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    res = {c: results(a.data, c, out) for c in CELLS}
    res = {c: r for c, r in res.items() if r is not None}
    hero = res.get(HERO) or next(iter(res.values()))
    g = [int(b) for b in hero["budgets"]]
    table(out / "tab_baselines",
          [[w, B.LABEL[e]] + list(B.median_curve(hero, e, w)) for w in CONVENTIONS
           for e in B.SHOWN], ["convention", "estimator"] + [f"b={b}" for b in g])
    k16 = {c: list(r["budgets"]).index(16) for c, r in res.items() if 16 in r["budgets"]}
    table(out / "tab_baselines_models",
          [[w, B.LABEL[e]] + [B.median_curve(res[c], e, w)[k16[c]] for c in k16]
           for w in CONVENTIONS for e in B.SHOWN], ["convention", "estimator"] + list(k16))
    rows = []
    for c, r in res.items():
        for w in CONVENTIONS:
            for e in B.SHOWN:
                med = B.median_curve(r, e, w)
                bstar, kind = B.half_budget(r["budgets"], med)
                if kind == "extrapolated" and bstar > CAP:
                    kind = "extrapolated beyond 1e4"
                A = r[w][:, r["estimators"].index(e), -1]
                rows.append([c, w, e, bstar, kind, med[-1], int(np.isfinite(A).sum())])
    table(out / "tab_baselines_n05", rows, ["cell", "convention", "estimator", "b_star_rollouts",
                                            "kind", "median_A_at_largest_budget",
                                            "prompts_with_value"])
    rows = []
    for c, r in res.items():
        for p in range(len(r["prompt"])):
            for i, e in enumerate(r["estimators"]):
                for j, b in enumerate(r["budgets"]):
                    ac = r["a_cond"][p, i, j]
                    rows.append([c, int(r["prompt"][p]), r["V"][p], e, int(b),
                                 ac if np.isfinite(ac) else "", int(r["n_cond"][p, j]),
                                 r["a_uncond"][p, i, j]])
    table(out / "baseline_reliability", rows, ["cell", "prompt", "pass_rate", "estimator",
                                               "rollouts_per_prompt", "a_cond", "n_cond_draws",
                                               "a_uncond"])


if __name__ == "__main__":
    main()
