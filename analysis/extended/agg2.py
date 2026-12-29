"""Items 3.1 and 4.4.

    python agg2.py <out root> <extended dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

root, dest = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(31)


def fmt(x):
    if isinstance(x, str):
        return f'"{x}"' if "," in x else x
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "" if np.isnan(x) else ("inf" if np.isinf(x) else f"{x:.6g}")


def write(fn, header, rows):
    with open(dest / fn, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) for x in r) + "\n")


# ---- 3.1 ----
r31, r31b = [], []
for f in sorted((root / "baselines").glob("*.npz")):
    z = np.load(f)
    est = [str(e) for e in z["estimators"]]
    bud = list(z["budgets"])
    for conv in ("a_cond", "a_uncond"):
        A = z[conv]                                   # (prompts, est, budgets)
        for i, e in enumerate(est):
            row = [f.stem, conv, "fixedv:pooled" if e.startswith("fixedv:") and e not in
                   ("fixedv:0", "fixedv:0.25", "fixedv:0.5", "fixedv:0.75", "fixedv:1") else e, len(A)]
            for j, b in enumerate(bud):
                col = A[:, i, j]
                col = col[np.isfinite(col)]
                bs = np.median(col[rng.integers(0, len(col), (10000, len(col)))], axis=1)
                row += [np.median(col), np.quantile(bs, .025), np.quantile(bs, .975)]
            r31.append(row)
        j16 = bud.index(16)
        g = A[:, est.index("grpo"), j16]
        for i, e in enumerate(est):
            if not e.startswith("fixedv:"):
                continue
            x = A[:, i, j16]
            ok = np.isfinite(g) & np.isfinite(x)
            r31b.append([f.stem, conv, e if e in ("fixedv:0", "fixedv:0.25", "fixedv:0.5", "fixedv:0.75",
                                                  "fixedv:1") else f"pooled ({e[7:]})",
                         int(ok.sum()), float(np.mean(g[ok] >= x[ok]))])
write("item_3_1_baselines_breadth.csv",
      ["cell", "convention", "estimator", "prompts", "median_b8", "lo95", "hi95", "median_b16", "lo95",
       "hi95", "median_b32", "lo95", "hi95"], r31)
write("item_3_1_grpo_vs_fixed_at16.csv", ["cell", "convention", "fixed_baseline", "prompts",
                                          "share_grpo_at_least_as_reliable"], r31b)

# ---- 4.4 ----
W = {"grpo": lambda V: np.ones_like(V), "grpo_std": lambda V: 1 / np.sqrt(V * (1 - V)),
     "passk:2": lambda V: (1 - V), "passk:4": lambda V: (1 - V) ** 3, "passk:8": lambda V: (1 - V) ** 7,
     "allk:2": lambda V: V, "maxrl:15": lambda V: (1 - (1 - V) ** 15) / V,
     "maxrl:16": lambda V: (1 - (1 - V) ** 16) / V, "maxrl:inf": lambda V: 1 / V}
r44 = []
for d in sorted((root / "breadth").iterdir()):
    if not (d / "crosshalf.npz").exists():
        continue
    rows = list(csv.DictReader(open(d / "prompts.csv")))
    live = [r for r in rows if 0 < float(r["V"]) < 1]
    pid = np.array([int(r["prompt"]) for r in live])
    V = np.array([float(r["V"]) for r in live])
    G2 = np.array([float(r["G2"]) for r in live])
    B = np.array([float(r["B"]) for r in live])
    n = float(live[0]["n"])
    cur = np.load(d / "curves.npz")
    at = {int(p): i for i, p in enumerate(cur["prompt"])}
    rel_emp = np.array([cur["a_uncond"][at[p]][-1] for p in pid])          # b = n/2 against n/2
    rel_mod = np.where(np.isfinite(B), 1 / (1 + 2 * B / n), 0.0)
    zc = np.load(d / "crosshalf.npz")
    tn = [str(x) for x in zc["tnames"]]
    zb = np.load(d / "targets_build.npz")
    bn = [str(x) for x in zb["names"]]
    for t, w in W.items():
        u = w(V) ** 2 * np.clip(G2, 0, None)
        pe = u.sum() / (u / np.clip(rel_emp, 1e-6, None)).sum()
        pm = u.sum() / (u / np.clip(rel_mod, 1e-6, None)).sum()
        meas32 = zc["rel"][:, tn.index(t)].mean() if t in tn else np.nan
        meas1 = zb["reliability"][bn.index(t)] if t in bn else np.nan
        r44.append([d.name, t, pe, pm, meas32, meas1])
write("item_4_4_predicted_reliability.csv",
      ["cell", "target", "predicted_from_empirical_prompt_reliability", "predicted_from_noise_model",
       "measured_mean_32_splits", "measured_one_split_paper"], r44)
print("ok")
