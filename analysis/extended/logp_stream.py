"""Items 1.4, 5.2, 6.1, 6.2 from the full-scale cells (small arrays only, except 6.2).

    python logp_stream.py <data root> <outdir>
"""
import json
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import noise_scale as NS  # noqa: E402
from analysis import reliability as R  # noqa: E402

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
FP8 = ("qwen3-1.7b", "llama")      # cells collected with an fp8 KV cache


def q(x):
    x = np.asarray(x, float)
    return dict(median=np.median(x), median_abs=np.median(np.abs(x)),
                p95=np.percentile(x, 95), p99=np.percentile(x, 99),
                p95_abs=np.percentile(np.abs(x), 95), p99_abs=np.percentile(np.abs(x), 99), n=len(x))


# ---- 1.4 and 6.1 ----
rows14, rows61 = [], []
for p in sorted((data / "cells").glob("*.npz")):
    z = np.load(p)
    man = json.loads(str(z["manifest"]))
    pr = z["prompt"]
    cnt = np.bincount(np.unique(pr, return_inverse=True)[1])
    streams = [k for k in z.files if k.startswith("sketch")]
    rows14.append([p.stem, len(cnt), int(cnt.min()), int(cnt.max()), len(pr), man.get("stream", ""),
                   ";".join(streams), man.get("sketch", ""), man.get("hash", ""),
                   man.get("generations", ""), man.get("collection", "")])
    if "logp_sample" not in z.files or "scored" in p.stem:
        continue
    d = z["logp_policy"].astype(float) - z["logp_sample"].astype(float)
    L = z["length"].astype(float)
    c = z["correct"].astype(bool)
    fp8 = any(t in p.stem for t in FP8)
    for split, m in (("all", np.ones_like(c)), ("success", c), ("failure", ~c)):
        for unit, v in (("sequence", d[m]), ("per_token", (d / np.maximum(L, 1))[m])):
            rows61.append([p.stem, fp8, split, unit, *q(v).values()])


def write(name, header, rows):
    with open(out / name, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6g}" if isinstance(x, (float, np.floating)) else str(x) for x in r)
                    + "\n")


write("item_1_4_cells.csv", ["cell", "prompts", "rollouts_min", "rollouts_max", "rows", "stream",
                             "sketch_arrays", "sketch_layout", "hash", "generations", "collection"],
      rows14)
write("item_6_1_logp_gap.csv", ["cell", "fp8_kv_cache", "outcome", "unit", "median", "median_abs",
                                "p95", "p99", "p95_abs", "p99_abs", "n"], rows61)

# ---- 5.2: sequence ratio in the stale cell ----
z = np.load(data / "cells" / "qwen3-4b_step20_scored_step21.npz")
lr = z["logp_policy"] - z["logp_prev"]
r = np.exp(lr)
rs = np.exp(z["logp_policy"] - z["logp_sample"])
rows52 = []
for name, v in (("r = exp(logp_policy - logp_prev)", r), ("r_s = exp(logp_policy - logp_sample)", rs),
                ("r^(1/L) (GSPO)", np.exp(lr / z["length"]))):
    pc = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    rows52.append([name, *pc, np.mean((v < 0.8) | (v > 1.2)), np.mean(v > 2), np.mean(v < 0.5),
                   np.mean(v > 1 + 3e-4) + np.mean(v < 1 - 3e-4)])
write("item_5_2_stale_ratio.csv", ["ratio", "p1", "p5", "p25", "p50", "p75", "p95", "p99",
                                   "share_outside_0.8_1.2", "share_above_2", "share_below_0.5",
                                   "share_outside_1pm3e-4"], rows52)

# ---- 6.2: IS vs raw stream on the fresh step-21 cell ----
z = np.load(data / "cells" / "qwen3-4b_step21.npz")
A = z["sketch"].astype(np.float64)
B = z["sketch_raw"].astype(np.float64)
c_all = z["correct"].astype(float)
pr = z["prompt"]
rc = np.einsum("ij,ij->i", A, B) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
rows62 = [["per-rollout cosine, median", np.median(rc)], ["per-rollout cosine, p5", np.percentile(rc, 5)],
          ["per-rollout cosine, p1", np.percentile(rc, 1)], ["per-rollout cosine, min", rc.min()]]
per = []
rng = {"is": np.random.default_rng(0), "raw": np.random.default_rng(0)}
for p in np.unique(pr):
    idx = np.flatnonzero(pr == p)
    c = c_all[idx]
    V = c.mean()
    if not 0 < V < 1:
        continue
    w = (c - V) / len(c)
    ga, gb = w @ A[idx], w @ B[idx]
    row = [int(p), V, ga @ gb / np.linalg.norm(ga) / np.linalg.norm(gb)]
    grid = R.budget_grid(len(c))
    for tag, S in (("is", A), ("raw", B)):
        G = S[idx] @ S[idx].T
        row.append(NS.prompt_noise(G, c)["B"])
        au, ac, _, _ = R.prompt_curve(G, c, grid, 1024, rng[tag])
        m_ = np.isfinite(ac)
        row.append(float(np.interp(np.log(16), np.log(grid[m_]), ac[m_])) if m_.sum() >= 2 else np.nan)
        row.append(float(np.interp(np.log(16), np.log(grid), au)))
    per.append(row)
per = np.array(per, float)
write("item_6_2_is_vs_raw_per_prompt.csv", ["prompt", "pass_rate", "cos_grpo_is_vs_raw", "B_is",
                                           "A16_is_cond", "A16_is_uncond", "B_raw", "A16_raw_cond", "A16_raw_uncond"], per.tolist())
rows62 += [["live prompts", len(per)], ["per-prompt GRPO cosine IS vs raw, median", np.nanmedian(per[:, 2])],
           ["per-prompt GRPO cosine IS vs raw, min", per[:, 2].min()],
           ["median B_q, IS stream", np.nanmedian(per[:, 3])], ["median B_q, raw stream", np.nanmedian(per[:, 6])],
           ["median A(16) cond, IS stream", np.nanmedian(per[:, 4])], ["median A(16) cond, raw stream", np.nanmedian(per[:, 7])],
           ["median A(16) uncond, IS stream", np.nanmedian(per[:, 5])], ["median A(16) uncond, raw stream", np.nanmedian(per[:, 8])]]
write("item_6_2_is_vs_raw_summary.csv", ["quantity", "value"], rows62)
print(open(out / "item_1_4_cells.csv").read())
print(open(out / "item_5_2_stale_ratio.csv").read())
print(open(out / "item_6_2_is_vs_raw_summary.csv").read())
