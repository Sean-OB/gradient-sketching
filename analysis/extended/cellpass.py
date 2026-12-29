"""One pass over a full-scale cell (breadth or depth) for items 0.1, 2.1-2.5, 4.1, 4.3.

    python cellpass.py <cell.npz> <outdir> [--halves 200] [--nsplit 32] [--draws 1024] [--skip-targets]

Reuses the released functions with their defaults:
  analysis.noise_scale.prompt_noise / predicted_crossing      (B_q per prompt)
  analysis.reliability.prompt_curve, budget_grid, estimand-style drop of b = n/2, crossing
  analysis.targets.build (seed 0), weights                      (Table 16, Figure 14; maxrl:15 added)
  analysis.targets.cross_half semantics (seed 0), per-split values recorded
Per-prompt Grams (float64) are cached under <outdir>/grams.npy for later items.
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import noise_scale as NS  # noqa: E402
from analysis import reliability as R  # noqa: E402
from analysis import targets as T  # noqa: E402
from gradgeom import load_cell  # noqa: E402

AGREE = T.PROMPT_WEIGHTING + ["pos_grpo", "neg_grpo"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def noise_from(G, c):
    r = NS.prompt_noise(G, c)
    return r["G2"], r["trS"], r["B"]


def halves_noise(G, c, reps, rng):
    """prompt_noise on `reps` random halves drawn without replacement (vectorized, same formula)."""
    n = len(c)
    h = n // 2
    idx = np.stack([rng.permutation(n)[:h] for _ in range(reps)])          # (reps, h)
    C = c[idx]                                                              # (reps, h)
    Wc = C - C.mean(1, keepdims=True)
    dg = np.diag(G)[idx]
    d = Wc * Wc * dg
    W = np.zeros((reps, n))
    np.put_along_axis(W, idx, Wc, axis=1)
    Tq = np.einsum("rn,rn->r", W @ G, W)
    g2 = (Tq - d.sum(1)) / (h * (h - 1))
    tr = h / (h - 1) * (d.mean(1) - Tq / h ** 2)
    return g2, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cell")
    ap.add_argument("out")
    ap.add_argument("--halves", type=int, default=200)
    ap.add_argument("--nsplit", type=int, default=32)
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--skip-targets", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log("load", a.cell)
    cell = load_cell(a.cell)
    log("loaded", cell.n, cell["sketch"].shape)
    man = cell.manifest
    plist = cell.prompts()
    c_all = np.asarray(cell["correct"], np.float64)

    # ---- per-prompt Grams (cached) ----
    gpath = out / "grams.npy"
    depth = len(plist[0][1])
    if gpath.exists():
        grams = np.load(gpath, mmap_mode="r")
    else:
        grams = np.lib.format.open_memmap(gpath.with_suffix(".tmp.npy"), "w+", np.float64,
                                          (len(plist), depth, depth))
        for k, (p, idx) in enumerate(plist):
            S = cell["sketch"][idx].astype(np.float64)
            grams[k] = S @ S.T
        grams.flush()
        del grams
        gpath.with_suffix(".tmp.npy").rename(gpath)
        grams = np.load(gpath, mmap_mode="r")
    log("grams done")

    # ---- noise scale, pool-size sensitivity, half-sampling, reliability curves ----
    rng_curve = np.random.default_rng(0)     # same stream as reliability.curves(seed=0)
    rng_half = np.random.default_rng(12345)
    grid = R.budget_grid(depth)
    gfig = grid[:-1]                          # estimand(): last budget (n/2) dropped
    bmax = float(gfig[-1])
    rows, Hg2, Htr, curves = [], [], [], []
    for k, (p, idx) in enumerate(plist):
        c = c_all[idx]
        G = np.asarray(grams[k])
        V = c.mean()
        row = {"prompt": int(p), "V": V, "n": len(c)}
        if 0 < V < 1:
            row["G2"], row["trS"], row["B"] = noise_from(G, c)
            for frac, tag in ((2, "half"), (4, "quarter")):
                m = len(c) // frac
                cc = c[:m]
                if 0 < cc.mean() < 1:
                    _, _, row[f"B_first_{tag}"] = noise_from(G[:m, :m], cc)
                else:
                    row[f"B_first_{tag}"] = np.nan          # no estimand on this sub-pool
                row[f"V_first_{tag}"] = cc.mean()
            g2h, trh = halves_noise(G, c, a.halves, rng_half)
            Hg2.append(g2h)
            Htr.append(trh)
            au, ac, pn, se = R.prompt_curve(G, c, grid, a.draws, rng_curve)
            curves.append((int(p), ac, au))
            row["cross_obs_cond"] = R.crossing(gfig, ac[:-1])
            row["cross_obs_uncond"] = R.crossing(gfig, au[:-1])
            row["cross_pred"] = NS.predicted_crossing(row["B"], len(c), bmax)
            row["A16_cond"] = float(np.interp(np.log(16), np.log(grid), ac)) if grid[0] <= 16 else np.nan
            row["A16_uncond"] = float(np.interp(np.log(16), np.log(grid), au)) if grid[0] <= 16 else np.nan
        rows.append(row)
        if k % 32 == 0:
            log("prompt", k)
    keys = sorted({k for r in rows for k in r})
    with open(out / "prompts.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join("" if (v := r.get(k)) is None else repr(float(v)) if not isinstance(v, int) else str(v)
                             for k in keys) + "\n")
    live = [r["prompt"] for r in rows if 0 < r["V"] < 1]
    np.savez(out / "halves.npz", prompt=np.array(live), G2=np.array(Hg2), trS=np.array(Htr))
    np.savez(out / "curves.npz", prompt=np.array([x[0] for x in curves]), grid=grid,
             a_cond=np.array([x[1] for x in curves]), a_uncond=np.array([x[2] for x in curves]),
             bmax=bmax)
    log("noise + curves done")
    if a.skip_targets:
        return

    # ---- targets.build (Table 16, Figure 14), with maxrl:15 added ----
    names = list(T.NAMES) + ["maxrl:15"]
    r = T.build(cell, names=names)
    np.savez(out / "targets_build.npz", names=np.array(names), G=r["G"], norms=r["norms"],
             reliability=r["reliability"], V=r["V"], depth=r["depth"])
    log("build done")

    # ---- cross_half, nsplit=32, all pairs among the targets of Figures 4, 14 and 15, plus maxrl:15 (Table 17) ----
    tnames = sorted(set(AGREE) | {"maxrl:15"})
    pairs = list(combinations(tnames, 2))
    Vpop = float(np.mean(cell["correct"]))
    data = [(c_all[idx], cell["sketch"][idx].astype(np.float64)) for _, idx in plist]
    rng = np.random.default_rng(0)
    rel = np.zeros((a.nsplit, len(tnames)))
    cross = np.zeros((a.nsplit, len(pairs), 2))
    same = np.zeros((a.nsplit, len(pairs)))
    for s in range(a.nsplit):
        perms = [rng.permutation(len(c)) for c, _ in data]
        A = np.zeros((len(tnames), data[0][1].shape[1]))
        B = np.zeros_like(A)
        for (c, X), pm in zip(data, perms):
            for h, acc in ((pm[: len(pm) // 2], A), (pm[len(pm) // 2:], B)):
                Vh = float(c[h].mean())
                W = np.stack([T.weights(nm, c[h], Vh, Vpop) for nm in tnames])
                acc += W @ X[h]
        nA = A / np.linalg.norm(A, axis=1, keepdims=True)
        nB = B / np.linalg.norm(B, axis=1, keepdims=True)
        CAB = nA @ nB.T
        CAA, CBB = nA @ nA.T, nB @ nB.T
        rel[s] = np.diag(CAB)
        for j, (x, y) in enumerate(pairs):
            i1, i2 = tnames.index(x), tnames.index(y)
            cross[s, j] = (CAB[i1, i2], CAB[i2, i1])
            same[s, j] = 0.5 * (CAA[i1, i2] + CBB[i1, i2])      # same-rollout cosine on half pools
        log("split", s)
    np.savez(out / "crosshalf.npz", tnames=np.array(tnames), pairs=np.array(pairs), rel=rel,
             cross=cross, same_half=same)
    log("all done")


if __name__ == "__main__":
    main()
