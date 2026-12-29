"""Items 2.6 and 2.9 on the depth cells (after cellpass.py has cached their Grams).

    python depth_post.py <data root> <out root> <extended dir> <cell name>...
"""
import csv
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import baselines as BL  # noqa: E402
from analysis import noise_scale as NS  # noqa: E402
from analysis import reliability as R  # noqa: E402

data, root, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cells = sys.argv[4:]
dest.mkdir(parents=True, exist_ok=True)
HOLD = [16, 32, 64, 128, 256]
FIXED = [0.0, 0.25, 0.5, 0.75, 1.0]
rng_boot = np.random.default_rng(7)


def fmt(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "inf" if np.isinf(x) else f"{x:.6g}"


def noise_with(G, c, a, g2):
    """tr Cov of a_i phi_i over g2 (the group-mean ||gbar||^2 estimate)."""
    n = len(c)
    d = a * a * np.diag(G)
    T = a @ G @ a
    tr = n / (n - 1) * (d.mean() - T / n ** 2)
    return tr / g2 if g2 > 0 else np.inf


def boot_ci(x, stat, B=2000):
    x = np.asarray(x)
    v = [stat(x[rng_boot.integers(0, len(x), len(x))]) for _ in range(B)]
    return np.quantile(v, .025), np.quantile(v, .975)


summ, hold_rows, hold_prompt, nb_rows = [], [], [], []
for name in cells:
    d = root / "depth" / name
    z = np.load(data / "cells" / f"{name}.npz")
    pr, cor = z["prompt"], z["correct"].astype(np.float64)
    ids = np.unique(pr)
    grams = np.load(d / "grams.npy", mmap_mode="r")
    cur = np.load(d / "curves.npz")
    cmap = {int(p): i for i, p in enumerate(cur["prompt"])}
    grid = cur["grid"][:-1]
    bmax = float(cur["bmax"])
    rng = np.random.default_rng(0)
    per = []
    for k, p in enumerate(ids):
        c = cor[pr == p]
        if not 0 < c.mean() < 1:
            continue
        G = np.asarray(grams[k])
        nz = NS.prompt_noise(G, c)
        A = cur["a_cond"][cmap[int(p)]][:-1]
        model = NS.model_curve(grid, nz["B"], len(c))
        meas, pred = R.crossing(grid, A), NS.predicted_crossing(nz["B"], len(c), bmax)
        # 2.9 noise scale under each baseline, same ||gbar||^2
        q = np.diag(G)
        bls = {"grpo": c.mean(), "minvar": (q @ c) / q.sum(), **{f"fixedv:{v:g}": v for v in FIXED}}
        Bb = {k_: noise_with(G, c, c - b, nz["G2"]) for k_, b in bls.items()}
        # 2.6 held-out: B from rollouts 0..511, reliability on 512..2047
        c1, c2 = c[:512], c[512:]
        if 0 < c1.mean() < 1 and 0 < c2.mean() < 1:
            B1 = NS.prompt_noise(G[:512, :512], c1)["B"]
            G2_ = G[512:, 512:]
            au, ac, _, _ = R.prompt_curve(G2_, c2, np.array(HOLD), 1024, rng)
            mod = NS.model_curve(np.array(HOLD), B1, len(c2)) if np.isfinite(B1) else np.zeros(len(HOLD))
            for b, x, y, u in zip(HOLD, ac, mod, au):
                hold_prompt.append([name, int(p), c.mean(), B1, b, x, u, y])
        per.append(dict(B=nz["B"], A=A, model=model, meas=meas, pred=pred, Bb=Bb))
    # 2.6 summary with intervals (resolved prompts for median B, as published)
    Bv = np.array([r["B"] for r in per])
    meas = np.array([r["meas"] for r in per]); pred = np.array([r["pred"] for r in per])
    both = np.isfinite(meas) & np.isfinite(pred)
    ratio = np.log10(meas[both] / pred[both])
    diffs = [(r["A"] - r["model"])[np.isfinite(r["A"])] for r in per]
    mad = lambda idx: np.median(np.abs(np.concatenate([diffs[i] for i in idx]))) if len(idx) else np.nan
    bias = lambda idx: np.median(np.concatenate([diffs[i] for i in idx])) if len(idx) else np.nan
    idx = np.arange(len(per))
    fin = Bv[np.isfinite(Bv)]
    summ.append([name, len(per), int(np.isinf(Bv).sum()), np.median(fin), *boot_ci(fin, np.median),
                 np.median(Bv), *boot_ci(Bv, np.median), int(np.isfinite(meas).sum()),
                 int(np.isfinite(pred).sum()), int(both.sum()),
                 np.median(ratio) if both.any() else np.nan,
                 *(boot_ci(ratio, np.median) if both.sum() > 1 else (np.nan, np.nan)),
                 int((np.isfinite(meas) == np.isfinite(pred)).sum()),
                 mad(idx), *boot_ci(idx, mad), bias(idx), *boot_ci(idx, bias)])
    # 2.9 median noise scale per baseline
    for b in per[0]["Bb"]:
        v = np.array([r["Bb"][b] for r in per])
        nb_rows.append([name, b, np.median(v), int(np.isinf(v).sum()), len(v)])
    print(name, "done", flush=True)


def write(fn, header, rows):
    with open(dest / fn, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(fmt(x) for x in r) + "\n")


write("item_2_6_noise_summary_with_ci.csv",
      ["cell", "prompts", "unresolved", "median_B_resolved", "lo95", "hi95", "median_B_inf", "lo95", "hi95",
       "measured_crossings", "predicted_crossings", "both_cross", "median_log10_meas_over_pred", "lo95", "hi95",
       "agree_on_censoring", "curve_median_abs_diff", "lo95", "hi95", "curve_bias_meas_minus_model", "lo95",
       "hi95"], summ)
write("item_2_6_heldout_per_prompt.csv",
      ["cell", "prompt", "pass_rate", "B_first512", "budget", "A_measured_cond_on_1536",
       "A_measured_uncond_on_1536", "A_predicted"], hold_prompt)
hp = np.array([[r[3], r[4], r[5], r[7]] for r in hold_prompt], float)
hold_sum = []
for name in cells:
    sel = np.array([r[0] == name for r in hold_prompt])
    for b in HOLD:
        s = sel & (hp[:, 1] == b) & np.isfinite(hp[:, 2])
        e = hp[s, 2] - hp[s, 3]
        hold_sum.append([name, b, int(s.sum()), np.median(hp[s, 2]) if s.any() else np.nan,
                         np.median(hp[s, 3]) if s.any() else np.nan,
                         np.median(e) if s.any() else np.nan, np.median(np.abs(e)) if s.any() else np.nan])
write("item_2_6_heldout_summary.csv", ["cell", "budget", "prompts", "median_A_measured", "median_A_predicted",
                                       "median_error", "median_abs_error"], hold_sum)

# 2.9 crossings from the paper's own per-prompt baseline reliabilities (no extrapolation)
rows = list(csv.DictReader(open(SUPP / "paper" / "data" / "baseline_reliability.csv")))
cross_rows = []
by = {}
for r in rows:
    by.setdefault((r["cell"], r["estimator"]), []).append(r)
for (cell, e), rs in sorted(by.items()):
    if e not in BL.SHOWN:
        continue
    budgets = sorted({int(r["rollouts_per_prompt"]) for r in rs})
    for conv in ("a_cond", "a_uncond"):
        med = []
        for b in budgets:
            v = [float(r[conv]) for r in rs if int(r["rollouts_per_prompt"]) == b and r[conv] != ""]
            med.append(np.median(v) if v else np.nan)
        x = BL.measured_cross(np.array(budgets), np.array(med))
        cross_rows.append([cell, e, conv, x if np.isfinite(x) else f"not reached within {budgets[-1]}",
                           med[-1], budgets[-1]])
write("item_2_9_baseline_crossings.csv", ["cell", "estimator", "convention", "observed_crossing",
                                          "median_A_at_largest_budget", "largest_budget"], cross_rows)
write("item_2_9_baseline_noise_scale.csv", ["cell", "baseline", "median_noise_scale_inf", "unresolved",
                                            "prompts"], nb_rows)
