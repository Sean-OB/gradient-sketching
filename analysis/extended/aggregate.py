"""Aggregate the per-cell passes into the extended-analysis CSVs (items 0.1, 2.1, 2.2, 2.3, 2.4, 2.5, 4.1, 4.3).

    python aggregate.py <out root> <extended dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import reliability as R  # noqa: E402
from analysis import targets as T  # noqa: E402

root, dest = Path(sys.argv[1]), Path(sys.argv[2])
dest.mkdir(parents=True, exist_ok=True)
PAPER = SUPP / "paper" / "data"
LEGACY = {"qwen3-0.6b_base_breadth": "big_q06_base_breadth_d1024",
          "qwen3-0.6b_step200_breadth": "big_q06_l200_breadth_d1024",
          "qwen3-1.7b_base_breadth": "big_q17_base_breadth_d1024",
          "qwen3-1.7b_step200_breadth": "big_q17_l200_breadth_d1024",
          "qwen3-4b_base_breadth": "big_q4b_base_breadth_d2048",
          "qwen3-4b_step200_breadth": "big_q4b_l200_breadth_d2048",
          "llama-3.1-8b-instruct_base_breadth": "big_l8b_base_breadth",
          "llama-3.1-8b-instruct_step90_breadth": "big_l8b_l90_breadth"}
ORDER = list(LEGACY)
rng = np.random.default_rng(2026)


def read_prompts(d):
    rows = list(csv.DictReader(open(d / "prompts.csv")))
    f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", None) else np.nan
    return rows, f


def med(x):
    x = np.asarray(x, float)
    return float(np.median(x)) if len(x) else np.nan


def fmt(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "inf" if np.isinf(x) else f"{x:.6g}"


def write(name, header, rows):
    with open(dest / name, "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(fmt(v) if not isinstance(v, str) or "," not in v else f'"{v}"' for v in r) + "\n")


def censored_median(vals, limit):
    """Median of per-prompt crossings with not-reached = +inf; '>limit' when the median is censored."""
    v = np.where(np.isfinite(vals), vals, np.inf)
    m = np.median(v)
    return (f">{limit:g}" if np.isinf(m) else m), float(np.mean(~np.isfinite(vals)))


def noise_rows(kind):
    out21, out22, out23, out24 = [], [], [], []
    for d in sorted((root / kind).iterdir()):
        if not (d / "halves.npz").exists():
            continue
        rows, f = read_prompts(d)
        live = [r for r in rows if 0 < f(r, "V") < 1]
        B = np.array([f(r, "B") for r in live])
        n_unres = int(np.isinf(B).sum())
        cur = np.load(d / "curves.npz")
        bmax = float(cur["bmax"])
        g = cur["grid"][:-1]
        mc = np.nanmedian(cur["a_cond"][:, :-1], 0)
        mu = np.nanmedian(cur["a_uncond"][:, :-1], 0)
        obs_c, cens_c = censored_median(np.array([f(r, "cross_obs_cond") for r in live]), bmax)
        obs_u, cens_u = censored_median(np.array([f(r, "cross_obs_uncond") for r in live]), bmax)
        pred, cens_p = censored_median(np.array([f(r, "cross_pred") for r in live]), bmax)
        medcurve_c, medcurve_u = R.crossing(g, mc), R.crossing(g, mu)
        n = int(f(live[0], "n"))
        out21.append([d.name, len(rows), len(live), n_unres, n, med(B), med(B) / 3,
                      med(B[np.isfinite(B)]), med(B[np.isfinite(B)]) / 3, bmax,
                      obs_c, cens_c, obs_u, cens_u, pred, cens_p,
                      medcurve_c if np.isfinite(medcurve_c) else f">{bmax:g}",
                      medcurve_u if np.isfinite(medcurve_u) else f">{bmax:g}"])
        # 2.2 uncertainty on the median (inf convention), log10 scale
        boot = np.median(B[rng.integers(0, len(B), (10000, len(B)))], axis=1)
        h = np.load(d / "halves.npz")
        Bh = np.where(h["G2"] > 0, h["trS"] / np.where(h["G2"] > 0, h["G2"], 1), np.inf)  # (live, reps)
        hm = np.median(Bh, axis=0)
        m0 = med(B)
        lb = np.log10(boot[np.isfinite(boot)]) if np.isfinite(boot).all() else None
        lh = np.log10(hm) if np.isfinite(hm).all() else None
        sd_b = float(np.std(np.log10(boot), ddof=1)) if np.isfinite(boot).all() else np.inf
        sd_h = float(np.std(np.log10(hm), ddof=1)) if np.isfinite(hm).all() else np.inf
        sd = np.hypot(sd_b, sd_h)
        out22.append([d.name, len(B), m0, np.quantile(boot, .025), np.quantile(boot, .975), sd_b,
                      np.median(hm), np.quantile(hm, .025), np.quantile(hm, .975), sd_h,
                      float(np.mean(np.isinf(Bh))), m0 / 10 ** (1.96 * sd), m0 * 10 ** (1.96 * sd)])
        # 2.3 pool-size sensitivity
        for tag in ("half", "quarter"):
            Bs = np.array([f(r, f"B_first_{tag}") for r in live])
            have = np.isfinite(Bs) | np.isinf(Bs)
            Bs_live = np.where(np.isnan(Bs), np.inf, Bs)    # no estimand on the sub-pool -> inf
            ok = np.isfinite(B) & np.isfinite(Bs)
            rho = R.spearman(np.log(B[ok]), np.log(Bs[ok])) if ok.sum() > 3 else np.nan
            out23.append([d.name, tag, n // (2 if tag == "half" else 4), med(Bs_live),
                          float(np.mean(np.isinf(Bs_live))), int((~have).sum()), rho, int(ok.sum())])
        # 2.4 lower bound for unresolved prompts: trS / (G2 + 1.96 sd_half(G2))
        G2 = np.array([f(r, "G2") for r in live])
        tr = np.array([f(r, "trS") for r in live])
        sdg = np.std(h["G2"], axis=1, ddof=1)                 # half-sampling SE of the full-pool G2
        upper = G2 + 1.96 * sdg
        un = np.isinf(B)
        lb_ = np.where(upper > 0, tr / np.maximum(upper, 1e-300), np.inf)[un]
        m_res = med(B[np.isfinite(B)])
        out24.append([d.name, int(un.sum()), med(lb_) if un.any() else np.nan,
                      float(np.mean(lb_ > m0)) if un.any() else np.nan,
                      float(np.mean(lb_ > m_res)) if un.any() else np.nan,
                      int(np.isinf(lb_).sum()), m0, m_res])
    return out21, out22, out23, out24


H21 = ["cell", "prompts", "live_prompts", "unresolved", "rollouts_per_prompt",
       "median_Bq_inf", "median_Bq_over3_inf", "median_Bq_resolved_only", "median_Bq_over3_resolved_only",
       "bmax", "median_cross_obs_cond", "share_censored_obs_cond", "median_cross_obs_uncond",
       "share_censored_obs_uncond", "median_cross_pred", "share_censored_pred",
       "median_curve_cross_cond", "median_curve_cross_uncond"]
H22 = ["cell", "live_prompts", "median_Bq_inf", "boot_q025", "boot_q975", "boot_sd_log10",
       "halfsample_median_of_medians", "half_q025", "half_q975", "half_sd_log10",
       "half_share_unresolved", "combined95_lo", "combined95_hi"]
H23 = ["cell", "subpool", "rollouts", "median_Bq_inf", "share_unresolved_or_no_estimand",
       "no_estimand_on_subpool", "spearman_logB_vs_full", "n_both_resolved"]
H24 = ["cell", "unresolved", "median_lower_bound", "share_lb_above_median_inf",
       "share_lb_above_median_resolved", "lb_still_inf", "median_Bq_inf", "median_Bq_resolved_only"]
all21, all22, all23, all24 = [], [], [], []
for kind in ("breadth", "depth"):
    a, b, c, e = noise_rows(kind)
    all21 += a; all22 += b; all23 += c; all24 += e
write("item_2_1_noise_scale.csv", H21, all21)
write("item_2_2_median_uncertainty.csv", H22, all22)
write("item_2_3_pool_size.csv", H23, [r for r in all23 if "breadth" in r[0]])
write("item_2_4_unresolved_lower_bound.csv", H24, all24)

# ---- 0.1 and 4.1, 4.3 from the breadth target passes ----
p8 = {r["cell"]: r for r in csv.DictReader(open(PAPER / "s1q4_f5_noise_summary.csv"))}
p16 = {(r["cell"], r["target"]): r for r in csv.DictReader(open(PAPER / "s1q3_f2_grid.csv"))}
p17 = {(r["cell"], r["target_a"], r["target_b"]): r for r in csv.DictReader(open(PAPER / "s1q3_f1_grid.csv"))}
r01, r41, r43 = [], [], []
for cell in ORDER:
    d = root / "breadth" / cell
    if not (d / "targets_build.npz").exists():
        continue
    leg = LEGACY[cell]
    z = np.load(d / "targets_build.npz")
    nm = [str(x) for x in z["names"]]
    G, rel, nz = z["G"], z["reliability"], z["norms"]
    k = {n: i for i, n in enumerate(nm)}
    rows, f = read_prompts(d)
    B = np.array([f(r, "B") for r in rows if 0 < f(r, "V") < 1])
    mres = med(B[np.isfinite(B)])
    pp8 = p8.get(leg, {})
    pp16 = p16.get((leg, "GRPO"), {})
    pp17 = p17.get((leg, "GRPO", "pass@8"), {})
    r01.append([cell, "Table 8 median B_q (resolved only, as published)", float(pp8.get("B_p_median", "nan")), mres,
                mres / float(pp8.get("B_p_median", "nan")) - 1])
    r01.append([cell, "Table 8 live prompts", float(pp8.get("live_prompts", "nan")), len(B), np.nan])
    r01.append([cell, "Table 16 GRPO split-half", float(pp16.get("split_half_cosine", "nan")),
                rel[k["grpo"]], rel[k["grpo"]] - float(pp16.get("split_half_cosine", "nan"))])
    r01.append([cell, "Table 17 GRPO vs pass@8", float(pp17.get("cosine", "nan")), G[k["grpo"], k["passk:8"]],
                G[k["grpo"], k["passk:8"]] - float(pp17.get("cosine", "nan"))])
    # 4.1
    V = z["V"]
    Vl = V[(V > 0) & (V < 1)]
    ratio = (1 - (1 - Vl) ** 16) / (1 - (1 - Vl) ** 15)
    g = nz[k["grpo"]]
    r41.append([cell, G[k["maxrl:15"], k["maxrl:16"]], G[k["grpo"], k["maxrl:15"]], G[k["grpo"], k["maxrl:16"]],
                rel[k["maxrl:15"]], rel[k["maxrl:16"]], nz[k["maxrl:15"]] / g, nz[k["maxrl:16"]] / g,
                float(ratio.max()), float(np.median(ratio)), int(len(Vl))])
    # 4.3
    zc = np.load(d / "crosshalf.npz")
    tn = [str(x) for x in zc["tnames"]]
    pairs = [tuple(str(y) for y in p) for p in zc["pairs"]]
    relS = zc["rel"]                       # (nsplit, targets)
    for j, (x, y) in enumerate(pairs):
        ix, iy = tn.index(x), tn.index(y)
        cross_s = zc["cross"][:, j].mean(1)                       # per split, both orientations
        corr_s = cross_s / np.sqrt(np.clip(relS[:, ix] * relS[:, iy], 1e-12, None))
        rx, ry = relS[:, ix].mean(), relS[:, iy].mean()
        cr = zc["cross"][:, j].mean()
        corr = cr / np.sqrt(rx * ry) if rx * ry > 0 else np.nan
        lo = min(rx, ry)
        r43.append([cell, T.label(x), T.label(y), G[k[x], k[y]], float(zc["same_half"][:, j].mean()), cr,
                    cross_s.std(ddof=1) / np.sqrt(len(cross_s)), rx, ry, corr,
                    corr_s.std(ddof=1) / np.sqrt(len(corr_s)), lo < 0.1, lo < 0.2, lo < 0.3])
write("item_0_1_sanity.csv", ["cell", "quantity", "published", "reproduced", "difference"], r01)
write("item_4_1_maxrl_order.csv", ["cell", "cos_maxrl15_maxrl16", "cos_grpo_maxrl15", "cos_grpo_maxrl16",
                                   "splithalf_maxrl15", "splithalf_maxrl16", "norm_rel_grpo_maxrl15",
                                   "norm_rel_grpo_maxrl16", "max_weight_ratio_16_over_15",
                                   "median_weight_ratio_16_over_15", "live_prompts"], r41)
write("item_4_3_crosshalf.csv", ["cell", "target_x", "target_y", "cos_same_rollouts_full_pool",
                                 "cos_same_rollouts_half_pool", "cos_cross_half", "se_cross_half",
                                 "rel_x", "rel_y", "cos_corrected", "se_corrected_over_splits",
                                 "flag_rel_below_0.1", "flag_rel_below_0.2", "flag_rel_below_0.3"], r43)
print("done")

# ---- 2.8 pass-rate fit: log B = log kappa - log V(1-V), resolved prompts ----
def kfit(B, V):
    y = np.log(B) + np.log(V * (1 - V))
    k = np.median(B * V * (1 - V))          # the published definition (median over resolved prompts)
    lb = np.log(B)
    pred = np.log(k) - np.log(V * (1 - V))
    r2 = 1 - ((lb - pred) ** 2).sum() / ((lb - lb.mean()) ** 2).sum()
    return k, r2


r28, prod = [], {}
for cell in ORDER:
    d = root / "breadth" / cell
    if not (d / "prompts.csv").exists():
        continue
    rows, f = read_prompts(d)
    live = [r for r in rows if 0 < f(r, "V") < 1]
    B = np.array([f(r, "B") for r in live]); V = np.array([f(r, "V") for r in live])
    ok = np.isfinite(B)
    k, r2 = kfit(B[ok], V[ok])
    bs = [kfit(B[ok][i], V[ok][i])[0] for i in (rng.integers(0, ok.sum(), ok.sum()) for _ in range(2000))]
    P = B * V * (1 - V)
    prod[cell] = P
    pk = p8.get(LEGACY[cell], {})
    r28.append([cell, k, np.quantile(bs, .025), np.quantile(bs, .975), r2, float(pk.get("kappa", "nan")),
                float(pk.get("R2_logBq_vs_logBp", "nan")), np.median(P), np.median(P[np.isfinite(P)])])
r28b = []
for m, (b0, b1) in {"Qwen3-0.6B": ("qwen3-0.6b_base_breadth", "qwen3-0.6b_step200_breadth"),
                    "Qwen3-1.7B": ("qwen3-1.7b_base_breadth", "qwen3-1.7b_step200_breadth"),
                    "Qwen3-4B": ("qwen3-4b_base_breadth", "qwen3-4b_step200_breadth"),
                    "Llama-3.1-8B": ("llama-3.1-8b-instruct_base_breadth",
                                     "llama-3.1-8b-instruct_step90_breadth")}.items():
    if b0 not in prod or b1 not in prod:
        continue
    for conv, sel in (("inf", lambda x: x), ("resolved", lambda x: x[np.isfinite(x)])):
        x0, x1 = sel(prod[b0]), sel(prod[b1])
        ratio = np.median(x1) / np.median(x0)
        bs = [np.median(x1[rng.integers(0, len(x1), len(x1))]) / np.median(x0[rng.integers(0, len(x0), len(x0))])
              for _ in range(5000)]
        r28b.append([m, conv, np.median(x0), np.median(x1), ratio, np.quantile(bs, .025), np.quantile(bs, .975)])
write("item_2_8_kappa.csv", ["cell", "kappa", "lo95", "hi95", "R2_logB", "kappa_published", "R2_published",
                             "median_BV1mV_inf", "median_BV1mV_resolved"], r28)
write("item_2_8_residual_ratio.csv", ["model", "convention", "median_BV1mV_base", "median_BV1mV_final",
                                      "ratio_final_over_base", "lo95", "hi95"], r28b)
print("2.8 done")
