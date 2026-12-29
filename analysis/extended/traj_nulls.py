"""Data-driven nulls and step statistics of one full-scale trace (Tables 18 and 19, Appendix H), in
parts 7.2-7.10; part 7.4 writes <trace>_lagcos.csv, shipped as paper/data/extended/item_7_4_lagcos_*.csv.

    python traj_nulls.py <trace.npz> <outdir> [--draws 1000]

Null construction (7.2). From the recorded g_v stream (g / sqrt(v_hat), flat sketch), flip signs,
pass through Adam's first moment with beta1 = 0.9 and bias correction 1 / (1 - beta1^t), scale
by the recorded lr: step_t = -lr_t * m_hat_t. R and the growth exponent use
analysis.trajectory.straight_line_ratio / growth_exponent on those steps (lengths from the sketch,
since an exact norm of a synthetic step does not exist). The same pipeline on the unflipped stream
gives R_recon, the like-for-like data value; R_paper is analysis.trajectory.summary on the recorded
upd stream with exact lengths (the paper's number).
Everything is linear in the sign vector, so a draw costs two T x T products with the step Gram.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import trajectory as tj  # noqa: E402
from gradgeom import load_trace  # noqa: E402

B1 = 0.9
WARM = 160


def ema_matrix(lr, b1=B1):
    """K[t, s] = lr_t (1 - b1) b1^(t - s) / (1 - b1^(t+1)) for s <= t (bias-corrected EMA, scaled)."""
    T = len(lr)
    t = np.arange(T)
    E = np.tril(b1 ** (t[:, None] - t[None, :]).clip(0)) * (1 - b1)
    E = np.where(t[:, None] >= t[None, :], E, 0.0)
    return lr[:, None] * E / (1 - b1 ** (t[:, None] + 1))


def stats_from_gram(K, Gx, sig):
    """R and growth exponent of steps S = K diag(sig) X from Gx = X X^T (sign vectors sig: (d, T))."""
    out_R, out_a = [], []
    T = K.shape[0]
    Lk = np.cumsum(K, axis=0)                           # rows: P_t = sum_{u<=t} S_u
    tt = np.arange(1, T + 1)
    m = tt >= max(5, T // 10)
    for s in sig:
        M = K * s[None, :]
        MG = M @ Gx
        ss = np.einsum("ij,ij->", MG, M)                # sum_t ||S_t||^2
        P = Lk * s[None, :]
        PG = P @ Gx
        pn = np.sqrt(np.maximum(np.einsum("ij,ij->i", PG, P), 0))
        out_R.append(pn[-1] / np.sqrt(ss))
        out_a.append(np.polyfit(np.log(tt[m]), np.log(pn[m]), 1)[0])
    return np.array(out_R), np.array(out_a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=0, help="horizon (0: the paper's, min(T, 1600))")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = load_trace(a.trace)
    info = tr.manifest.info
    k = info["steps_per_batch"]
    T = a.steps or min(tr.steps, 1600)
    rng = np.random.default_rng(0)
    res = {"trace": Path(a.trace).stem, "T": T}

    # paper's R (exact lengths, recorded upd)
    s_paper = tj.summary(tj.steps(tr), T)
    res["R_paper"], res["alpha_paper"] = s_paper["straight_line"], s_paper["alpha"]

    lr = tr["lr"][:T].astype(np.float64)
    Xv = tr["g_v"][:T].astype(np.float64)
    Gx = Xv @ Xv.T
    K = ema_matrix(lr)
    one = np.ones((1, T))
    R0, a0 = stats_from_gram(K, Gx, one)
    res["R_recon"], res["alpha_recon"] = float(R0[0]), float(a0[0])

    # 7.3: EMA of the unflipped g_v against the recorded upd, per step
    mh = (K / lr[:, None]) @ Xv                          # bias-corrected first moment, sketch space
    U = tr["upd"][:T].astype(np.float64)
    cs = np.einsum("ij,ij->i", mh, U) / np.linalg.norm(mh, axis=1) / np.linalg.norm(U, axis=1)
    nr = np.linalg.norm(mh, axis=1) / np.linalg.norm(U, axis=1)
    w = slice(WARM, T)
    res["ema_vs_upd"] = {"cos_median": float(np.median(cs[w])), "cos_p5": float(np.percentile(cs[w], 5)),
                         "norm_ratio_median": float(np.median(nr[w])),
                         "norm_ratio_p5": float(np.percentile(nr[w], 5)),
                         "norm_ratio_p95": float(np.percentile(nr[w], 95))}

    # 7.2 nulls
    nulls = {}
    sig_a = rng.choice([-1.0, 1.0], size=(a.draws, T))
    nb = -(-T // k)
    sig_b = np.repeat(rng.choice([-1.0, 1.0], size=(a.draws, nb)), k, axis=1)[:, :T]
    nulls["a_step_sign"] = stats_from_gram(K, Gx, sig_a)
    nulls["b_batch_sign"] = stats_from_gram(K, Gx, sig_b)
    Rc, ac = [], []
    for _ in range(a.draws):
        pi = rng.permutation(T)
        r_, a_ = stats_from_gram(K, Gx[np.ix_(pi, pi)], one)
        Rc.append(r_[0]); ac.append(a_[0])
    nulls["c_permute"] = (np.array(Rc), np.array(ac))
    res["nulls"] = {}
    for nm, (Rn, an) in nulls.items():
        res["nulls"][nm] = {"R_mean": float(Rn.mean()), "R_q025": float(np.quantile(Rn, .025)),
                            "R_q975": float(np.quantile(Rn, .975)),
                            "share_ge_R_recon": float((Rn >= res["R_recon"]).mean()),
                            "share_ge_R_paper": float((Rn >= res["R_paper"]).mean()),
                            "alpha_mean": float(an.mean()), "alpha_q025": float(np.quantile(an, .025)),
                            "alpha_q975": float(np.quantile(an, .975))}
    np.savez(out / f"{res['trace']}_nulls.npz", **{f"{k_}_R": v[0] for k_, v in nulls.items()},
             **{f"{k_}_alpha": v[1] for k_, v in nulls.items()})

    # 7.5 horizons, with and without the warmup
    hz = []
    for H in (400, 800, 1200, 1600):
        if H > tr.steps:
            continue
        for skip in (0, WARM):
            if H - skip < 50:
                continue
            sl = slice(skip, H)
            Kh = ema_matrix(tr["lr"][:H].astype(np.float64))[sl, :H]
            Xh = tr["g_v"][:H].astype(np.float64)
            Gh = Xh @ Xh.T
            # steps skip..H-1 (the EMA still sees the earlier gradients)
            Rd, _ = stats_from_gram(Kh, Gh, np.ones((1, H)))
            Rn, _ = stats_from_gram(Kh, Gh, rng.choice([-1.0, 1.0], size=(200, H)))
            Sp = tj.steps(tr)[skip:H]
            hz.append({"horizon": H, "skip": skip, "R_paper": tj.straight_line_ratio(Sp),
                       "R_recon": float(Rd[0]), "null_a_mean": float(Rn.mean()),
                       "null_a_q025": float(np.quantile(Rn, .025)),
                       "null_a_q975": float(np.quantile(Rn, .975))})
    res["horizons"] = hz

    # 7.6 power: constant direction u added at relative size s to the sign-flipped g_v stream
    u = rng.standard_normal(Xv.shape[1]); u /= np.linalg.norm(u)
    nx = np.linalg.norm(Xv, axis=1)
    pw = []
    for s in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2):
        Rs = []
        for _ in range(100):
            sg = rng.choice([-1.0, 1.0], size=T)
            Y = sg[:, None] * Xv + s * nx[:, None] * u[None, :]
            Rs.append(tj.straight_line_ratio(K @ Y))
        pw.append({"s": s, "T_times_s": T * s, "R_mean": float(np.mean(Rs)),
                   "R_sd": float(np.std(Rs))})
    res["power"] = pw
    excess = res["R_recon"] - res["nulls"]["a_step_sign"]["R_mean"]
    ss_ = np.array([p["s"] for p in pw]); rr = np.array([p["R_mean"] for p in pw])
    target = res["nulls"]["a_step_sign"]["R_mean"] + excess
    res["power_s_matching_R_recon"] = float(np.interp(target, rr, ss_)) if rr[-1] >= target else None

    # 7.8 sketch-only SE on R: random re-foldings of the per-group update sketch to the flat width
    D = tr["upd_grp"].shape[1]
    F = tr["upd"].shape[1]
    Ug = tr["upd_grp"][:T].astype(np.float64)
    L = tj.step_lengths(tr)[:T]
    Rf = []
    for _ in range(100):
        h = rng.integers(0, F, D)
        sgn = rng.choice([-1.0, 1.0], D)
        H = sparse.csr_matrix((sgn, (np.arange(D), h)), shape=(D, F))
        Sf = np.asarray((H.T @ Ug.T).T)
        Sf = -Sf * (L / np.linalg.norm(Sf, axis=1))[:, None]
        Rf.append(tj.straight_line_ratio(Sf))
    res["refold_R"] = {"mean": float(np.mean(Rf)), "sd": float(np.std(Rf, ddof=1)),
                       "q025": float(np.quantile(Rf, .025)), "q975": float(np.quantile(Rf, .975))}

    # 7.9 effective dimension of the g_v step noise after warmup
    Kg = Gx[WARM:, WARM:]
    d = np.diag(Kg)
    fro = (Kg ** 2).sum()
    fro_corr = fro - (d.sum() ** 2 - (d ** 2).sum()) / Xv.shape[1]   # remove E[sketch noise^2] off-diagonal
    res["participation_ratio"] = {"raw": float(d.sum() ** 2 / fro),
                                  "sketch_corrected": float(d.sum() ** 2 / fro_corr),
                                  "steps": int(len(d)), "sketch_width": int(Xv.shape[1])}

    # 7.4 lagged cosines, inside / across rollout batches
    lag = []
    for stream in ("g", "g_v"):
        X = tr[stream][WARM:T].astype(np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        bidx = (np.arange(WARM, T)) // k
        for kk in range(1, 65):
            c = np.einsum("ij,ij->i", X[:-kk], X[kk:])
            same = bidx[:-kk] == bidx[kk:]
            lag.append([stream, kk, float(c[same].mean()) if same.any() else np.nan, int(same.sum()),
                        float(c[~same].mean()) if (~same).any() else np.nan, int((~same).sum())])
    res["lag_floor_per_pair"] = 1 / np.sqrt(tr["g"].shape[1])
    with open(out / f"{res['trace']}_lagcos.csv", "w") as f:
        f.write("stream,lag,mean_cos_same_batch,n_same,mean_cos_cross_batch,n_cross\n")
        for r in lag:
            f.write(",".join(str(x) for x in r) + "\n")

    # 7.10 gradient-norm clipping
    cl = tr["clip"][:T]
    res["clip"] = {"share_clipped": float((cl < 1).mean()),
                   "share_clipped_after_warmup": float((cl[WARM:] < 1).mean()),
                   "factor_quantiles_when_clipped": [float(x) for x in np.quantile(cl[cl < 1], [.05, .25, .5, .75, .95])]
                   if (cl < 1).any() else []}
    json.dump(res, open(out / f"{res['trace']}.json", "w"), indent=1)
    print(json.dumps({k_: v for k_, v in res.items() if k_ not in ("power", "horizons")}, indent=1))


if __name__ == "__main__":
    main()
