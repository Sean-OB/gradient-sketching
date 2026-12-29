"""Items 2.5, 2.10, 5.2 (token level), 5.3, 6.3 from the raw (pre-export) probe cells.

    python raw_cells.py <raw cells root> <outdir> <part: stale|tok|hash|adam>

Raw cells store the loss gradient (-grad log pi) under phi*; the sign does not affect B_q.
Streams: phi / phi2 = raw score, two independent flat hashes; phi_is = token-IS stream (the one
released); phi_is_adam = the same in the Adam-preconditioned metric (step-20 Adam state for base).
Prompt key = (shard, groups).
"""
import sys
import zipfile
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import noise_scale as NS  # noqa: E402
from analysis import reliability as R  # noqa: E402

root, out, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)


def shards(cell):
    return sorted((root / cell).glob("s*/**/step_*.npz")) + sorted((root / cell).glob("s*/step_*.npz"))


def load(f, keys):
    with np.load(f) as z:
        return {k: z[k] for k in keys if k in z.files}


def fmt(x):
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return "" if np.isnan(x) else ("inf" if np.isinf(x) else f"{x:.6g}")


def write(fn, header, rows):
    with open(out / fn, "w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(fmt(x) for x in r) + "\n")


def per_prompt_B(z, streams):
    """{stream: array of B per prompt with both outcomes}, plus pass rates."""
    g, c = z["groups"], z["correct"].astype(np.float64)
    res = {s: [] for s in streams}
    V = []
    for p in np.unique(g):
        i = np.flatnonzero(g == p)
        cc = c[i]
        if not 0 < cc.mean() < 1:
            continue
        V.append(cc.mean())
        for s in streams:
            X = z[s][i].astype(np.float64)
            res[s].append(NS.prompt_noise(X @ X.T, cc)["B"])
    return {s: np.array(v) for s, v in res.items()}, np.array(V)


if part == "stale":
    # same step-20 rollouts: trainer at step 20 (stale_tgt_s20) and at step 21 (xckpt_s21on20)
    rows, toks, rolls = [], {"clean": [], "sampler": []}, {"clean": [], "sampler": []}
    for f20, f21 in zip(shards("cell_stale_tgt_s20"), shards("cell_xckpt_s21on20")):
        k = ["logp_tok_policy", "logp_tok_rollout", "tok_ids_response", "tok_offsets", "correct",
             "logp_fsdp", "logp_rollout"]
        a, b = load(f20, k), load(f21, k)
        same = np.array_equal(a["tok_ids_response"], b["tok_ids_response"])
        rows.append([f20.parent.parent.parent.parent.name, int(same), len(a["correct"]),
                     len(a["logp_tok_policy"]),
                     float(np.max(np.abs(a["logp_tok_rollout"] - b["logp_tok_rollout"])))])
        if not same:
            continue
        off = a["tok_offsets"]
        for tag, lr in (("clean", b["logp_tok_policy"] - a["logp_tok_policy"]),
                        ("sampler", b["logp_tok_policy"] - b["logp_tok_rollout"])):
            toks[tag].append(lr)
            mx = np.maximum.reduceat(lr, off[:-1]) if len(off) > 1 else np.array([])
            mn = np.minimum.reduceat(lr, off[:-1])
            rolls[tag].append(np.stack([mx, mn], 1))
    write("item_5_3_shard_check.csv", ["shard", "same_tokens", "rollouts", "tokens",
                                       "max_abs_diff_sampler_logp"], rows)
    res = []
    for tag in ("clean", "sampler"):
        if not toks[tag]:
            continue
        lr = np.concatenate(toks[tag])
        r = np.exp(lr)
        R_ = np.concatenate(rolls[tag])
        res.append([tag, len(lr), np.median(np.abs(lr)), np.percentile(np.abs(lr), 99),
                    np.percentile(np.abs(lr), 99.9), np.mean((r < 0.8) | (r > 1.2)), np.mean(r > 2),
                    np.mean(r > 3), np.mean(r > 5), np.mean(r < 0.5), len(R_),
                    np.mean(np.exp(R_[:, 0]) > 2), np.mean(np.exp(R_[:, 0]) > 5),
                    np.mean((np.exp(R_[:, 0]) > 1.2) | (np.exp(R_[:, 1]) < 0.8))])
    write("item_5_3_token_ratio.csv",
          ["ratio", "tokens", "median_abs_log_ratio", "p99_abs_log_ratio", "p999_abs_log_ratio",
           "share_tokens_outside_0.8_1.2", "share_tokens_above_2", "share_tokens_above_3",
           "share_tokens_above_5", "share_tokens_below_0.5", "rollouts",
           "share_rollouts_any_token_above_2", "share_rollouts_any_token_above_5",
           "share_rollouts_any_token_outside_0.8_1.2"], res)

elif part == "tok":
    # 6.3: per-token |log w_t| = |logp_trainer - logp_sampler| on on-policy cells (one shard each)
    res = []
    for cell in ["cell_big_q06_e20_p1", "cell_big_q17_e20_p1", "cell_big_q4b_e20_p1", "cell_big_l8b_e20_p1",
                 "cell_big_q4b_l200_p1", "cell_big_q17_l200_p1", "cell_big_l8b_l90_p1", "cell_stale_tgt_s21"]:
        sh = shards(cell)
        if not sh:
            continue
        z = load(sh[0], ["logp_tok_policy", "logp_tok_rollout", "tok_offsets", "correct", "logp_fsdp",
                         "logp_rollout"])
        lw = z["logp_tok_policy"].astype(np.float64) - z["logp_tok_rollout"]
        a = np.abs(lw)
        seq = np.add.reduceat(lw, z["tok_offsets"][:-1])
        res.append([cell.replace("cell_", ""), len(lw), np.median(a), np.percentile(a, 90),
                    np.percentile(a, 99), np.percentile(a, 99.9), a.max(), np.mean(np.exp(lw) > 2),
                    np.mean(np.exp(lw) < 0.5), float(np.median(np.abs(seq - (z["logp_fsdp"] - z["logp_rollout"]))))])
    write("item_6_3_token_logw.csv", ["cell_one_shard", "tokens", "median_abs_logw", "p90", "p99", "p999",
                                      "max", "share_w_above_2", "share_w_below_0.5",
                                      "median_abs_seqsum_minus_seq_logp_gap"], res)

elif part == "hash":
    # 2.5: B_q from two independent flat hashes of the same (raw-stream) gradients, every depth cell
    res, per = [], []
    for cell in sorted(p.name for p in root.glob("cell_big_*_p1")):
        Ba, Bb, Vs = [], [], []
        for f in shards(cell):
            z = load(f, ["phi", "phi2", "groups", "correct"])
            B, V = per_prompt_B(z, ["phi", "phi2"])
            Ba += list(B["phi"]); Bb += list(B["phi2"]); Vs += list(V)
        Ba, Bb = np.array(Ba), np.array(Bb)
        ok = np.isfinite(Ba) & np.isfinite(Bb)
        rho = R.spearman(np.log(Ba[ok]), np.log(Bb[ok])) if ok.sum() > 3 else np.nan
        res.append([cell.replace("cell_", ""), len(Ba), int(ok.sum()), int((np.isinf(Ba) != np.isinf(Bb)).sum()),
                    rho, np.median(Ba[ok] / Bb[ok]), np.percentile(np.abs(np.log10(Ba[ok] / Bb[ok])), 90),
                    np.median(Ba), np.median(Bb)])
        per += [[cell.replace("cell_", ""), v, x, y] for v, x, y in zip(Vs, Ba, Bb)]
        print(cell, flush=True)
    write("item_2_5_two_hashes.csv", ["cell", "live_prompts", "both_resolved", "resolution_disagrees",
                                      "spearman_logB", "median_ratio_hash1_over_hash2",
                                      "p90_abs_log10_ratio", "median_B_hash1_inf", "median_B_hash2_inf"], res)
    write("item_2_5_two_hashes_per_prompt.csv", ["cell", "pass_rate", "B_hash1", "B_hash2"], per)

elif part == "adam":
    # 2.10: B_q in the Adam-preconditioned metric vs the raw metric, same rollouts (IS stream)
    res = []
    cells = sorted(p.name for p in root.glob("cell_big_*_p1")) + \
        [f"cell_big_{m}_breadth" for m in ("q06_base", "q06_l200", "q17_base", "q17_l200", "q4b_base",
                                           "q4b_l200", "l8b_base", "l8b_l90")]
    for cell in cells:
        Bi, Ba = [], []
        for f in shards(cell):
            try:
                z = load(f, ["phi_is", "phi_is_adam", "groups", "correct"])
            except Exception as e:
                print(cell, f, "load failed", e, flush=True); continue
            if "phi_is_adam" not in z:
                break
            B, _ = per_prompt_B(z, ["phi_is", "phi_is_adam"])
            Bi += list(B["phi_is"]); Ba += list(B["phi_is_adam"])
        if not Ba:
            res.append([cell.replace("cell_", ""), 0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])
            continue
        Bi, Ba = np.array(Bi), np.array(Ba)
        ok = np.isfinite(Bi) & np.isfinite(Ba)
        res.append([cell.replace("cell_", ""), len(Bi), np.median(Bi), np.median(Ba),
                    np.median(Bi[np.isfinite(Bi)]), np.median(Ba[np.isfinite(Ba)]),
                    int(np.isinf(Ba).sum()), R.spearman(np.log(Bi[ok]), np.log(Ba[ok])) if ok.sum() > 3 else np.nan])
        print(cell, flush=True)
        write("item_2_10_adam_metric.csv", ["cell", "live_prompts", "median_B_raw_metric_inf", "median_B_adam_inf",
                                            "median_B_raw_resolved", "median_B_adam_resolved",
                                            "unresolved_adam", "spearman_logB_raw_vs_adam"], res)
    write("item_2_10_adam_metric.csv", ["cell", "live_prompts", "median_B_raw_metric_inf", "median_B_adam_inf",
                                        "median_B_raw_resolved", "median_B_adam_resolved",
                                        "unresolved_adam", "spearman_logB_raw_vs_adam"], res)
