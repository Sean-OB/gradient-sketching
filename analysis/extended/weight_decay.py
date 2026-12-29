"""Item 7.11: weight decay against the Adam-only path.

    python weight_decay.py <data root> <traj dumps root> <out.csv>

theta_k = P_k theta_0 + A_k with P_k = prod_{t<k} (1 - lr_t wd_t) and A_k the Adam-only displacement
(decayed sum of -lr upd), whose exact norm is the anchor's adam_displacement. theta_0's exact norm
and flat sketch come from the first record of the run's optimizer dump (not released; flat_theta,
sqnorm_theta), which uses the same flat hash as the recorded steps (checked: the cosine of
consecutive theta sketches is ~1, and we report it). The cosine of theta_0 with A_k is taken from
the sketches, so it carries sketch noise of order 1/sqrt(4096) = 0.016.
"""
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import trajectory as tj  # noqa: E402
from gradgeom import load_trace  # noqa: E402

data, dumps, outf = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
RUNS = {"qwen3-0.6b": "traj_dumps_long_0p6b", "qwen3-1.7b": "traj_dumps_long_1p7b",
        "qwen3-4b": "traj_dumps_grid_grpo_4b"}
rows = []
for model, dd in RUNS.items():
    on = load_trace(data / "traces" / f"{model}_grpo_online.npz")
    path = load_trace(data / "traces" / f"{model}_grpo_path.npz")
    parts = sorted((dumps / dd).glob("part_*.npz"))
    with np.load(parts[0]) as z:
        st = z["step"]
        i0 = int(np.argmin(st))
        th0 = z["flat_theta"][i0].astype(np.float64)
        n0 = float(np.sqrt(z["sqnorm_theta"][i0].sum()))
        th1 = z["flat_theta"][min(i0 + 1, len(st) - 1)].astype(np.float64)
        step0 = int(st[i0])
    c01 = float(th0 @ th1 / np.linalg.norm(th0) / np.linalg.norm(th1))
    u0 = th0 / np.linalg.norm(th0)
    lr, wd = on["lr"].astype(np.float64), on["wd"].astype(np.float64)
    S = tj.steps(on)                                      # -lr upd, exact lengths
    f = 1 - lr * wd
    T = on.steps
    for t, ref in sorted(path.anchors.items(), key=lambda kv: kv[1]["optimizer_steps"]):
        k = ref["optimizer_steps"]
        if k > T:
            continue
        P = float(np.prod(f[:k]))
        # decayed Adam path in sketch space: A_k = sum_t (prod_{s>t} f_s) step_t
        decay = np.concatenate([np.cumprod(f[1:k][::-1])[::-1], [1.0]])
        A_hat = (decay[:, None] * S[:k]).sum(0)
        a_exact = ref["adam_displacement"]
        w = (1 - P) * n0
        c = float(A_hat @ u0 / np.linalg.norm(A_hat))
        total = np.sqrt(max(w ** 2 + a_exact ** 2 - 2 * w * a_exact * c, 0))
        est = np.linalg.norm(A_hat)
        est_tot = np.linalg.norm(A_hat - w * u0)
        # R over the first k steps with and without the weight-decay step -lr wd theta_0
        S_wd = S[:k] - (lr[:k] * wd[:k] * n0)[:, None] * u0[None, :]
        rows.append([model, t, k, n0, step0, c01, w, a_exact, c, total, est,
                     abs(1 - est / a_exact), abs(1 - est / total), abs(1 - est_tot / total),
                     tj.straight_line_ratio(S[:k]), tj.straight_line_ratio(S_wd)])
with open(outf, "w") as fh:
    fh.write("model,anchor_batch,optimizer_steps,theta0_norm,theta0_dump_step,cos_theta_sketch_step0_vs_next,"
             "wd_only_displacement,adam_only_displacement_exact,cos_theta0_vs_adam_path_sketch,"
             "total_displacement,adam_path_estimate_sketch,J_vs_adam_only,J_vs_total_noWD,J_vs_total_withWD,"
             "R_adam_only,R_with_wd\n")
    for r in rows:
        fh.write(",".join(str(x) if isinstance(x, (str, int)) else f"{x:.6g}" for x in r) + "\n")
print(open(outf).read())
