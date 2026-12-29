"""Item 8.2 (and 5.5 run-level): reward and clip curves from the training-log export.
    python rewards.py <out.csv> label=run_id ...
"""
import sys
import pyarrow.parquet as pq
import numpy as np
ROOT = "<experiment-log export root>"
COLS = ["trainer/global_step", "reward/avg_raw_reward", "reward/avg_pass_at_16", "reward/mean_positive_reward",
        "eval/avg/mean_positive_reward", "eval/aime_2024/mean_positive_reward", "eval/math_500/mean_positive_reward",
        "policy/loss_metrics/clip_ratio", "policy/grad_norm"]
out = open(sys.argv[1], "w")
out.write("run," + ",".join(c.replace("/", ".") for c in COLS) + "\n")
for arg in sys.argv[2:]:
    label, rid = arg.split("=")
    import glob
    p = glob.glob(f"{ROOT}/*/{rid}/history.parquet")[0]
    t = pq.read_table(p).to_pandas()
    t = t[[c for c in COLS if c in t.columns]].dropna(subset=["trainer/global_step"]).groupby("trainer/global_step").first().reset_index()
    for _, r in t.iterrows():
        out.write(label + "," + ",".join("" if c not in t.columns or np.isnan(r[c]) else f"{r[c]:.6g}" for c in COLS) + "\n")
    cr = t["policy/loss_metrics/clip_ratio"].dropna() if "policy/loss_metrics/clip_ratio" in t else []
    print(label, len(t), "median clip_ratio", float(np.median(cr)) if len(cr) else None)
