"""Item 3.1: analysis.baselines on a breadth cell, first 512 rollouts per prompt.

    python baselines_breadth.py <cell.npz> <cellpass outdir> <outfile.npz>

Same computation as analysis.baselines.compute (seed 0, ndraw 256, prompts with both outcomes on
the 512-rollout sub-pool, in id order), with the prompt Grams taken from the cached full-pool
Grams of cellpass.py (rows/cols 0..511), budgets 8, 16, 32, and one extra estimator: a fixed
baseline at the cell's pooled pass rate over the same rollouts.
"""
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import baselines as B  # noqa: E402

cellf, passdir, outf = sys.argv[1:4]
z = np.load(cellf)
prompt, correct = z["prompt"], z["correct"].astype(np.float64)
ids = np.unique(prompt)
grams = np.load(Path(passdir) / "grams.npy", mmap_mode="r")
N = 512
cs_ = [correct[np.flatnonzero(prompt == p)][:N] for p in ids]
Vpop = float(np.mean(np.concatenate(cs_)))
est = list(B.ESTIMATORS) + [f"fixedv:{Vpop:.6f}"]
budgets = [8, 16, 32]
rng = np.random.default_rng(0)
P, V, AC, NC, AU = [], [], [], [], []
for k, p in enumerate(ids):
    c = cs_[k]
    if not 0 < c.mean() < 1:
        continue
    M = np.asarray(grams[k][:N, :N], dtype=np.float64)
    cs, cn, us = B.prompt_table(M, c, rng, budgets, 256, est)
    with np.errstate(invalid="ignore", divide="ignore"):
        AC.append(cs / cn[None, :])
    NC.append(cn); AU.append(us / 256); P.append(int(p)); V.append(float(c.mean()))
    if k % 32 == 0:
        print(k, flush=True)
np.savez(outf, estimators=np.array(est), budgets=np.array(budgets), prompt=np.array(P), V=np.array(V),
         a_cond=np.array(AC), n_cond=np.array(NC), a_uncond=np.array(AU), Vpop=Vpop)
print("done", flush=True)
