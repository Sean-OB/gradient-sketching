"""Item 4.2: finite-group MaxRL estimators against the maxrl:15 / maxrl:16 targets.

    python finite_group.py <cell.npz> <out.csv> [--designs 2000] [--group 16]

Each prompt's rollouts are split once at random (seed 0) into a target half and a design half.
Targets: analysis.targets.weights("maxrl:15"/"maxrl:16"/"grpo") on the target half, summed over
prompts. Designs: per prompt, a group of 16 drawn without replacement from the design half;
  (a) mean score of the group's successes minus mean score of the whole group (0 without a success)
  (b) mean score of the group's successes (0 without a success)
summed over prompts, averaged over designs (the average is linear, so per-prompt average weights
over the design half are accumulated and applied once).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

SUPP = Path(__file__).resolve().parents[1] / "supp"
sys.path.insert(0, str(SUPP))
from analysis import targets as T  # noqa: E402
from gradgeom import load_cell  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cell"); ap.add_argument("out")
ap.add_argument("--designs", type=int, default=2000); ap.add_argument("--group", type=int, default=16)
a = ap.parse_args()
cell = load_cell(a.cell)
c_all = np.asarray(cell["correct"], np.float64)
rng = np.random.default_rng(0)
Vpop = float(c_all.mean())
names = ["maxrl:15", "maxrl:16", "grpo"]
D = cell["sketch"].shape[1]
tgt = {n: np.zeros(D) for n in names}
est = {"a": np.zeros(D), "b": np.zeros(D)}
single = {"a": [], "b": []}       # one design's estimate, for its own spread (first 64 designs)
one = {k: np.zeros((64, D)) for k in est}
for _, idx in cell.prompts():
    c = c_all[idx]
    X = cell["sketch"][idx].astype(np.float64)
    perm = rng.permutation(len(c))
    h1, h2 = perm[: len(c) // 2], perm[len(c) // 2:]
    V1 = c[h1].mean()
    for n in names:
        tgt[n] += T.weights(n, c[h1], V1, Vpop) @ X[h1]
    c2, X2 = c[h2], X[h2]
    sel = np.argsort(rng.random((a.designs, len(h2))), axis=1)[:, : a.group]     # designs x group
    cs = c2[sel]
    ns = cs.sum(1, keepdims=True)
    wa = np.zeros((a.designs, len(h2))); wb = np.zeros_like(wa)
    ws_b = np.where(ns > 0, cs / np.maximum(ns, 1), 0.0)
    ws_a = np.where(ns > 0, ws_b - 1.0 / a.group, 0.0)
    np.put_along_axis(wa, sel, ws_a, axis=1); np.put_along_axis(wb, sel, ws_b, axis=1)
    est["a"] += wa.mean(0) @ X2; est["b"] += wb.mean(0) @ X2
    one["a"] += wa[:64] @ X2; one["b"] += wb[:64] @ X2
cos = lambda x, y: float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
rows = []
for k in est:
    for n in names:
        sc = [cos(one[k][i], tgt[n]) for i in range(64)]
        rows.append([Path(a.cell).stem, k, n, cos(est[k], tgt[n]), float(np.mean(sc)), float(np.std(sc))])
rows.append([Path(a.cell).stem, "targets", "maxrl:15 vs maxrl:16", cos(tgt["maxrl:15"], tgt["maxrl:16"]), "", ""])
rows.append([Path(a.cell).stem, "a vs b", "", cos(est["a"], est["b"]), "", ""])
with open(a.out, "w") as f:
    f.write("cell,estimator,target,cos_design_average,mean_cos_single_design,sd_cos_single_design\n")
    for r in rows:
        f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in r) + "\n")
print(open(a.out).read())
