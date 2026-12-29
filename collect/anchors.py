"""Add exact displacement anchors, taken from saved checkpoints, to a trace.

AdamW with decoupled weight decay takes theta_k = P_k theta_0 - sum_i (prod_{j>i} f_j) lr_i upd_i,
where f_i = fl32(1 - lr_i wd_i) is the float32 factor AdamW multiplies the weights by and
P_k = prod_{i<=k} f_i. The Adam-only displacement after k optimiser steps is therefore
||theta_k - P_k theta_0||, which is what analysis.path_consistency compares a sketched path with.
It weights step i by prod_{j>i} f_j, which differs from 1 by at most wd * sum(lr): 2e-4 over 2,000
steps at lr 1e-6 and wd 0.1.

    python -m collect.anchors <trace.npz> <base model dir> <export_path>/global_step_<t>/policy ...

Each checkpoint global_step_<t> is taken to follow t * steps_per_batch optimiser steps. The trace is
rewritten in place with anchors = {str(t): {"optimizer_steps": k, "adam_displacement": ...}}.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

from gradgeom.data import load_trace, save


def decay_factors(lr: np.ndarray, wd) -> np.ndarray:
    """The float32 factor AdamW multiplies every parameter by at each step."""
    wd = np.broadcast_to(np.asarray(wd, dtype=np.float64), np.shape(lr))
    return np.array([np.float32(1.0 - l * w) for l, w in zip(lr, wd)], dtype=np.float32)


def decay_product(lr: np.ndarray, wd) -> float:
    """prod_i f_i over the given steps, in float64: theta_t = P theta_0 + (Adam part)."""
    return float(np.exp(np.log(decay_factors(lr, wd).astype(np.float64)).sum()))


def load_weights(path) -> dict:
    """Every tensor of a Hugging Face checkpoint (directory or hub name), as float64 numpy arrays."""
    from safetensors.torch import load_file  # the numpy loader cannot read bfloat16

    if not Path(path).is_dir():  # a hub name
        from huggingface_hub import snapshot_download
        path = snapshot_download(str(path))
    out = {}
    for f in sorted(Path(path).glob("*.safetensors")):
        out.update({k: v.double().numpy() for k, v in load_file(f).items()})
    return out


def adam_displacement(theta0: dict, theta: dict, P: float) -> float:
    """||theta - P theta0|| over the tensors of theta. A tied output head saved only as the input
    embedding in theta0 is compared with that embedding."""
    tot = 0.0
    for k, v in theta.items():
        v0 = theta0[k] if k in theta0 else theta0[k.replace("lm_head", "model.embed_tokens")]
        tot += float(((v - P * v0) ** 2).sum())
    return float(np.sqrt(tot))


def add_anchors(trace_path, base, checkpoints) -> dict:
    trace = load_trace(trace_path)
    per_batch = trace.manifest.info["steps_per_batch"]
    theta0 = load_weights(base)
    anchors = {}
    for ck in checkpoints:
        t = int(re.search(r"global_step_(\d+)", str(ck)).group(1))
        k = t * per_batch
        if k > trace.steps:
            raise ValueError(f"{ck}: {k} optimiser steps, but the trace holds {trace.steps}")
        P = decay_product(trace["lr"][:k], trace["wd"][:k])
        anchors[str(t)] = {"optimizer_steps": k,
                           "adam_displacement": adam_displacement(theta0, load_weights(ck), P)}
    arrays = {k: v for k, v in trace.a.items() if k not in ("manifest", "anchors")}
    save(trace_path, trace.manifest, anchors=np.array(json.dumps(anchors)), **arrays)
    return anchors


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    print(json.dumps(add_anchors(sys.argv[1], sys.argv[2], sys.argv[3:]), indent=1))
