"""The two data types every analysis reads, stored as plain .npz files.

Cell   per-trajectory gradient sketches of one checkpoint on a fixed prompt set
Trace  per-optimiser-step sketches of one training run, with exact per-group norms

Arrays of a cell file (n trajectories, G parameter groups, D sketch coordinates):

    sketch      (n, D)     count-sketch of each trajectory's score gradient, grad log pi(o | x),
                           groups concatenated
    sketch2     (n, D)     optional second, independently hashed sketch of the same gradients
    sqnorm      (n, G)     exact squared gradient norm per group (optional)
    prompt      (n,)       prompt id
    correct     (n,)       verifier outcome
    logp_policy (n,)       sequence log-probability under the trained policy (optional)
    logp_sample (n,)       the same under the sampler (optional)
    length      (n,)       response tokens (optional)
    gram__<g>   (n, n)     exact Gram of group g, and gram__full over all parameters (optional)
    manifest    json       groups, dims (buckets per group), params (parameters per group), model,
                           stage, stream, hash seeds

Arrays of a trace file (T optimiser steps):

    lr, wd      (T,)       learning rate and weight decay applied at each step
    clip        (T,)       gradient-norm clipping coefficient, min(1, max_norm / |g|)
    <s>         (T, D)     flat sketch of stream s at each step: upd (Adam step), g (loss gradient)
    <s>_grp     (T, D')    per-group sketch of stream s, groups concatenated as in the manifest
    sq_<s>      (T, G)     exact squared norm of stream s per group
    anchors     json       exact references from checkpoints, see analysis.path_consistency
    manifest    json       as for a cell, plus the optimiser and the number of optimiser steps per
                           rollout batch

Group names: embed, layer_<i> (or layer_<i>.attn / .mlp / .norm), final_norm, lm_head. A step moves
the parameters by theta <- f * theta - lr * upd, with f the weight-decay factor.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .sketch import fold


@dataclass
class Manifest:
    groups: list[str]
    dims: list[int]
    params: list[int]
    info: dict = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str) -> "Manifest":
        m = json.loads(text)
        info = {k: v for k, v in m.items() if k not in ("groups", "dims", "params")}
        return cls(list(m["groups"]), [int(x) for x in m["dims"]], [int(x) for x in m["params"]], info)

    def dump(self) -> str:
        return json.dumps({"groups": self.groups, "dims": self.dims, "params": self.params, **self.info})

    def slices(self) -> dict[str, slice]:
        off, out = 0, {}
        for g, d in zip(self.groups, self.dims):
            out[g] = slice(off, off + d)
            off += d
        return out

    def select(self, which) -> list[str]:
        """Group names for "all", "body" (transformer blocks), "head", "embed", "last_block",
        a single name, or a list."""
        blocks = [g for g in self.groups if g.startswith("layer_")]
        last = blocks[-1].split(".")[0] if blocks else None
        named = {"all": self.groups, "body": blocks, "head": ["lm_head"], "embed": ["embed"],
                 "last_block": [g for g in blocks if g.split(".")[0] == last]}
        if isinstance(which, str):
            return named.get(which, [which])
        return list(which)


class Cell:
    def __init__(self, arrays: dict, name: str = ""):
        self.name = name
        self.a = arrays
        self.manifest = Manifest.parse(str(arrays["manifest"]))

    @property
    def n(self) -> int:
        return len(self.a["prompt"])

    def __getitem__(self, key):
        return self.a[key]

    def get(self, key, default=None):
        return self.a.get(key, default)

    def sketch(self, groups="all", width: int | None = None, which: str = "sketch") -> np.ndarray:
        """Sketch rows restricted to some groups, each folded to `width` buckets if given."""
        S = self.a[which].astype(np.float64)
        sl = self.manifest.slices()
        blocks = [S[:, sl[g]] for g in self.manifest.select(groups)]
        if width:
            blocks = [fold(b, min(width, b.shape[1])) for b in blocks]
        return np.concatenate(blocks, axis=1)

    def params(self, groups="all") -> int:
        p = dict(zip(self.manifest.groups, self.manifest.params))
        return sum(p[g] for g in self.manifest.select(groups))

    def gram(self, groups="all") -> np.ndarray:
        """Exact Gram of a set of groups: the sum of their per-group exact Grams."""
        if groups == "all" and "gram__full" in self.a:
            return self.a["gram__full"].astype(np.float64)
        return sum(self.a[f"gram__{g}"].astype(np.float64) for g in self.manifest.select(groups))

    def prompts(self):
        """(prompt id, row indices) for every prompt, in id order."""
        ids = np.unique(self.a["prompt"])
        return [(p, np.flatnonzero(self.a["prompt"] == p)) for p in ids]


class Trace:
    def __init__(self, arrays: dict, name: str = ""):
        self.name = name
        self.a = arrays
        self.manifest = Manifest.parse(str(arrays["manifest"]))
        self.anchors = json.loads(str(arrays["anchors"])) if "anchors" in arrays else {}

    @property
    def steps(self) -> int:
        return len(self.a["lr"])

    def __getitem__(self, key):
        return self.a[key]

    def sketch(self, stream: str, groups="all", width: int | None = None) -> np.ndarray:
        """Per-group sketch of a stream restricted to some groups, folded to `width` if given."""
        S = self.a[f"{stream}_grp"].astype(np.float64)
        sl = self.manifest.slices()
        blocks = [S[:, sl[g]] for g in self.manifest.select(groups)]
        if width:
            blocks = [fold(b, min(width, b.shape[1])) for b in blocks]
        return np.concatenate(blocks, axis=1)

    def norms(self, stream: str, groups="all") -> np.ndarray:
        """Exact per-step norm of a stream over some groups."""
        idx = [self.manifest.groups.index(g) for g in self.manifest.select(groups)]
        return np.sqrt(self.a[f"sq_{stream}"][:, idx].sum(1))


def _load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_cell(path) -> Cell:
    return Cell(_load(path), Path(path).stem)


def load_trace(path) -> Trace:
    return Trace(_load(path), Path(path).stem)


def save(path, manifest: Manifest, **arrays):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, manifest=np.array(manifest.dump()), **arrays)
