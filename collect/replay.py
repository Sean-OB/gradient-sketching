"""Rollout cache of an online run, and offline replay of it.

cache   write_batch() stores each rollout batch the trainer trains on (after DAPO's filter, if on)
        under <export_path>/gradsketch/rollouts/step_<t>/ as .npy files: prompt and response token
        ids, the sampler's per-token logprobs, loss masks, sequence rewards, uids and stop reasons,
        in the trainer's row order, where the n rollouts of a prompt are consecutive. Rewards are
        the environment's, before the trainer's reward shaping, which a replay applies again.
replay  ReplayGenerator serves a cache in place of generation. A group, the n rollouts of one
        prompt in one batch, is never split: the groups are shuffled with random.Random(seed +
        epoch) and emitted whole and back to back, so they line up with the trainer's grouping of
        rows by the prompts it requested (which the replay ignores). With the cached run's batch
        size and number of batches, a replay makes exactly one pass over the cache; a further pass
        reshuffles. Sampler logprobs are withheld unless asked for, so no importance correction
        sees the cache's staleness; with them, TIS reweights by pi_old / pi_sampler, staleness
        included.
"""
from __future__ import annotations

import os
import random
import re
import shutil
from pathlib import Path

import numpy as np

KEYS = ("prompt_token_ids", "response_ids", "rollout_logprobs", "loss_masks", "rewards", "uids",
        "stop_reasons")


def cache_dir(cfg) -> Path:
    return Path(cfg.trainer.export_path) / "gradsketch" / "rollouts"


def describe(gs) -> str:
    """The sampling entry of a trace's run description, from trainer.gradsketch."""
    if not gs.replay:
        return "online"
    run = Path(gs.replay).resolve().parents[1].name  # <export_path>/gradsketch/rollouts
    return f"offline: replay of {run}'s rollouts, shuffled by group (seed {gs.replay_seed})"


def _ragged(rows, dtype):
    offsets = np.zeros(len(rows) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    flat = np.concatenate([np.asarray(r, dtype=dtype) for r in rows]) if offsets[-1] else np.zeros(0, dtype)
    return flat, offsets


def write_batch(root, step: int, out: dict, uids) -> Path:
    """Write one rollout batch (a GeneratorOutput and its uids), atomically."""
    if any(isinstance(r, (list, tuple)) for r in out["rewards"]):
        raise NotImplementedError("the rollout cache holds sequence-level rewards only")
    arrays = {}
    arrays["prompt_ids"], arrays["prompt_offsets"] = _ragged(out["prompt_token_ids"], np.int32)
    arrays["response_ids"], arrays["response_offsets"] = _ragged(out["response_ids"], np.int32)
    arrays["loss_masks"], lm_off = _ragged(out["loss_masks"], np.int8)
    if not np.array_equal(lm_off, arrays["response_offsets"]):
        raise ValueError("loss masks and responses differ in length")
    if out.get("rollout_logprobs") is not None:
        arrays["logprobs"], lp_off = _ragged(out["rollout_logprobs"], np.float32)
        if not np.array_equal(lp_off, arrays["response_offsets"]):
            raise ValueError("sampler logprobs and responses differ in length")
    arrays["rewards"] = np.asarray(out["rewards"], dtype=np.float32)
    arrays["uids"] = np.asarray([str(u) for u in uids])
    arrays["stop_reasons"] = np.asarray([str(s) for s in (out.get("stop_reasons") or [""] * len(uids))])
    final = Path(root) / f"step_{step:06d}"
    tmp = final.with_name(final.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for k, v in arrays.items():
        np.save(tmp / f"{k}.npy", v)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return final


def batches(root) -> list[Path]:
    """The cached batches under root, in step order."""
    dirs = [d for d in Path(root).glob("step_*") if re.fullmatch(r"step_\d+", d.name)]
    return sorted(dirs, key=lambda d: int(d.name[5:]))


class Batch:
    """One cached batch, memory-mapped; rows(lo, hi) returns rows lo..hi-1 as lists."""

    def __init__(self, path):
        self.path = Path(path)
        self.a = {f.stem: np.load(f, mmap_mode="r") for f in self.path.glob("*.npy")}
        self.uids = [str(u) for u in self.a["uids"]]

    def __len__(self):
        return len(self.uids)

    def _cut(self, flat, offsets, lo, hi):
        return [flat[offsets[i]: offsets[i + 1]].tolist() for i in range(lo, hi)]

    def rows(self, lo: int, hi: int) -> dict:
        a = self.a
        po, ro = a["prompt_offsets"], a["response_offsets"]
        return {"prompt_token_ids": self._cut(a["prompt_ids"], po, lo, hi),
                "response_ids": self._cut(a["response_ids"], ro, lo, hi),
                "rollout_logprobs": self._cut(a["logprobs"], ro, lo, hi) if "logprobs" in a else None,
                "loss_masks": self._cut(a["loss_masks"], ro, lo, hi),
                "rewards": [float(r) for r in a["rewards"][lo:hi]],
                "uids": self.uids[lo:hi],
                "stop_reasons": [str(s) for s in a["stop_reasons"][lo:hi]]}


def read_batch(path) -> dict:
    b = Batch(path)
    return b.rows(0, len(b))


class ReplayGenerator:
    """A SkyRL generator that replays a rollout cache, group by group; see the module docstring.
    Batches that are not training batches (evaluation) go to `generator`."""

    def __init__(self, root, n_samples_per_prompt: int, seed: int = 42, generator=None,
                 logprobs: bool = False):
        self.n, self.seed, self.inner, self.logprobs = n_samples_per_prompt, seed, generator, logprobs
        self.batches = [Batch(d) for d in batches(root)]
        if not self.batches:
            raise FileNotFoundError(f"no cached rollout batches under {root}")
        self.groups = []
        for i, b in enumerate(self.batches):
            if len(b) % self.n:
                raise ValueError(f"{b.path}: {len(b)} rows is not a multiple of {self.n} rollouts per prompt")
            for lo in range(0, len(b), self.n):
                if len(set(b.uids[lo: lo + self.n])) != 1:
                    raise ValueError(f"{b.path}: rows {lo}..{lo + self.n - 1} are not one prompt's group")
                self.groups.append((i, lo))
        if logprobs and any("logprobs" not in b.a for b in self.batches):
            raise ValueError(f"{root} holds no sampler logprobs")
        self.epoch, self.cursor = 0, 0
        random.Random(self.seed).shuffle(self.groups)

    def take(self, k: int) -> list[tuple[int, int]]:
        """The next k groups, reshuffling (in place) whenever the cache is exhausted."""
        out = []
        while len(out) < k:
            if self.cursor == len(self.groups):
                self.epoch, self.cursor = self.epoch + 1, 0
                random.Random(self.seed + self.epoch).shuffle(self.groups)
            m = min(k - len(out), len(self.groups) - self.cursor)
            out += self.groups[self.cursor: self.cursor + m]
            self.cursor += m
        return out

    async def generate(self, input_batch):
        meta = input_batch.get("batch_metadata")
        if meta is not None and meta.training_phase != "train":
            if self.inner is None:
                raise ValueError("a replay cannot evaluate: no generator to delegate to")
            return await self.inner.generate(input_batch)
        rows = len(input_batch["prompts"])
        if rows % self.n:
            raise ValueError(f"a batch of {rows} rows is not whole groups of {self.n}")
        out = {k: [] for k in KEYS}
        for i, lo in self.take(rows // self.n):
            for k, v in self.batches[i].rows(lo, lo + self.n).items():
                out[k] += v or []
        return {"prompt_token_ids": out["prompt_token_ids"], "response_ids": out["response_ids"],
                "rewards": out["rewards"], "loss_masks": out["loss_masks"],
                "stop_reasons": out["stop_reasons"],
                "rollout_logprobs": out["rollout_logprobs"] if self.logprobs else None,
                "rollout_metrics": {"replay/epoch": self.epoch, "replay/groups": rows // self.n}}
