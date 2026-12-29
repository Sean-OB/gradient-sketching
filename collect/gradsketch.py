"""Count-sketches of per-trajectory policy gradients and of the optimiser's steps, under FSDP.

probe  At a fixed checkpoint, the score gradient of every sampled trajectory o, by default
       importance-sampling corrected token by token, sum_t w_t grad log pi(o_t) with
       w_t = pi(o_t) / pi_sampler(o_t), is sketched per parameter group (or flat) with two
       independent hashes, together with its exact per-group squared norms, the verifier outcome,
       the response length and log pi(o) under the trainer and the sampler. Further streams (the
       plain score, truncated IS) and exact Grams are optional. One part file is written per
       prompt, holding the cell rows and the rollouts; the parts are assembled into a Cell file and
       a rollout file, which a later probe can re-score under another checkpoint.
trace  At every optimiser step, the gradient g, g / sqrt(v_hat), the momentum m and the Adam
       step m_hat / sqrt(v_hat) are sketched flat and per group, with exact per-group squared
       norms, lr, weight decay and the clipping factor. One part file is written per step; the
       parts are assembled into a Trace file.

A coordinate is hashed by its GLOBAL index in the concatenation of all trainable parameters, in
named_parameters() order, with the same function as gradgeom.sketch.hash_coords. Each rank sketches
its own shard and the partial sketches are summed over ranks, so the result does not depend on the
world size. Both file formats are those of gradgeom.data.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from collect import replay
from collect.objectives import OBJECTIVES
from gradgeom.data import Manifest, load_cell, save

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # torch < 2.5
    from torch.distributed._tensor import DTensor

STREAMS = ("g", "g_v", "m", "upd")
PROBE_STREAMS = {"raw": "none", "is": "token IS", "tis": "token IS truncated at tis_clip"}
ROLLOUT_KEYS = ("reward", "prompt_len", "prompt_tokens", "response_tokens", "logp_tokens")
MERGE_MATCH = ("model", "stage", "sketch", "seeds", "hash", "stream", "streams", "tis_clip")
STREAM_DOC = {"upd": "Adam step m_hat / (sqrt(v_hat) + eps), before lr",
              "g": "gradient after norm clipping", "g_v": "g / (sqrt(v_hat) + eps)",
              "m": "first moment, not bias corrected"}
CHUNK = 1 << 24  # elements hashed at a time
GRAM_CHUNK = 1 << 26  # trajectory x coordinate elements moved to the device at a time

# ---------------------------------------------------------------- hash

_M64 = (1 << 64) - 1
_K = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB)


def _i64(x: int) -> int:
    """The int64 with the same bits as the uint64 x: torch has no general uint64 arithmetic."""
    return x - (1 << 64) if x >> 63 else x


def _shr(z: torch.Tensor, k: int) -> torch.Tensor:
    """Logical right shift. torch's >> on int64 is arithmetic and would copy the sign bit."""
    return (z >> k) & ((1 << (64 - k)) - 1)


def _mix(z: torch.Tensor) -> torch.Tensor:
    # int64 addition and multiplication wrap, so the bits are those of the uint64 computation
    z = z + _i64(_K[0])
    z = (z ^ _shr(z, 30)) * _i64(_K[1])
    z = (z ^ _shr(z, 27)) * _i64(_K[2])
    return z ^ _shr(z, 31)


def _mix_int(z: int) -> int:
    z = (z + _K[0]) & _M64
    z = ((z ^ (z >> 30)) * _K[1]) & _M64
    z = ((z ^ (z >> 27)) * _K[2]) & _M64
    return z ^ (z >> 31)


def hash_coords(idx: torch.Tensor, d: int, seed: int):
    """Bucket in [0, d) and sign in {-1, +1} per global coordinate index.

    Bit-identical to gradgeom.sketch.hash_coords for the same indices and seed.
    """
    z = _mix(idx.long() ^ _i64(_mix_int(seed)))
    top = z < 0  # bit 63
    # the uint64 value is (z & (2^63 - 1)) + 2^63 * top; reduce it mod d without overflow
    bucket = ((z & ((1 << 63) - 1)) % d + top.long() * ((1 << 63) % d)) % d
    return bucket, 1.0 - 2.0 * top.float()


# ---------------------------------------------------------------- parameter groups and shards

def param_group(name: str, by: str = "component") -> str:
    """embed, layer_<i>.attn / .mlp / .norm, final_norm or lm_head (other for anything else).
    With by="layer" a transformer block is the single group layer_<i>."""
    if "lm_head" in name:
        return "lm_head"
    if "embed_tokens" in name or "wte" in name:
        return "embed"
    m = re.search(r"\.layers?\.(\d+)\.", name)
    if m:
        if by == "layer":
            return f"layer_{int(m.group(1)):03d}"
        tail = name[m.end():]
        # self_attn first: Qwen3's q_norm / k_norm belong with attention, not with the norms
        sub = ("attn" if "self_attn" in tail else "mlp" if "mlp" in tail or "feed_forward" in tail
               else "norm" if "norm" in tail else "other")
        return f"layer_{int(m.group(1)):03d}.{sub}"
    return "final_norm" if "norm" in name else "other"


@dataclass
class Shard:
    """The part of one parameter this rank sketches, in global coordinates."""
    group: str
    start: int  # global index of the first local element
    numel: int  # 0 when another rank owns the parameter


def row_span(rows: int, rank: int, world: int) -> tuple[int, int]:
    """Rows of a dim-0 shard held by `rank`, with the torch.chunk semantics FSDP2 uses."""
    chunk = -(-rows // world)
    lo = min(rank * chunk, rows)
    return lo, min(lo + chunk, rows)


def _placement(name: str, p) -> tuple[int, int, bool]:
    """(rank, world, sharded on dim 0) for one parameter."""
    if isinstance(p, DTensor):
        if len(p.placements) != 1:
            raise NotImplementedError(f"{name}: only a 1-D device mesh is supported")
        pl, mesh = p.placements[0], p.device_mesh
        if not (pl.is_replicate() or (pl.is_shard() and pl.dim == 0)):
            raise NotImplementedError(f"{name}: placement {pl} is neither Shard(0) nor Replicate()")
        return mesh.get_local_rank(0), mesh.size(0), pl.is_shard()
    return (dist.get_rank() if dist.is_initialized() else 0), 1, False


def layout(named_params, rank: int | None = None, world: int | None = None,
           by: str = "component") -> list[Shard]:
    """This rank's shard of every parameter.

    Parameters are DTensors sharded on dim 0 (FSDP2) or held whole, in which case rank 0 owns them.
    Passing rank and world simulates a dim-0 sharding of plain tensors instead.
    """
    out, base = [], 0
    for name, p in named_params:
        n = p.numel()  # global for a DTensor
        r, w, sharded = (rank, world, True) if rank is not None else _placement(name, p)
        if sharded:
            lo, hi = row_span(p.shape[0], r, w)
            per_row = n // p.shape[0]
            out.append(Shard(param_group(name, by), base + lo * per_row, (hi - lo) * per_row))
        else:
            out.append(Shard(param_group(name, by), base, n if r == 0 else 0))
        base += n
    return out


def group_params(named_params, by: str = "component") -> dict[str, int]:
    """Global parameter count per group, in first-appearance order."""
    out: dict[str, int] = {}
    for name, p in named_params:
        g = param_group(name, by)
        out[g] = out.get(g, 0) + p.numel()
    return out


def _local(t: torch.Tensor) -> torch.Tensor:
    return (t.to_local() if isinstance(t, DTensor) else t).reshape(-1)


def _allreduce(t: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(t)
    return t


# ---------------------------------------------------------------- count-sketch

class Sketch:
    """Count-sketch into `buckets` buckets per parameter group, or into one block when flat.

    add_(out, i, x) scatters this rank's shard x of parameter i into out; summing out over ranks
    gives the sketch of the full vector. With cache=True the hash tables are kept on the device
    (5 bytes per local element), otherwise they are recomputed on every call.
    """

    def __init__(self, shards: list[Shard], buckets: int, seed: int, flat: bool = False,
                 cache: bool = False):
        self.shards, self.buckets, self.seed = shards, buckets, seed
        self.groups = ["all"] if flat else list(dict.fromkeys(s.group for s in shards))
        self.block = [0 if flat else self.groups.index(s.group) for s in shards]
        self.width = buckets * len(self.groups)
        self._cache = {} if cache else None

    def zeros(self, device, dtype=torch.float32) -> torch.Tensor:
        return torch.zeros(self.width, dtype=dtype, device=device)

    def table(self, i: int, device):
        """Bucket (int32, offset to the group's block) and sign (int8) of each local element of
        parameter i. Hashed in chunks, so the int64 intermediates stay small."""
        if self._cache is not None and i in self._cache:
            return self._cache[i]
        s = self.shards[i]
        bucket = torch.empty(s.numel, dtype=torch.int32, device=device)
        sign = torch.empty(s.numel, dtype=torch.int8, device=device)
        for lo in range(0, s.numel, CHUNK):
            hi = min(lo + CHUNK, s.numel)
            b, sg = hash_coords(torch.arange(s.start + lo, s.start + hi, device=device), self.buckets,
                                self.seed)
            bucket[lo:hi] = b + self.block[i] * self.buckets
            sign[lo:hi] = sg
        if self._cache is not None:
            self._cache[i] = (bucket, sign)
        return bucket, sign

    def add_(self, out: torch.Tensor, i: int, x: torch.Tensor, table=None) -> None:
        n = self.shards[i].numel
        if n == 0:
            return
        x = x.reshape(-1)
        assert x.numel() == n, f"parameter {i}: local shard has {x.numel()} elements, expected {n}"
        bucket, sign = self.table(i, x.device) if table is None else table
        out.index_add_(0, bucket, x.to(out.dtype) * sign)

    def sqnorm_(self, out: torch.Tensor, i: int, x: torch.Tensor) -> None:
        """Exact squared norm of this rank's shard of parameter i, added to its group's entry."""
        if self.shards[i].numel:
            out[self.block[i]] += torch.linalg.vector_norm(x.reshape(-1), dtype=torch.float64) ** 2

    def __call__(self, flats) -> torch.Tensor:
        """This rank's partial sketch of a list of per-parameter local shards."""
        out = self.zeros(flats[0].device, torch.promote_types(flats[0].dtype, torch.float32))
        for i, x in enumerate(flats):
            self.add_(out, i, x)
        return out


# ---------------------------------------------------------------- files

def write_part(path: Path, arrays: dict) -> None:
    """Write atomically, so an interrupted run never leaves a truncated part under its final name."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _save(path: Path, m: Manifest, arrays: dict) -> Path:
    """gradgeom.data.save, atomically: the shards of a probe assemble the same files."""
    path = Path(path)
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    save(tmp, m, **arrays)
    os.replace(tmp, path)
    return path


def _manifest(parts: Path, m: Manifest | None = None) -> Manifest:
    """Write the manifest beside the parts, or check it against the one already there."""
    f = parts / "manifest.json"
    if f.exists():
        old = Manifest.parse(f.read_text())
        if m is not None and old.dump() != m.dump():
            raise ValueError(f"{parts} holds parts of a different collection; use a new export_path")
        return old
    f.write_text(m.dump())
    return m


def _offsets(lengths) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def assemble_cell(parts: Path) -> Path:
    """Concatenate the per-prompt parts, in prompt order, into <parts>/../cell.npz, with the exact
    Grams of gram.npz if there is one, and their rollouts into <parts>/../rollouts.npz: per row the
    prompt id, reward, logp_policy and logp_sample, and ragged prompt_tokens, response_tokens and
    logp_tokens (the sampler's, per response token), row i spanning [offsets[i], offsets[i + 1])."""
    parts = Path(parts)
    rows = [_read(f) for f in sorted(parts.glob("prompt_*.npz"))]
    m = _manifest(parts)
    cell = {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k not in ROLLOUT_KEYS}
    if (parts / "gram.npz").exists():
        gram = _read(parts / "gram.npz")
        if not np.array_equal(gram.pop("prompt"), cell["prompt"]):
            raise ValueError(f"{parts / 'gram.npz'} does not match the parts beside it; rerun the probe")
        cell.update(gram)
    if all(k in rows[0] for k in ROLLOUT_KEYS):
        cat = lambda k: np.concatenate([r[k] for r in rows])
        _save(parts.parent / "rollouts.npz", m, {
            **{k: cell[k] for k in ("prompt", "logp_policy", "logp_sample")}, "reward": cat("reward"),
            "prompt_tokens": cat("prompt_tokens"), "prompt_offsets": _offsets(cat("prompt_len")),
            "response_tokens": cat("response_tokens"), "response_offsets": _offsets(cell["length"]),
            "logp_tokens": cat("logp_tokens")})
    return _save(parts.parent / "cell.npz", m, cell)


def assemble_trace(parts: Path) -> Path:
    """Stack the per-step parts, in step order, into <parts>/../trace.npz, with the run description
    (run.json) merged into the manifest."""
    parts = Path(parts)
    rows = [_read(f) for f in sorted(parts.glob("step_*.npz"))]
    m = _manifest(parts)
    run = parts / "run.json"
    m.info.update(json.loads(run.read_text()) if run.exists() else {})
    m.info["steps"] = len(rows)
    out = parts.parent / "trace.npz"
    save(out, m, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    return out


# ---------------------------------------------------------------- probe

def stream_keys(streams) -> list[str]:
    """Cell key of each probe stream: the first is `sketch` (with `sketch2`), the others
    sketch_<name>."""
    return ["sketch"] + [f"sketch_{s}" for s in streams[1:]]


def token_weights(stream: str, logp: torch.Tensor, logp_sample: torch.Tensor, clip: float):
    """w_t of a probe stream: 1 (raw), pi(o_t) / pi_sampler(o_t) (is), or that truncated at clip
    (tis). The log-ratio is clamped at +-20 before exp, as SkyRL's TIS does."""
    if stream == "raw":
        return torch.ones_like(logp)
    w = (logp - logp_sample).clamp(-20, 20).exp()
    return w.clamp(max=clip) if stream == "tis" else w


def _probe_state(worker):
    if not hasattr(worker, "_gradsketch"):
        gs = worker.cfg.gradsketch
        named = [(n, p) for n, p in worker.model.model.named_parameters() if p.requires_grad]
        shards = layout(named, by=gs.group_by)
        width, seed = (gs.flat_buckets, gs.seed + 2) if gs.flat else (gs.buckets, gs.seed)
        sketches = [Sketch(shards, width, seed + k, flat=gs.flat, cache=True) for k in (0, 1)]
        counts = group_params(named, gs.group_by)
        params = [sum(counts.values())] if gs.flat else [counts[g] for g in sketches[0].groups]
        worker._gradsketch = SimpleNamespace(named=named, sketches=sketches, params=params, snaps=[])
    return worker._gradsketch


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _sketch(sk: Sketch, grads, dev) -> np.ndarray:
    out = sk.zeros(dev)
    for j, g in enumerate(grads):
        if g is not None:
            sk.add_(out, j, g)
    return _allreduce(out).cpu().numpy()


def _sqnorm(sk: Sketch, grads, dev) -> np.ndarray:
    out = torch.zeros(len(sk.groups), dtype=torch.float64, device=dev)
    for j, g in enumerate(grads):
        if g is not None:
            sk.sqnorm_(out, j, g)
    return _allreduce(out).cpu().numpy()


def probe_group(worker, batch: dict):
    """Sketch the score gradients of every trajectory in `batch`, one backward per stream each.

    Stream s backpropagates sum_t w_t log pi(o_t) over the loss-mask tokens, a plain sum with no
    length normalisation, with w_t = token_weights(s, ...) detached. Runs on every rank with the
    SAME batch, so FSDP's average over ranks is the gradient itself. With gradsketch.exact_gram
    each rank keeps its float32 shard of the first stream's gradient on the host, for exact_gram.
    Rank 0 returns the per-trajectory arrays and the group layout; the other ranks return None.
    """
    st = _probe_state(worker)
    gs = worker.cfg.gradsketch
    streams, keys = list(gs.streams), stream_keys(list(gs.streams))
    sk, sk2 = st.sketches
    model, dev = worker.model, _device()
    model.train()
    rows = {k: [] for k in keys + ["sketch2", "sqnorm", "logp_policy", "logp_sample"]}
    for i in range(len(batch["sequences"])):
        mask = batch["loss_mask"][i : i + 1].to(dev) > 0
        lp_sample = batch["rollout_logprobs"][i : i + 1].to(dev).float()
        for key, stream in zip(keys, streams):
            model.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logp_tok = model(batch["sequences"][i : i + 1].to(dev), mask.shape[1],
                                 attention_mask=batch["attention_mask"][i : i + 1].to(dev),
                                 temperature=worker.cfg.algorithm.temperature)
            logp_tok = logp_tok.float()
            w = token_weights(stream, logp_tok.detach(), lp_sample, gs.is_clip)
            (w * logp_tok * mask).sum().backward()
            grads = [None if p.grad is None else _local(p.grad) for _, p in st.named]
            rows[key].append(_sketch(sk, grads, dev))
            if key != "sketch":
                continue
            rows["sketch2"].append(_sketch(sk2, grads, dev))
            rows["sqnorm"].append(_sqnorm(sk, grads, dev))
            rows["logp_policy"].append((logp_tok.detach().double() * mask).sum().item())
            if gs.exact_gram:
                st.snaps.append([torch.zeros(s.numel) if g is None or not s.numel
                                 else g.detach().to("cpu", torch.float32, copy=True)
                                 for s, g in zip(sk.shards, grads)])
        rows["logp_sample"].append((lp_sample.double() * mask).sum().item())
    model.zero_grad(set_to_none=True)
    if dist.is_initialized() and dist.get_rank() != 0:
        return None
    out = {k: np.asarray(v, dtype=np.float32 if k.startswith("sketch") else np.float64)
           for k, v in rows.items()}
    world = dist.get_world_size() if dist.is_initialized() else 1
    return out, (sk.groups, [sk.buckets] * len(sk.groups), st.params, world)


def local_gram(snaps, sk: Sketch, device) -> torch.Tensor:
    """(groups, n, n) float64 Gram of the coordinates this rank holds, from n trajectories'
    per-parameter shards. Moved to the device in blocks of at most GRAM_CHUNK elements."""
    n = len(snaps)
    G = torch.zeros(len(sk.groups), n, n, dtype=torch.float64, device=device)
    step = max(1, GRAM_CHUNK // max(n, 1))
    for j, s in enumerate(sk.shards if n else []):
        for lo in range(0, s.numel, step):
            X = torch.stack([t[j][lo : lo + step] for t in snaps]).to(device).double()
            G[sk.block[j]] += X @ X.T
    return G


def exact_gram(worker):
    """Rank 0: {group: exact Gram} of the first stream over every trajectory probed since the last
    call, in probe order; the other ranks return None. Frees the held gradients."""
    st = _probe_state(worker)
    snaps, st.snaps = st.snaps, []
    sk = st.sketches[0]
    G = _allreduce(local_gram(snaps, sk, _device())).cpu().numpy()
    del snaps
    if dist.is_initialized() and dist.get_rank() != 0:
        return None
    return {g: G[k] for k, g in enumerate(sk.groups)}


def stream_name(streams, clip: float, scored_at: str = "") -> str:
    """The manifest's description of the probe streams."""
    head = "score gradient" + (f" at {scored_at}" if scored_at else "")
    if len(streams) > 1:
        return head + ": " + ", ".join(f"{k} = {PROBE_STREAMS[s]}"
                                       for k, s in zip(stream_keys(streams), streams))
    return head + {"raw": "", "is": ", token-level importance-sampling corrected (untruncated)",
                   "tis": f", token-level importance-sampling corrected (truncated at {clip:g})"}[streams[0]]


def probe_info(trainer, world: int, saved=None) -> dict:
    """Manifest fields of a probe; `saved` is the SavedRollouts of a re-scoring."""
    t, gs = trainer.cfg.trainer, trainer.cfg.trainer.gradsketch
    streams = list(gs.streams)
    sampled = saved.info["sampled_at"] if saved else gs.stage
    seed = gs.seed + 2 if gs.flat else gs.seed
    return {"model": gs.model_name or t.policy.model.path,
            "stage": f"{sampled} scored at {gs.stage}" if saved else gs.stage,
            "sampled_at": sampled, "scored_at": gs.stage,
            "stream": stream_name(streams, gs.is_clip, gs.stage if saved else ""),
            "streams": streams, "tis_clip": gs.is_clip,
            "logp": f"logp_policy: {gs.stage} training stack; logp_sample: {sampled} sampler"
                    + (f"; logp_prev: {sampled} training stack" if saved else ""),
            "hash": "global", "world_size": world, "sketch": "flat" if gs.flat else "per-group",
            "seeds": [seed, seed + 1], "collection": gs.collection, "generations": 1,
            "rollouts_per_prompt": trainer.cfg.generator.n_samples_per_prompt,
            "sampling_seed": saved.info["sampling_seed"] if saved else t.seed}


def rollout_rows(batch, s: int, e: int) -> dict:
    """Rows s:e of a training batch as rollouts: reward, and the prompt tokens, response tokens and
    the sampler's log-probability of each response token, concatenated over rows."""
    seq, attn = batch["sequences"][s:e], batch["attention_mask"][s:e].bool()
    n, lp = batch["response_mask"][s:e].sum(-1), batch["rollout_logprobs"][s:e]
    prompts, responses, logps = [], [], []
    for i in range(e - s):
        tok, k = seq[i][attn[i]], int(n[i])
        prompts.append(tok[: len(tok) - k])
        responses.append(tok[len(tok) - k :])
        logps.append(lp[i, lp.shape[1] - k :])
    return {"reward": batch["rewards"][s:e].sum(-1).double().numpy(),
            "prompt_len": np.array([len(p) for p in prompts], dtype=np.int32),
            "prompt_tokens": torch.cat(prompts).numpy().astype(np.int32),
            "response_tokens": torch.cat(responses).numpy().astype(np.int32),
            "logp_tokens": torch.cat(logps).float().numpy()}


def write_gram(parts: Path, order, grams: dict) -> None:
    """gram.npz beside the parts: the exact Grams with rows in cell order (prompt id, then probe
    order), from `order`, the (prompt id, trajectories) of each group in probe order."""
    prompt = np.concatenate([np.full(n, pid, dtype=np.int32) for pid, n in order])
    perm = np.argsort(prompt, kind="stable")
    out = {f"gram__{g}": G[np.ix_(perm, perm)] for g, G in grams.items()}
    out["gram__full"] = sum(out.values())
    write_part(parts / "gram.npz", {"prompt": prompt[perm], **out})


def probe(trainer, batch) -> Path:
    """Probe mode, called by the trainer on its first batch: sketch every trajectory, write one
    part per prompt (cell rows and rollouts), then assemble cell.npz and rollouts.npz. Prompts that
    already have a part are skipped, so rerunning an interrupted probe completes it; with
    exact_gram every prompt is probed again. With num_shards > 1 the prompt ids are row indices
    into the full prompt set, of which this run holds rows shard, shard + num_shards, ..."""
    import ray

    cfg = trainer.cfg.trainer
    gs = cfg.gradsketch
    parts = Path(cfg.export_path) / "gradsketch" / "probe_parts"
    parts.mkdir(parents=True, exist_ok=True)
    if batch["rollout_logprobs"] is None:
        raise ValueError("the probe needs sampler logprobs: set generator.sampling_params.logprobs=0")
    if cfg.policy.sequence_parallel_size != 1:
        raise NotImplementedError("the probe does not support sequence parallelism")
    if not gs.streams or len(set(gs.streams)) < len(gs.streams) or set(gs.streams) - set(PROBE_STREAMS):
        raise ValueError(f"gradsketch.streams must be distinct names from {list(PROBE_STREAMS)}")
    if gs.exact_gram and gs.num_shards != 1:
        raise ValueError("exact Grams span the whole cell: run it as one shard (num_shards=1)")
    saved = getattr(trainer, "generator", None)
    saved = saved if isinstance(saved, SavedRollouts) else None
    trainer.dispatch._ensure_on_gpu("policy", need_optimizer=False, need_model=True)
    reward = batch["rewards"].sum(-1)
    length = batch["response_mask"].sum(-1)
    uids = batch.metadata["uids"]
    keys = ("sequences", "attention_mask", "loss_mask", "rollout_logprobs")
    order = []
    for s, e in batch.metadata["policy_prompt_boundaries"]:
        pid = int(uids[s]) * gs.num_shards + gs.shard
        path = parts / f"prompt_{pid:07d}.npz"
        if path.exists() and not gs.exact_gram:
            continue
        group = ray.put({k: batch[k][s:e].clone() for k in keys})
        rows, (groups, dims, params, world) = ray.get(
            trainer.policy_model.async_run_ray_method("pass_through", "gradsketch_probe", group))[0]
        _manifest(parts, Manifest(groups, dims, params, probe_info(trainer, world, saved)))
        rows["prompt"] = np.full(e - s, pid, dtype=np.int32)
        rows["correct"] = (reward[s:e] > 0).numpy()
        rows["length"] = length[s:e].numpy().astype(np.int32)
        if saved is not None:
            rows["logp_prev"] = saved.logp_policy(pid, e - s)
        rows.update(rollout_rows(batch, s, e))
        write_part(path, rows)
        order.append((pid, e - s))
    if gs.exact_gram:
        grams = ray.get(trainer.policy_model.async_run_ray_method("pass_through", "gradsketch_gram"))[0]
        write_gram(parts, order, grams)
    return assemble_cell(parts)


class SavedRollouts:
    """Takes the generator's place when re-scoring (gradsketch.rollouts): the r-th sample of a
    prompt is the r-th rollout an earlier probe saved of it, with that probe's sampler
    log-probabilities and reward. `rollouts` is the earlier probe's export_path or its
    rollouts.npz; prompt ids are resolved with this run's shard and num_shards."""

    def __init__(self, cfg):
        gs = cfg.trainer.gradsketch
        path = Path(gs.rollouts)
        z = _read(path / "gradsketch" / "rollouts.npz" if path.is_dir() else path)
        self.info = Manifest.parse(str(z.pop("manifest"))).info
        self.z, self.shard, self.num_shards = z, gs.shard, gs.num_shards
        self.rows = {int(p): np.flatnonzero(z["prompt"] == p) for p in np.unique(z["prompt"])}

    def _row(self, uid: str, rep: int) -> int:
        pid = int(uid) * self.num_shards + self.shard
        rows = self.rows.get(pid, [])
        if rep >= len(rows):
            raise ValueError(f"sample {rep} of prompt {pid} requested; {len(rows)} were saved")
        return rows[rep]

    def logp_policy(self, pid: int, n: int) -> np.ndarray:
        """The saving probe's log pi(o) of the first n saved rollouts of prompt pid."""
        return self.z["logp_policy"][self.rows[pid][:n]]

    async def generate(self, input_batch):
        z = self.z
        rows = [self._row(t.instance_id, t.repetition_id) for t in input_batch["trajectory_ids"]]
        span = lambda key, off, i: z[key][z[off][i] : z[off][i + 1]].tolist()
        response = [span("response_tokens", "response_offsets", i) for i in rows]
        return {"prompt_token_ids": [span("prompt_tokens", "prompt_offsets", i) for i in rows],
                "response_ids": response,
                "rollout_logprobs": [span("logp_tokens", "response_offsets", i) for i in rows],
                "rewards": [float(z["reward"][i]) for i in rows],
                "loss_masks": [[1] * len(r) for r in response], "stop_reasons": None,
                "rollout_metrics": None, "trajectory_ids": input_batch["trajectory_ids"]}


def merge(paths, out) -> Path:
    """One cell from several probes of the same checkpoint and prompt set, each a cell file or a
    probe's export_path. Rows are prompt-major, then in the order of `paths` within a prompt, so a
    prompt's first rollouts are the first probe's. Refuses cells that differ in layout, buckets,
    seeds, model, stage or streams, that hold exact Grams, or that share a sampling seed (they
    would hold the same rollouts)."""
    cells = [load_cell(Path(p) / "gradsketch" / "cell.npz" if Path(p).is_dir() else p) for p in paths]
    ref = cells[0]
    keys = sorted(k for k in ref.a if k != "manifest")
    prompts = np.unique(ref["prompt"])
    if any(k.startswith("gram__") for k in keys):
        raise ValueError("cells with exact Grams cannot be merged")
    for c in cells[1:]:
        checks = [("layout", (ref.manifest.groups, ref.manifest.dims, ref.manifest.params),
                   (c.manifest.groups, c.manifest.dims, c.manifest.params)),
                  ("arrays", keys, sorted(k for k in c.a if k != "manifest")),
                  ("prompts", prompts.tolist(), np.unique(c["prompt"]).tolist())]
        checks += [(k, ref.manifest.info.get(k), c.manifest.info.get(k)) for k in MERGE_MATCH]
        for what, a, b in checks:
            if a != b:
                raise ValueError(f"cannot merge {c.name} into {ref.name}: {what} differ ({b} vs {a})")
    seeds = [s for c in cells for s in np.atleast_1d(c.manifest.info.get("sampling_seed", [])).tolist()]
    if len(set(seeds)) < len(seeds):
        raise ValueError(f"sampling seeds {seeds} repeat: those probes drew the same rollouts")
    rows = [(c, np.flatnonzero(c["prompt"] == p)) for p in prompts for c in cells]
    info = dict(ref.manifest.info, sampling_seed=seeds,
                generations=sum(c.manifest.info.get("generations", 1) for c in cells),
                rollouts_per_prompt=sum(c.manifest.info.get("rollouts_per_prompt", 0) for c in cells))
    out = Path(out)
    return _save(out, Manifest(ref.manifest.groups, ref.manifest.dims, ref.manifest.params, info),
                 {k: np.concatenate([c[k][r] for c, r in rows]) for k in keys})


# ---------------------------------------------------------------- trace

class Tracer:
    """One part file per optimiser step: flat sketches of g, g / sqrt(v_hat), m and
    m_hat / sqrt(v_hat) under <stream>, per-group sketches under <stream>_grp, exact per-group
    squared norms under sq_<stream>, and lr, wd and clip, the factor min(1, max_norm / ||g||) the
    gradient was scaled by.

    record() must run after optimizer.step() and before zero_grad(): p.grad then still holds the
    clipped gradient Adam used, and the moments are already updated. v_hat, bias corrections and
    eps are those torch.optim.AdamW applies, so AdamW's step is theta <- fl32(1 - lr * wd) * theta
    - lr * upd. Hash tables are not cached, so nothing stays on the GPU between steps.
    """

    def __init__(self, model, optimizer, out_dir, buckets: int = 1024, flat_buckets: int = 4096,
                 seed: int = 0, max_norm: float = 0.0):
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        shards = layout(named)
        self.params = [p for _, p in named]
        self.opt, self.max_norm = optimizer, max_norm
        self.grp = Sketch(shards, buckets, seed)
        self.flat = Sketch(shards, flat_buckets, seed + 2, flat=True)
        self.dir = Path(out_dir)
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        if self.rank == 0:
            self.dir.mkdir(parents=True, exist_ok=True)
            counts = group_params(named)
            _manifest(self.dir, Manifest(self.grp.groups, [buckets] * len(self.grp.groups),
                                         [counts[g] for g in self.grp.groups], {
                "world_size": dist.get_world_size() if dist.is_initialized() else 1,
                "hash": "global", "seed": seed, "flat_seed": seed + 2, "flat_width": flat_buckets,
                "streams": STREAM_DOC}))

    @torch.no_grad()
    def record(self, grad_norm=None) -> None:
        pg = self.opt.param_groups[0]
        b1, b2 = pg["betas"]
        dev = _local(self.params[0]).device
        sk = {s: self.grp.zeros(dev) for s in STREAMS}
        fl = {s: self.flat.zeros(dev) for s in STREAMS}
        sq = {s: torch.zeros(len(self.grp.groups), dtype=torch.float64, device=dev) for s in STREAMS}
        step = 0
        for i, p in enumerate(self.params):
            st = self.opt.state.get(p)
            if p.grad is None or not st:
                continue
            step = int(st["step"])
            g, m = _local(p.grad), _local(st["exp_avg"])
            denom = _local(st["exp_avg_sq"]).sqrt() / math.sqrt(1 - b2**step) + pg["eps"]
            tg, tf = self.grp.table(i, dev), self.flat.table(i, dev)
            for s, x in (("g", g), ("g_v", g / denom), ("m", m), ("upd", m / (1 - b1**step) / denom)):
                self.grp.add_(sk[s], i, x, tg)
                self.flat.add_(fl[s], i, x, tf)
                self.grp.sqnorm_(sq[s], i, x)
        for d in (sk, fl, sq):
            for t in d.values():
                _allreduce(t)
        if self.rank == 0:
            clip = 1.0
            if self.max_norm > 0 and grad_norm is not None:  # the coefficient torch's clipping uses
                clip = min(1.0, self.max_norm / (float(grad_norm) + 1e-6))
            arrays = {"lr": np.float64(pg["lr"]), "wd": np.float64(pg["weight_decay"]),
                      "clip": np.float64(clip)}
            for s in STREAMS:
                arrays[s] = fl[s].cpu().numpy()
                arrays[f"{s}_grp"] = sk[s].cpu().numpy()
                arrays[f"sq_{s}"] = sq[s].cpu().numpy()
            write_part(self.dir / f"step_{step:07d}.npz", arrays)


def trace_dir(cfg) -> Path:
    return Path(cfg.trainer.export_path) / "gradsketch" / "trace_parts"


def tracer_for(worker) -> Tracer:
    """The tracer of a SkyRL policy worker, configured from trainer.gradsketch."""
    cfg, gs = worker.cfg, worker.cfg.gradsketch
    return Tracer(worker.model.model, worker.optimizer,
                  Path(cfg.export_path) / "gradsketch" / "trace_parts", gs.buckets, gs.flat_buckets,
                  gs.seed, cfg.policy.optimizer_config.max_grad_norm)


def run_info(cfg) -> dict:
    """The run description of a trace, from the full SkyRL config."""
    t, g, a, o = cfg.trainer, cfg.generator, cfg.trainer.algorithm, cfg.trainer.policy.optimizer_config
    n = g.n_samples_per_prompt
    return {"model": t.gradsketch.model_name or t.policy.model.path, "base_model": t.policy.model.path,
            "run": t.run_name,
            "trainer": f"{a.policy_loss_type} policy loss, clip {a.eps_clip_low}/{a.eps_clip_high}, "
                       f"{a.loss_reduction} reduction",
            "steps_per_batch": t.train_batch_size // t.policy_mini_batch_size * t.update_epochs_per_batch,
            "prompts_per_step": t.policy_mini_batch_size, "rollouts_per_prompt": n,
            "sequences_per_step": t.policy_mini_batch_size * n,
            "max_response_tokens": g.sampling_params.max_generate_length,
            "data": ", ".join(Path(str(d)).name for d in cfg.data.train_data),
            "objective": OBJECTIVES.get(a.advantage_estimator, a.advantage_estimator),
            "sampling": replay.describe(t.gradsketch),
            "optimizer": {"name": "AdamW", "lr": o.lr, "warmup_steps": o.num_warmup_steps,
                          "betas": list(o.adam_betas), "weight_decay": o.weight_decay,
                          "grad_clip_norm": o.max_grad_norm}}


def trace_callback():
    """A SkyRL training callback: writes the run description at the start of training and
    assembles the trace at the end."""
    from skyrl.train.utils.callbacks import TrainingCallback

    class TraceCallback(TrainingCallback):
        def on_train_start(self, trainer, callback_input, control):
            trace_dir(trainer.cfg).mkdir(parents=True, exist_ok=True)
            (trace_dir(trainer.cfg) / "run.json").write_text(json.dumps(run_info(trainer.cfg)))

        def on_train_end(self, trainer, callback_input, control):
            assemble_trace(trace_dir(trainer.cfg))

    return TraceCallback()


if __name__ == "__main__":
    # python -m collect.gradsketch <export_path>/gradsketch   (assembles whatever parts are there)
    # python -m collect.gradsketch merge <cell or export_path>... -o merged.npz
    if sys.argv[1] == "merge":
        import argparse

        ap = argparse.ArgumentParser(prog="python -m collect.gradsketch merge")
        ap.add_argument("cells", nargs="+")
        ap.add_argument("-o", "--out", required=True)
        a = ap.parse_args(sys.argv[2:])
        print(merge(a.cells, a.out))
        sys.exit()
    root = Path(sys.argv[1])
    for sub, fn in (("probe_parts", assemble_cell), ("trace_parts", assemble_trace)):
        if (root / sub / "manifest.json").exists():
            print(fn(root / sub))
