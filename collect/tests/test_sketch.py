"""The torch sketch against the analysis-side hash, under simulated and real sharding."""
import numpy as np
import pytest
import torch

from collect import gradsketch as gs
from gradgeom.sketch import CountSketch
from gradgeom.sketch import hash_coords as np_hash_coords

IDX = np.concatenate([np.arange(4096), np.random.default_rng(0).integers(0, 2**63 - 1, 4096),
                      [2**62, 2**63 - 1]])

# a Qwen3-like parameter list with row counts that do not divide the world sizes tested
SHAPES = [("model.embed_tokens.weight", (13, 6)),
          ("model.layers.0.self_attn.q_proj.weight", (9, 6)),
          ("model.layers.0.self_attn.q_norm.weight", (3,)),
          ("model.layers.0.mlp.up_proj.weight", (5, 6)),
          ("model.layers.0.input_layernorm.weight", (6,)),
          ("model.layers.0.post_attention_layernorm.weight", (6,)),
          ("model.layers.1.self_attn.o_proj.weight", (6, 6)),
          ("model.layers.1.mlp.down_proj.weight", (6, 7)),
          ("model.norm.weight", (6,)),
          ("lm_head.weight", (13, 6))]
GROUPS = ["embed", "layer_000.attn", "layer_000.attn", "layer_000.mlp", "layer_000.norm",
          "layer_000.norm", "layer_001.attn", "layer_001.mlp", "final_norm", "lm_head"]


def params(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [(n, torch.randn(s, generator=g, dtype=torch.float64)) for n, s in SHAPES]


def full_sketch(named, buckets=16, seed=5, flat=False):
    sk = gs.Sketch(gs.layout(named), buckets, seed, flat=flat)
    return sk([p for _, p in named])


@pytest.mark.parametrize("d", [1, 3, 1000, 1024, 4096])
@pytest.mark.parametrize("seed", [0, 1, 12345, 2**40 + 7])
def test_hash_is_bit_identical_to_analysis_side(d, seed):
    bucket, sign = gs.hash_coords(torch.from_numpy(IDX.astype(np.int64)), d, seed)
    ref_bucket, ref_sign = np_hash_coords(IDX.astype(np.uint64), d, seed)
    assert np.array_equal(bucket.numpy(), ref_bucket)
    assert np.array_equal(sign.numpy(), ref_sign)


def test_flat_sketch_is_the_analysis_count_sketch():
    x = torch.randn(3000, dtype=torch.float64)
    ours = gs.Sketch([gs.Shard("all", 0, 3000)], 256, 11, flat=True)([x])
    np.testing.assert_allclose(ours.numpy(), CountSketch(3000, 256, 11)(x.numpy())[0], atol=1e-12)


def test_groups():
    assert [gs.param_group(n) for n, _ in SHAPES] == GROUPS
    sk = gs.Sketch(gs.layout(params()), 16, 0)
    assert sk.groups == list(dict.fromkeys(GROUPS)) and sk.width == 16 * len(sk.groups)


def test_row_span_is_torch_chunk():
    for rows in range(1, 18):
        for world in range(1, 9):
            chunks = torch.arange(rows).chunk(world)
            for r in range(world):
                lo, hi = gs.row_span(rows, r, world)
                want = chunks[r].tolist() if r < len(chunks) else []
                assert list(range(lo, hi)) == want


@pytest.mark.parametrize("world", [1, 2, 4])
@pytest.mark.parametrize("flat", [False, True])
def test_sharded_sketch_equals_unsharded(world, flat):
    named = params()
    ref = full_sketch(named, flat=flat)
    total = torch.zeros_like(ref)
    sq_ref = torch.zeros(len(set(GROUPS)), dtype=torch.float64)
    sq = torch.zeros_like(sq_ref)
    unsharded = gs.Sketch(gs.layout(named), 16, 5)
    for i, (_, p) in enumerate(named):
        unsharded.sqnorm_(sq_ref, i, p)
    for r in range(world):
        sk = gs.Sketch(gs.layout(named, r, world), 16, 5, flat=flat)
        local = [p.chunk(world)[r] if r < len(p.chunk(world)) else p[:0] for _, p in named]
        total += sk(local)
        if not flat:
            for i, x in enumerate(local):
                sk.sqnorm_(sq, i, x)
    np.testing.assert_allclose(total.numpy(), ref.numpy(), rtol=0, atol=1e-12)
    if not flat:
        np.testing.assert_allclose(sq.numpy(), sq_ref.numpy(), rtol=1e-14)


def test_exact_group_norms():
    named = params()
    sk = gs.Sketch(gs.layout(named), 16, 0)
    sq = torch.zeros(len(sk.groups), dtype=torch.float64)
    for i, (_, p) in enumerate(named):
        sk.sqnorm_(sq, i, p)
    for gi, g in enumerate(sk.groups):
        want = sum(float((p**2).sum()) for (n, p) in named if gs.param_group(n) == g)
        assert sq[gi].item() == pytest.approx(want, rel=1e-14)


def test_linearity():
    a, b = params(1), params(2)
    mix = [(n, 0.3 * x - 2.0 * y) for (n, x), (_, y) in zip(a, b)]
    np.testing.assert_allclose(full_sketch(mix).numpy(),
                               (0.3 * full_sketch(a) - 2.0 * full_sketch(b)).numpy(), atol=1e-12)


def test_cached_and_chunked_tables_agree(monkeypatch):
    named = params()
    flats = [p for _, p in named]
    cached = gs.Sketch(gs.layout(named), 16, 5, cache=True)(flats)
    monkeypatch.setattr(gs, "CHUNK", 7)
    chunked = gs.Sketch(gs.layout(named), 16, 5)(flats)
    np.testing.assert_allclose(cached.numpy(), chunked.numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(cached.numpy(), full_sketch(named).numpy(), rtol=0, atol=1e-12)


def _dtensor_worker(rank, world, port, out):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    try:
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    except ImportError:  # torch < 2.5
        from torch.distributed._tensor import Replicate, Shard, distribute_tensor

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    mesh = init_device_mesh("cpu", (world,))
    named = [(n, distribute_tensor(p, mesh, [Replicate() if n == "model.norm.weight" else Shard(0)]))
             for n, p in params()]
    for flat in (False, True):
        sk = gs.Sketch(gs.layout(named), 16, 5, flat=flat)
        s = gs._allreduce(sk([gs._local(p) for _, p in named]))
        if rank == 0:
            torch.save(s, f"{out}_{int(flat)}.pt")
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_dtensor_shards_reduce_to_the_unsharded_sketch(world, tmp_path):
    import socket

    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_dtensor_worker, args=(world, port, str(tmp_path / "s")), nprocs=world)
    for flat in (False, True):
        got = torch.load(tmp_path / f"s_{int(flat)}.pt")
        np.testing.assert_allclose(got.numpy(), full_sketch(params(), flat=flat).numpy(), atol=1e-12)
