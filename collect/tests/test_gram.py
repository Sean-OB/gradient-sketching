"""Exact per-group Grams: against brute-force dot products of full gradients, under simulated and
real (FSDP2 over gloo) sharding, in cell row order, and as input to the sketch validation."""
import socket
import sys

import numpy as np
import pytest
import torch

from analysis import sketch_validation as sv
from collect import gradsketch as gs
from collect.tests.test_probe import B, batch, score, trainer, worker
from gradgeom.data import load_cell


def brute_force(w, b, stream="raw", by="component"):
    """{group: Gram} and the full Gram from each trajectory's full gradient, in float64."""
    named = list(w.model.model.named_parameters())
    grads = [[g.double().reshape(-1) for g in score(w, b, i, stream)[0]] for i in range(len(b["sequences"]))]
    out = {}
    for j, (n, _) in enumerate(named):
        X = torch.stack([g[j] for g in grads])
        out[gs.param_group(n, by)] = out.get(gs.param_group(n, by), 0) + (X @ X.T).numpy()
    return out, sum(out.values()), grads


@pytest.mark.parametrize("by", ["component", "layer"])
def test_exact_gram_is_the_brute_force_gram(by):
    w, b = worker(streams=["raw", "is"], exact_gram=True, group_by=by), batch()
    for s, e in ((0, 2), (2, 5)):  # two prompt groups: the Gram spans both
        gs.probe_group(w, {k: v[s:e] for k, v in b.items()})
    grams = gs.exact_gram(w)
    want, full, _ = brute_force(worker(group_by=by), b, by=by)
    assert list(grams) == list(want) and all(G.dtype == np.float64 for G in grams.values())
    for g in want:
        np.testing.assert_allclose(grams[g], want[g], rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(sum(grams.values()), full, rtol=1e-6)
    assert gs.exact_gram(w)["embed"].shape == (0, 0)  # the held gradients are released


@pytest.mark.parametrize("world", [1, 2, 4])
def test_local_grams_sum_to_the_gram_over_ranks(world, monkeypatch):
    monkeypatch.setattr(gs, "GRAM_CHUNK", 7)  # blocks smaller than one parameter
    w, b = worker(), batch()
    want, full, grads = brute_force(w, b)
    named = list(w.model.model.named_parameters())
    total = 0
    for r in range(world):
        sk = gs.Sketch(gs.layout(named, r, world), 16, 0)
        snaps = [[x.reshape(p.shape).chunk(world)[r].reshape(-1) if r < len(x.reshape(p.shape).chunk(world))
                  else x[:0] for x, (_, p) in zip(g, named)] for g in grads]
        total = total + gs.local_gram(snaps, sk, "cpu")
    for k, g in enumerate(sk.groups):
        np.testing.assert_allclose(total[k].numpy(), want[g], rtol=1e-12, atol=1e-12)


def _fsdp_worker(rank, world, port, out):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    try:
        from torch.distributed.fsdp import fully_shard
    except ImportError:  # torch < 2.6
        from torch.distributed._composable.fsdp import fully_shard

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    w, b = worker(streams=["raw", "tis"], exact_gram=True), batch()
    mesh = init_device_mesh("cpu", (world,))
    for layer in w.model.model.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(w.model.model, mesh=mesh)
    rows = [gs.probe_group(w, {k: v[s:e] for k, v in b.items()}) for s, e in ((0, 2), (2, 5))]
    grams = gs.exact_gram(w)
    if rank == 0:
        arrays = {k: np.concatenate([r[0][k] for r in rows]) for k in rows[0][0]}
        np.savez(out, **arrays, **{f"gram__{g}": G for g, G in grams.items()})
    dist.destroy_process_group()


@pytest.mark.parametrize("world", [1, 2, 4])
def test_fsdp_probe_does_not_depend_on_the_world_size(world, tmp_path):
    import torch.multiprocessing as mp

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_fsdp_worker, args=(world, port, str(tmp_path / "r.npz")), nprocs=world)
    got = np.load(tmp_path / "r.npz")
    w, b = worker(streams=["raw", "tis"], exact_gram=True), batch()
    ref = gs.probe_group(w, b)[0]
    grams = gs.exact_gram(w)
    for k in ref:
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-5, atol=1e-6)
    for g in grams:
        np.testing.assert_allclose(got[f"gram__{g}"], grams[g], rtol=1e-6, atol=1e-9)


@pytest.fixture
def fake_ray(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda x: x, get=lambda x: x))


def test_cell_grams_follow_the_cell_rows(tmp_path, fake_ray):
    """Prompts probed out of id order: the Gram rows are permuted to the cell's."""
    kw = dict(streams=["raw"], exact_gram=True, buckets=32)
    b = batch(uids=("8", "8", "8", "3", "3"))
    cell = load_cell(gs.probe(trainer(tmp_path, worker(**kw), [], **kw), b))
    assert list(cell["prompt"]) == [3, 3, 8, 8, 8]
    want, full, _ = brute_force(worker(), b)
    perm = [3, 4, 0, 1, 2]
    np.testing.assert_allclose(cell["gram__full"], full[np.ix_(perm, perm)], rtol=1e-6)
    for k, g in enumerate(cell.manifest.groups):
        np.testing.assert_allclose(cell[f"gram__{g}"], want[g][np.ix_(perm, perm)], rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.diag(cell[f"gram__{g}"]), cell["sqnorm"][:, k], rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(cell.gram(), cell.gram(cell.manifest.groups), rtol=1e-12)
    again = load_cell(gs.probe(trainer(tmp_path, worker(**kw), [], **kw), b))  # probes every prompt
    np.testing.assert_allclose(again["gram__full"], cell["gram__full"], rtol=1e-6)
    (tmp_path / "gradsketch" / "probe_parts" / "prompt_0000003.npz").unlink()
    with pytest.raises(ValueError):  # a Gram no longer matching its parts is refused
        gs.assemble_cell(tmp_path / "gradsketch" / "probe_parts")


def test_sketch_validation_runs_on_a_validation_cell(tmp_path, fake_ray):
    kw = dict(streams=["raw"], exact_gram=True, buckets=32)
    cell = load_cell(gs.probe(trainer(tmp_path, worker(**kw), [], **kw), batch()))
    curves = sv.cost_curves(cell, budgets=(8, 16, 32))
    assert set(curves) == set(sv.FAMILIES)
    D, e = zip(*[(p[0], p[1]) for p in curves["all parameters"]["points"]])
    assert D == tuple(8 * len(cell.manifest.groups) * k for k in (1, 2, 4)) and np.all(np.isfinite(e))
    split = sv.seed_split(cell)
    assert split["n"] == B and all(np.isfinite(v) for v in split.values())
    assert split["norm_ratio_mean"] == pytest.approx(1.0, abs=0.5)
    assert sv.componentwise(cell, width=32) and sv.matched_budget(cell, width=32)
