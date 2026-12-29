"""The per-trajectory probe loop and its streams, the probe driver, part files assembling into a Cell
and a rollout file, and re-scoring saved rollouts."""
import asyncio
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from collect import gradsketch as gs
from collect.tests.models import TinyLM, Wrapper
from gradgeom.data import Manifest, load_cell

B, L, R = 5, 12, 7  # trajectories, padded sequence length, response width
T = 0.7  # sampling temperature


class Batch(dict):
    metadata: dict


def batch(uids=("3", "3", "8", "8", "8")):
    g = torch.Generator().manual_seed(4)
    attn = torch.ones(B, L, dtype=torch.long)
    loss_mask = torch.ones(B, R)
    for i in range(B):  # left padding and right-aligned responses of different lengths
        attn[i, : i % 3] = 0
        loss_mask[i, : i % 4] = 0
    b = Batch({"sequences": torch.randint(0, 17, (B, L), generator=g), "attention_mask": attn,
               "loss_mask": loss_mask, "response_mask": loss_mask.clone(),
               "rollout_logprobs": -3 * torch.rand(B, R, generator=g),
               "rewards": torch.tensor([[1.0], [-1.0], [0.0], [1.0], [-1.0]])})
    b.metadata = {"uids": list(uids), "policy_prompt_boundaries": boundaries(uids)}
    return b


def boundaries(uids):
    cuts = [0] + [i for i in range(1, len(uids)) if uids[i] != uids[i - 1]] + [len(uids)]
    return list(zip(cuts[:-1], cuts[1:]))


def to_batch(out, uids):
    """A generator output as SkyRL's convert_to_training_input lays it out: left-padded sequences,
    right-aligned response tensors, the reward on the last response token."""
    P, Rs = out["prompt_token_ids"], out["response_ids"]
    n, W, S = len(P), max(map(len, Rs)), max(len(p) + len(r) for p, r in zip(P, Rs))
    b = Batch({"sequences": torch.zeros(n, S, dtype=torch.long),
               "attention_mask": torch.zeros(n, S, dtype=torch.long), "loss_mask": torch.zeros(n, W),
               "rollout_logprobs": torch.zeros(n, W), "rewards": torch.zeros(n, W)})
    for i in range(n):
        tok, k = P[i] + Rs[i], len(Rs[i])
        b["sequences"][i, S - len(tok):] = torch.tensor(tok)
        b["attention_mask"][i, S - len(tok):] = 1
        b["loss_mask"][i, W - k:] = 1
        b["rollout_logprobs"][i, W - k:] = torch.tensor(out["rollout_logprobs"][i])
        b["rewards"][i, -1] = out["rewards"][i]
    b["response_mask"] = b["loss_mask"].clone()
    b.metadata = {"uids": list(uids), "policy_prompt_boundaries": boundaries(uids)}
    return b


def settings(**kw):
    return SimpleNamespace(**{"buckets": 32, "flat_buckets": 48, "flat": False, "group_by": "component",
                              "seed": 7, "streams": ["is"], "is_clip": 2.0, "exact_gram": False,
                              "rollouts": "", "model_name": "", "stage": "base", "collection": "", "shard": 0,
                              "num_shards": 1, **kw})


def worker(**kw):
    torch.manual_seed(0)
    cfg = SimpleNamespace(gradsketch=settings(**kw), algorithm=SimpleNamespace(temperature=T))
    return SimpleNamespace(cfg=cfg, model=Wrapper(TinyLM()))


def score(w, b, i, stream="is", clip=2.0):
    """sum_t w_t grad log pi(o_t) and log pi(o_i), computed directly."""
    w.model.zero_grad()
    mask = b["loss_mask"][i: i + 1]
    lp = w.model(b["sequences"][i: i + 1], b["loss_mask"].shape[1], temperature=T)
    ratio = torch.exp(lp.detach() - b["rollout_logprobs"][i: i + 1])
    wt = {"raw": 1.0, "is": ratio, "tis": ratio.clamp(max=clip)}[stream]
    (wt * lp * mask).sum().backward()
    return [p.grad.clone() for p in w.model.model.parameters()], (lp * mask).sum().item()


@pytest.mark.parametrize("mode", [dict(), dict(streams=["tis"], is_clip=1.5), dict(streams=["raw"]),
                                  dict(streams=["is", "raw", "tis"], is_clip=1.2)])
def test_probe_rows_are_sketches_of_the_score(mode):
    w, b = worker(**mode), batch()
    rows, (groups, dims, params, world) = gs.probe_group(w, b)
    assert all(p.grad is None for p in w.model.parameters()) and world == 1
    named = list(w.model.model.named_parameters())
    sk = [gs.Sketch(gs.layout(named), 32, 7 + k) for k in (0, 1)]
    assert groups == sk[0].groups and dims == [32] * len(groups)
    assert params == [sum(p.numel() for n, p in named if gs.param_group(n) == g) for g in groups]
    streams, clip = mode.get("streams", ["is"]), mode.get("is_clip", 2.0)
    assert sorted(rows) == sorted(gs.stream_keys(streams) + ["sketch2", "sqnorm", "logp_policy",
                                                              "logp_sample"])
    for i in range(B):
        for key, stream in zip(gs.stream_keys(streams), streams):
            grads, lp = score(w, b, i, stream, clip)
            np.testing.assert_allclose(rows[key][i], sk[0](grads).numpy(), rtol=1e-5, atol=1e-6)
            if key == "sketch":
                np.testing.assert_allclose(rows["sketch2"][i], sk[1](grads).numpy(), rtol=1e-5, atol=1e-6)
                sq = torch.zeros(len(groups), dtype=torch.float64)
                for j, x in enumerate(grads):
                    sk[0].sqnorm_(sq, j, x)
                np.testing.assert_allclose(rows["sqnorm"][i], sq.numpy(), rtol=1e-6)
                assert rows["logp_policy"][i] == pytest.approx(lp, rel=1e-6)
        want = float((b["rollout_logprobs"][i].double() * b["loss_mask"][i]).sum())
        assert rows["logp_sample"][i] == pytest.approx(want, rel=1e-6)


def test_plain_rows_sum_to_the_batch_score():
    """Gradients do not leak between trajectories, and each is a plain sum over its tokens."""
    w, b = worker(streams=["raw"]), batch()
    rows, _ = gs.probe_group(w, b)
    w.model.zero_grad()
    (w.model(b["sequences"], R, temperature=T) * b["loss_mask"]).sum().backward()
    sk = gs.Sketch(gs.layout(list(w.model.model.named_parameters())), 32, 7)
    np.testing.assert_allclose(rows["sketch"].astype(np.float64).sum(0),
                               sk([p.grad for p in w.model.model.parameters()]).numpy(),
                               rtol=1e-4, atol=1e-5)


def test_raw_equals_is_when_the_sampler_is_the_policy():
    w, b = worker(streams=["is", "raw", "tis"], is_clip=1.0), batch()
    with torch.no_grad():
        b["rollout_logprobs"] = w.model(b["sequences"], R, temperature=T) * b["loss_mask"]
    rows, _ = gs.probe_group(w, b)
    np.testing.assert_allclose(rows["sketch"], rows["sketch_raw"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rows["sketch_tis"], rows["sketch_raw"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rows["logp_policy"], rows["logp_sample"], rtol=1e-6)


def test_token_weights():
    g = torch.Generator().manual_seed(0)
    lp, lps = -4 * torch.rand(1000, generator=g), -4 * torch.rand(1000, generator=g)
    lps[:3] = torch.tensor([-100.0, 100.0, -1e9])  # log-ratios beyond the +-20 clamp
    w_is, w_tis = gs.token_weights("is", lp, lps, 2.0), gs.token_weights("tis", lp, lps, 2.0)
    assert torch.all(gs.token_weights("raw", lp, lps, 2.0) == 1)
    assert torch.all(w_tis <= w_is) and torch.all(w_tis <= 2.0)
    assert torch.equal(w_tis, w_is.clamp(max=2.0)) and (w_is > 2.0).any()
    np.testing.assert_allclose(w_is[3:], torch.exp(lp - lps)[3:], rtol=1e-6)
    assert w_is[0] == pytest.approx(math.exp(20)) and w_is[1] == pytest.approx(math.exp(-20))


def test_flat_layout():
    w, b = worker(flat=True), batch()
    rows, (groups, dims, params, _) = gs.probe_group(w, b)
    named = list(w.model.model.named_parameters())
    assert groups == ["all"] and dims == [48] and params == [sum(p.numel() for _, p in named)]
    assert rows["sketch"].shape == (B, 48) and rows["sqnorm"].shape == (B, 1)
    flat = [gs.Sketch(gs.layout(named), 48, 7 + 2 + k, flat=True) for k in (0, 1)]
    for i in range(B):
        grads, _ = score(w, b, i)
        np.testing.assert_allclose(rows["sketch"][i], flat[0](grads).numpy(), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(rows["sketch2"][i], flat[1](grads).numpy(), rtol=1e-5, atol=1e-6)
        assert rows["sqnorm"][i, 0] == pytest.approx(sum(float((x.double() ** 2).sum()) for x in grads))


def test_layer_groups():
    w, b = worker(group_by="layer"), batch()
    rows, (groups, _, params, _) = gs.probe_group(w, b)
    assert groups == ["embed", "layer_000", "layer_001", "final_norm", "lm_head"]
    named = list(w.model.model.named_parameters())
    assert params == [sum(p.numel() for n, p in named if gs.param_group(n, "layer") == g) for g in groups]
    grads, _ = score(w, b, 2)
    sk = gs.Sketch(gs.layout(named, by="layer"), 32, 7)
    np.testing.assert_allclose(rows["sketch"][2], sk(grads).numpy(), rtol=1e-5, atol=1e-6)


def trainer(tmp_path, w, calls, generator=None, **kw):
    def run(dispatch, method, *args):
        calls.append(method)
        w.cfg.gradsketch = settings(**kw)
        return [gs.probe_group(w, *args) if method == "gradsketch_probe" else gs.exact_gram(w)]

    cfg = SimpleNamespace(export_path=str(tmp_path), gradsketch=settings(**kw), seed=42,
                          policy=SimpleNamespace(model=SimpleNamespace(path="tiny"), sequence_parallel_size=1))
    return SimpleNamespace(cfg=SimpleNamespace(trainer=cfg, generator=SimpleNamespace(n_samples_per_prompt=3)),
                           policy_model=SimpleNamespace(async_run_ray_method=run), generator=generator,
                           dispatch=SimpleNamespace(_ensure_on_gpu=lambda *a, **k: None))


@pytest.fixture
def fake_ray(monkeypatch):
    monkeypatch.setitem(sys.modules, "ray", SimpleNamespace(put=lambda x: x, get=lambda x: x))


def test_probe_driver(tmp_path, fake_ray):
    w, b = worker(), batch()
    calls = []
    cell = load_cell(gs.probe(trainer(tmp_path / "a", w, calls), b))
    assert list(cell["prompt"]) == [3, 3, 8, 8, 8] and list(cell["correct"]) == [1, 0, 0, 1, 0]
    assert list(cell["length"]) == [7, 6, 5, 4, 7] and cell["length"].dtype == np.int32
    assert "logp_prev" not in cell.a and not any(k.startswith("gram__") for k in cell.a)
    info = cell.manifest.info
    assert info["stream"] == "score gradient, token-level importance-sampling corrected (untruncated)"
    assert info["stage"] == info["sampled_at"] == info["scored_at"] == "base"
    assert info["hash"] == "global" and info["seeds"] == [7, 8] and info["sketch"] == "per-group"
    assert info["streams"] == ["is"] and info["tis_clip"] == 2.0 and info["sampling_seed"] == 42
    assert info["generations"] == 1 and info["rollouts_per_prompt"] == 3
    (tmp_path / "a" / "gradsketch" / "probe_parts" / "prompt_0000008.npz").unlink()
    calls.clear()
    again = load_cell(gs.probe(trainer(tmp_path / "a", w, calls), b))  # resumes: prompt 8 only
    assert calls == ["gradsketch_probe"] and again.n == 5
    np.testing.assert_allclose(again["sketch"], cell["sketch"], rtol=1e-5, atol=1e-6)
    shard = load_cell(gs.probe(trainer(tmp_path / "s", w, calls, shard=1, num_shards=4), b))
    assert list(shard["prompt"]) == [13, 13, 33, 33, 33]  # row indices into the full prompt set
    raw = load_cell(gs.probe(trainer(tmp_path / "p", w, calls, streams=["raw"]), b))
    assert raw.manifest.info["stream"] == "score gradient"
    assert gs.stream_name(["tis"], 3.0).endswith("(truncated at 3)")
    assert gs.stream_name(["is", "raw", "tis"], 2.0, "step 21") == (
        "score gradient at step 21: sketch = token IS, sketch_raw = none, "
        "sketch_tis = token IS truncated at tis_clip")
    with pytest.raises(ValueError):  # a different collection into an existing directory
        (tmp_path / "a" / "gradsketch" / "probe_parts" / "prompt_0000003.npz").unlink()
        gs.probe(trainer(tmp_path / "a", w, calls, streams=["raw"]), b)
    for bad in (dict(streams=[]), dict(streams=["is", "is"]), dict(streams=["loss"]),
                dict(exact_gram=True, num_shards=2)):
        with pytest.raises(ValueError):
            gs.probe(trainer(tmp_path / "bad", w, calls, **bad), b)


def test_rollout_dump(tmp_path, fake_ray):
    w, b = worker(), batch()
    gs.probe(trainer(tmp_path, w, []), b)
    cell = load_cell(tmp_path / "gradsketch" / "cell.npz")
    with np.load(tmp_path / "gradsketch" / "rollouts.npz") as z:
        r = {k: z[k] for k in z.files}
    assert cell.manifest.dump() == str(r["manifest"])
    for k in ("prompt", "logp_policy", "logp_sample"):
        np.testing.assert_array_equal(r[k], cell[k])
    np.testing.assert_array_equal(r["reward"], b["rewards"].sum(-1).double().numpy())
    po, ro = r["prompt_offsets"], r["response_offsets"]
    assert len(po) == len(ro) == B + 1 and np.array_equal(np.diff(ro), cell["length"])
    for i in range(B):
        real = b["sequences"][i][b["attention_mask"][i].bool()].tolist()
        assert r["prompt_tokens"][po[i]:po[i + 1]].tolist() + r["response_tokens"][ro[i]:ro[i + 1]].tolist() == real
        np.testing.assert_array_equal(r["logp_tokens"][ro[i]:ro[i + 1]],
                                      b["rollout_logprobs"][i, R - cell["length"][i]:].numpy())
    assert r["prompt_tokens"].dtype == r["response_tokens"].dtype == np.int32


def test_rescoring_reproduces_a_direct_probe(tmp_path, fake_ray):
    """Saved rollouts scored under the same checkpoint give the direct probe's arrays, with the
    original sampler's log-probabilities and the probe's own logp_policy as logp_prev."""
    streams = ["is", "raw", "tis"]
    w, b = worker(streams=streams), batch()
    direct = load_cell(gs.probe(trainer(tmp_path / "a", w, [], streams=streams), b))
    saved = gs.SavedRollouts(SimpleNamespace(trainer=SimpleNamespace(gradsketch=settings(rollouts=str(tmp_path / "a")))))
    uids = b.metadata["uids"]
    ids = [SimpleNamespace(instance_id=u, repetition_id=r) for u, r in zip(uids, (0, 1, 0, 1, 2))]
    out = asyncio.run(saved.generate({"trajectory_ids": ids}))
    assert [len(x) for x in out["response_ids"]] == list(direct["length"])
    t = trainer(tmp_path / "b", worker(streams=streams), [], generator=saved, streams=streams,
                stage="step 1")
    again = load_cell(gs.probe(t, to_batch(out, uids)))
    for k in ("prompt", "correct", "length", "logp_sample"):
        np.testing.assert_array_equal(again[k], direct[k])
    for k in ("sketch", "sketch2", "sketch_raw", "sketch_tis", "sqnorm", "logp_policy"):
        np.testing.assert_allclose(again[k], direct[k], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(again["logp_prev"], direct["logp_policy"])
    info = again.manifest.info
    assert info["stage"] == "base scored at step 1" and info["sampled_at"] == "base"
    assert info["scored_at"] == "step 1" and info["sampling_seed"] == 42
    assert info["stream"].startswith("score gradient at step 1: sketch = token IS, sketch_raw = none")
    assert info["logp"].endswith("logp_prev: base training stack")
    rescored = gs.SavedRollouts(SimpleNamespace(trainer=SimpleNamespace(
        gradsketch=settings(rollouts=str(tmp_path / "b" / "gradsketch" / "rollouts.npz")))))
    np.testing.assert_array_equal(rescored.z["response_tokens"], saved.z["response_tokens"])
    with pytest.raises(ValueError):  # more samples than were saved
        asyncio.run(saved.generate({"trajectory_ids": [SimpleNamespace(instance_id="3", repetition_id=2)]}))


def test_parts_assemble_into_a_cell(tmp_path):
    parts = tmp_path / "gradsketch" / "probe_parts"
    parts.mkdir(parents=True)
    m = Manifest(["embed", "lm_head"], [4, 4], [100, 200], {"model": "m", "stage": "base",
                 "stream": "score gradient", "seeds": [0, 1], "hash": "global"})
    gs._manifest(parts, m)
    rng = np.random.default_rng(0)
    written = {}
    for pid, n in ((300, 2), (5, 3), (40, 1)):  # written out of order
        rows = {"sketch": rng.normal(size=(n, 8)).astype(np.float32),
                "sketch2": rng.normal(size=(n, 8)).astype(np.float32),
                "sqnorm": rng.random((n, 2)), "prompt": np.full(n, pid, dtype=np.int32),
                "correct": rng.random(n) > 0.5, "length": rng.integers(1, 9, n).astype(np.int32),
                "logp_policy": -rng.random(n), "logp_sample": -rng.random(n)}
        gs.write_part(parts / f"prompt_{pid:07d}.npz", rows)
        written[pid] = rows
    cell = load_cell(gs.assemble_cell(parts))
    assert not list(parts.parent.glob("*.tmp*")) and not (parts.parent / "rollouts.npz").exists()
    assert cell.n == 6 and list(cell["prompt"]) == [5, 5, 5, 40, 300, 300]
    for k in written[5]:
        np.testing.assert_array_equal(cell[k], np.concatenate([written[p][k] for p in (5, 40, 300)]))
    assert cell["sketch"].dtype == np.float32 and cell["correct"].dtype == bool
    assert cell.manifest.dump() == m.dump()
    assert cell.sketch("embed").shape == (6, 4) and [p for p, _ in cell.prompts()] == [5, 40, 300]
    with pytest.raises(ValueError):  # a rerun into the same directory must be the same collection
        gs._manifest(parts, Manifest(["embed", "lm_head"], [8, 8], [100, 200], m.info))
