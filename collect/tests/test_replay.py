"""The rollout cache (write / read round trip) and the offline replay (grouping, order, determinism)."""
import asyncio
import random
from types import SimpleNamespace

import numpy as np
import pytest

from collect import replay

N = 4  # rollouts per prompt


def batch(step, groups=3, logprobs=True):
    """A GeneratorOutput whose rows identify themselves: response [step, group, rollout, ...]."""
    rng = np.random.default_rng(step)
    out = {k: [] for k in ("prompt_token_ids", "response_ids", "rollout_logprobs", "loss_masks",
                           "rewards", "stop_reasons")}
    uids = []
    for g in range(groups):
        prompt = rng.integers(0, 1000, 3 + g).tolist()
        for r in range(N):
            n = 1 + (g + r) % 5
            out["prompt_token_ids"].append(prompt)
            out["response_ids"].append([step, g, r] + rng.integers(0, 1000, n).tolist())
            out["rollout_logprobs"].append((-rng.random(n + 3)).tolist())
            out["loss_masks"].append([1] * (n + 2) + [r % 2])
            out["rewards"].append(1.0 if (step + g + r) % 3 == 0 else -1.0)
            out["stop_reasons"].append("length" if r == 3 else "stop")
            uids.append(f"{step * 100 + g}")
    if not logprobs:
        out["rollout_logprobs"] = None
    return out, uids


def cache(root, steps=(1, 2, 3), **kw):
    written = {}
    for s in steps:
        out, uids = batch(s, **kw)
        replay.write_batch(root, s, out, uids)
        written[s] = (out, uids)
    return written


@pytest.mark.parametrize("logprobs", [True, False])
def test_round_trip(tmp_path, logprobs):
    out, uids = batch(7, logprobs=logprobs)
    path = replay.write_batch(tmp_path, 7, out, uids)
    assert path.name == "step_000007" and not list(tmp_path.glob("*.tmp"))
    back = replay.read_batch(path)
    for k in ("prompt_token_ids", "response_ids", "loss_masks", "rewards", "stop_reasons"):
        assert back[k] == out[k], k
    assert back["uids"] == uids
    if logprobs:
        for a, b in zip(back["rollout_logprobs"], out["rollout_logprobs"]):
            np.testing.assert_array_equal(a, np.float32(b))
    else:
        assert back["rollout_logprobs"] is None
    assert np.load(path / "prompt_ids.npy").dtype == np.int32


def test_rewriting_a_step_replaces_it(tmp_path):
    out, uids = batch(1)
    replay.write_batch(tmp_path, 1, out, uids)
    out2, uids2 = batch(2)
    replay.write_batch(tmp_path, 1, out2, uids2)
    assert replay.read_batch(tmp_path / "step_000001")["response_ids"] == out2["response_ids"]
    assert [p.name for p in replay.batches(tmp_path)] == ["step_000001"]


def test_mismatched_lengths_are_refused(tmp_path):
    out, uids = batch(1)
    out["loss_masks"][0] = out["loss_masks"][0][:-1]
    with pytest.raises(ValueError):
        replay.write_batch(tmp_path, 1, out, uids)


def request(groups, phase="train"):
    return {"prompts": [[{"role": "user", "content": "x"}]] * (groups * N),
            "batch_metadata": SimpleNamespace(global_step=1, training_phase=phase)}


def serve(gen, groups):
    return asyncio.run(gen.generate(request(groups)))


def blocks(out):
    """(step, group) of every n-row block, checking that each block is one whole cached group."""
    ids = []
    for lo in range(0, len(out["response_ids"]), N):
        rows = out["response_ids"][lo: lo + N]
        assert [r[2] for r in rows] == list(range(N)), "a block is not one group's rollouts in order"
        assert len({(r[0], r[1]) for r in rows}) == 1
        assert len({tuple(p) for p in out["prompt_token_ids"][lo: lo + N]}) == 1
        ids.append((rows[0][0], rows[0][1]))
    return ids


def test_replay_serves_whole_groups_once_per_pass(tmp_path):
    written = cache(tmp_path)
    gen = replay.ReplayGenerator(tmp_path, N, seed=5)
    first = [serve(gen, 2) for _ in range(4)] + [serve(gen, 1)]  # 9 groups in the cache
    order = [b for out in first for b in blocks(out)]
    assert sorted(order) == [(s, g) for s in (1, 2, 3) for g in range(3)]
    assert order != sorted(order)  # shuffled across batches, not served in file order
    assert gen.epoch == 0
    # rows come back exactly as cached, sampler logprobs withheld
    out = first[0]
    assert out["rollout_logprobs"] is None and out["rollout_metrics"]["replay/groups"] == 2
    s, g = blocks(out)[0]
    src, _ = written[s]
    for k in ("prompt_token_ids", "response_ids", "loss_masks", "rewards", "stop_reasons"):
        assert out[k][:N] == src[k][g * N: (g + 1) * N], k
    # the next pass is a new shuffle of the same groups
    second = [b for _ in range(9) for b in blocks(serve(gen, 1))]
    assert gen.epoch == 1 and sorted(second) == sorted(order) and second != order


def test_replay_order_is_the_seeded_group_shuffle(tmp_path):
    cache(tmp_path)
    groups = [(s, g) for s in (1, 2, 3) for g in range(3)]  # step order, then batch order
    random.Random(42).shuffle(groups)
    gen = replay.ReplayGenerator(tmp_path, N)
    assert blocks(serve(gen, 9)) == groups
    again = replay.ReplayGenerator(tmp_path, N)
    assert blocks(serve(again, 9)) == groups
    other = replay.ReplayGenerator(tmp_path, N, seed=43)
    assert blocks(serve(other, 9)) != groups


def test_replay_logprobs_on_request(tmp_path):
    written = cache(tmp_path)
    out = serve(replay.ReplayGenerator(tmp_path, N, logprobs=True), 1)
    s, g = blocks(out)[0]
    want = written[s][0]["rollout_logprobs"][g * N: (g + 1) * N]
    for a, b in zip(out["rollout_logprobs"], want):
        np.testing.assert_array_equal(a, np.float32(b))
    nolp = tmp_path / "nolp"
    cache(nolp, logprobs=False)
    with pytest.raises(ValueError):
        replay.ReplayGenerator(nolp, N, logprobs=True)


def test_replay_refuses_what_would_misalign(tmp_path):
    cache(tmp_path)
    gen = replay.ReplayGenerator(tmp_path, N)
    with pytest.raises(ValueError):
        asyncio.run(gen.generate({"prompts": [[]] * (N + 1), "batch_metadata": None}))
    with pytest.raises(ValueError):  # the cache was written with 4 rollouts per prompt
        replay.ReplayGenerator(tmp_path, 3)
    bad = tmp_path / "bad"
    out, uids = batch(1)
    uids[1] = "other"
    replay.write_batch(bad, 1, out, uids)
    with pytest.raises(ValueError):
        replay.ReplayGenerator(bad, N)
    with pytest.raises(FileNotFoundError):
        replay.ReplayGenerator(tmp_path / "missing", N)


def test_evaluation_goes_to_the_real_generator(tmp_path):
    cache(tmp_path)

    class Inner:
        async def generate(self, batch):
            return "generated"

    gen = replay.ReplayGenerator(tmp_path, N, generator=Inner())
    assert asyncio.run(gen.generate(request(1, phase="eval"))) == "generated"
    assert gen.cursor == 0


def test_replayed_groups_get_their_cached_grpo_advantages(tmp_path):
    """The trainer groups rows by the uids of the prompts it requested; replayed blocks must then be
    centered within the cached group they came from."""
    torch = pytest.importorskip("torch")
    ppo = pytest.importorskip("skyrl.backends.skyrl_train.utils.ppo_utils")
    written = cache(tmp_path)
    out = serve(replay.ReplayGenerator(tmp_path, N), 3)
    requested = [f"p{i // N}" for i in range(3 * N)]  # prompt-major, as prepare_generator_input
    T = max(len(r) for r in out["response_ids"])
    rew = torch.zeros(3 * N, T)
    rew[:, -1] = torch.tensor(out["rewards"])
    adv, _ = ppo.compute_grpo_outcome_advantage(rew, torch.ones(3 * N, T), np.array(requested),
                                                grpo_norm_by_std=False)
    for b, (s, g) in enumerate(blocks(out)):
        r = np.array(written[s][0]["rewards"][g * N: (g + 1) * N])
        np.testing.assert_allclose(adv[b * N: (b + 1) * N, -1].numpy(), r - r.mean(), atol=1e-6)


def test_describe():
    assert replay.describe(SimpleNamespace(replay="", replay_seed=42)) == "online"
    d = replay.describe(SimpleNamespace(replay="/runs/qwen3-4b_grpo_online/gradsketch/rollouts",
                                        replay_seed=42))
    assert d == "offline: replay of qwen3-4b_grpo_online's rollouts, shuffled by group (seed 42)"
