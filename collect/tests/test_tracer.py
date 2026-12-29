"""The trace of a real torch.optim.AdamW run: the displacement identity, exact norms, the release
layout, anchors from checkpoints, and the analysis run on the collected trace."""
import json

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from analysis import path_consistency, trajectory as tj
from collect import anchors, gradsketch as gs
from collect.tests.models import TinyLM
from gradgeom.data import load_trace

MAX_NORM = 0.5


def run(tmp, lr, wd, T=12, per_batch=4, buckets=32, save_every=0):
    """T AdamW steps on a tiny LM with a warmup schedule and clipping, traced; the weights are saved
    as global_step_<t>/policy every save_every rollout batches of per_batch steps."""
    torch.manual_seed(0)
    lm = TinyLM()
    opt = torch.optim.AdamW(lm.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / 4))
    tracer = gs.Tracer(lm, opt, tmp / "trace_parts", buckets=buckets, flat_buckets=64, seed=3,
                       max_norm=MAX_NORM)
    flat = lambda: torch.cat([p.detach().reshape(-1) for p in lm.parameters()]).clone()
    save = lambda d: save_file({k: v.detach().clone() for k, v in lm.state_dict().items()},
                               str(d / "model.safetensors"))
    (tmp / "base").mkdir()
    save(tmp / "base")
    thetas, grads, norms = [flat()], [], []
    ids = torch.randint(0, 17, (4, 10), generator=torch.Generator().manual_seed(1))
    for t in range(T):
        noise = 0.3 * torch.randn(lm.lm_head.weight.shape)  # a noisy gradient, as from minibatches
        loss = torch.nn.functional.cross_entropy(lm(ids)[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        (loss + (noise * lm.lm_head.weight).sum()).backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(lm.parameters(), MAX_NORM)))
        grads.append(torch.cat([p.grad.reshape(-1) for p in lm.parameters()]).clone())
        opt.step()
        tracer.record(norms[-1])
        sched.step()
        opt.zero_grad()
        thetas.append(flat())
        if save_every and (t + 1) % (per_batch * save_every) == 0:
            d = tmp / f"global_step_{(t + 1) // per_batch}" / "policy"
            d.mkdir(parents=True)
            save(d)
    (tmp / "trace_parts" / "run.json").write_text(json.dumps(
        {"steps_per_batch": per_batch, "prompts_per_step": 8}))
    trace = load_trace(gs.assemble_trace(tmp / "trace_parts"))
    return lm, tracer, trace, thetas, grads, norms


def sketch_full(sk, lm, v):
    """Sketch a full flat parameter vector with the tracer's tables (world size 1)."""
    out, off = sk.zeros("cpu", torch.float64), 0
    for i, p in enumerate(lm.parameters()):
        sk.add_(out, i, v[off: off + p.numel()].double())
        off += p.numel()
    return out.numpy()


@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_displacement_identity(tmp_path, wd):
    lm, tracer, trace, thetas, _, _ = run(tmp_path, lr=1e-2, wd=wd)
    T = trace.steps
    lr, f = trace["lr"], anchors.decay_factors(trace["lr"], trace["wd"]).astype(np.float64)
    assert T == 12 and len(set(lr)) > 1
    for sk, key in ((tracer.grp, "upd_grp"), (tracer.flat, "upd")):
        S = [sketch_full(sk, lm, th) for th in thetas]
        upd = trace[key].astype(np.float64)
        for t in range(T):  # AdamW: theta <- fl32(1 - lr wd) theta - lr upd
            resid = S[t + 1] - f[t] * S[t] + lr[t] * upd[t]
            assert np.linalg.norm(resid) < 1e-5 * np.linalg.norm(lr[t] * upd[t])
        # summed over the run: theta_T - prod(f) theta_0 = -sum_t prod_{s>t} f_s lr_t upd_t
        tail = np.array([np.prod(f[t + 1:]) for t in range(T)])
        disp = -(tail * lr) @ upd
        err = S[T] - anchors.decay_product(lr, trace["wd"]) * S[0] - disp
        assert np.linalg.norm(err) < 1e-5 * np.linalg.norm(disp)
        if wd:  # the identity fails without the weight-decay factor, so the check has teeth
            assert np.linalg.norm(S[T] - S[0] - (-lr @ upd)) > 100 * np.linalg.norm(err)


def test_exact_norms_clip_and_layout(tmp_path):
    lm, tracer, trace, thetas, grads, norms = run(tmp_path, lr=1e-2, wd=0.1)
    names = [n for n, _ in lm.named_parameters()]
    sizes = [p.numel() for p in lm.parameters()]
    m = trace.manifest
    groups = m.groups
    lr, f = trace["lr"], anchors.decay_factors(trace["lr"], trace["wd"]).astype(np.float64)
    for t in range(trace.steps):
        upd = ((f[t] * thetas[t].double() - thetas[t + 1].double()) / lr[t]).numpy()
        g, off = grads[t].double().numpy(), 0
        want_g, want_u = np.zeros(len(groups)), np.zeros(len(groups))
        for n, k in zip(names, sizes):
            want_g[groups.index(gs.param_group(n))] += (g[off: off + k] ** 2).sum()
            want_u[groups.index(gs.param_group(n))] += (upd[off: off + k] ** 2).sum()
            off += k
        np.testing.assert_allclose(trace["sq_g"][t], want_g, rtol=1e-9)
        np.testing.assert_allclose(trace["sq_upd"][t], want_u, rtol=1e-3)
    assert np.all(trace["clip"] <= 1) and np.any(trace["clip"] < 1)
    np.testing.assert_allclose(trace["clip"], np.minimum(1, MAX_NORM / (np.array(norms) + 1e-6)))
    # the gradient recorded is the clipped one
    np.testing.assert_allclose(trace.norms("g"), np.minimum(norms, MAX_NORM), rtol=1e-5)
    assert groups == ["embed", "layer_000.norm", "layer_000.attn", "layer_000.mlp", "layer_001.norm",
                      "layer_001.attn", "layer_001.mlp", "final_norm", "lm_head"]
    assert m.params == [sum(k for n, k in zip(names, sizes) if gs.param_group(n) == g) for g in groups]
    assert m.dims == [32] * len(groups)
    info = m.info
    assert info["flat_width"] == 64 and info["hash"] == "global" and info["world_size"] == 1
    assert info["steps"] == 12 and info["steps_per_batch"] == 4 and set(info["streams"]) == set(gs.STREAMS)
    for s in gs.STREAMS:
        assert trace[s].shape == (12, 64) and trace[f"{s}_grp"].shape == (12, 32 * len(groups))
        assert trace[f"sq_{s}"].shape == (12, len(groups))
    assert trace.sketch("upd", "body").shape == (12, 32 * 6)


def test_run_info_from_config():
    from types import SimpleNamespace as N
    opt = N(lr=1e-6, num_warmup_steps=160, adam_betas=[0.9, 0.999], weight_decay=0.1, max_grad_norm=1.0)
    cfg = N(trainer=N(policy=N(model=N(path="m"), optimizer_config=opt), run_name="r",
                      gradsketch=N(replay="", replay_seed=42, model_name=""),
                      train_batch_size=512, policy_mini_batch_size=32, update_epochs_per_batch=1,
                      algorithm=N(policy_loss_type="dual_clip", eps_clip_low=0.2, eps_clip_high=0.28,
                                  loss_reduction="token_mean", advantage_estimator="grpo")),
            generator=N(n_samples_per_prompt=16, sampling_params=N(max_generate_length=8192)),
            data=N(train_data=["/some/dir/dapo-math-17k-cleaned.parquet"]))
    info = gs.run_info(cfg)
    assert info["steps_per_batch"] == 16 and info["sequences_per_step"] == 512
    assert info["optimizer"] == {"name": "AdamW", "lr": 1e-6, "warmup_steps": 160, "betas": [0.9, 0.999],
                                 "weight_decay": 0.1, "grad_clip_norm": 1.0}
    assert info["data"] == "dapo-math-17k-cleaned.parquet" and info["max_response_tokens"] == 8192
    json.dumps(info)


def test_anchors_and_analysis_on_a_collected_trace(tmp_path):
    # lr * wd small, as in real runs (there 1e-7): theta_k - P_k theta_0 weights step i by
    # prod_{j>i} f_j, which the sketched path, a plain sum of steps, does not
    per_batch, T = 2, 160
    lm, tracer, trace, thetas, _, _ = run(tmp_path, lr=1e-2, wd=1e-3, T=T, per_batch=per_batch,
                                          buckets=1024, save_every=20)
    ckpts = sorted(tmp_path.glob("global_step_*/policy"))
    a = anchors.add_anchors(tmp_path / "trace.npz", tmp_path / "base", ckpts)
    assert sorted(a, key=int) == ["20", "40", "60", "80"] and a["80"]["optimizer_steps"] == T
    for t, ref in a.items():
        k = ref["optimizer_steps"]
        P = anchors.decay_product(trace["lr"][:k], trace["wd"][:k])
        exact = float(torch.linalg.vector_norm(thetas[k].double() - P * thetas[0].double()))
        assert ref["adam_displacement"] == pytest.approx(exact, rel=1e-12)
    trace = load_trace(tmp_path / "trace.npz")
    assert trace.anchors == a and trace.steps == T

    J = path_consistency.j_path(trace, budgets=(8, 1024))["all parameters"]
    assert J[-1]["width"] == 1024 and J[-1]["J"] < 1e-2 and J[0]["J"] > J[-1]["J"]

    S = tj.steps(trace)
    P = tj.path(S)
    assert S.shape == (T, 64) and P.shape == (T + 1, 64)
    np.testing.assert_allclose(np.linalg.norm(S, axis=1), tj.step_lengths(trace))
    summ = tj.summary(S)
    assert summ["steps"] == T and 0 < summ["efficiency"] <= 1 and np.isfinite(summ["alpha"])
    pers = tj.persistence(trace["g"], lengths=(1, 4, 16), skip=10)
    assert all(-1 <= v <= 1 for v in pers.values())
    al = tj.alignment(trace["upd"], tj.final_axis(P))
    assert al.shape == (T,) and np.all(np.abs(al) <= 1 + 1e-12)
    comp = tj.components(trace)
    assert set(comp) == {"attn", "mlp", "body", "embed", "lm_head", "all"}
    assert comp["all"]["param_share"] == pytest.approx(1) and comp["all"]["update_share"] == pytest.approx(1)
    ns = tj.noise_scale(trace, lengths=(4, 8, 16), skip=4)
    assert ns is not None and np.isfinite(ns["b_simple"])


def test_adamw_decays_by_the_float32_factor():
    """With a zero gradient Adam's step is 0, so the parameter is exactly fl32(theta * fl32(1 - lr wd))."""
    p = torch.nn.Parameter(torch.randn(1000, generator=torch.Generator().manual_seed(0)) * 10)
    opt = torch.optim.AdamW([p], lr=1e-6, weight_decay=0.1)
    before = p.detach().numpy().copy()
    p.grad = torch.zeros_like(p)
    opt.step()
    f = anchors.decay_factors(np.array([1e-6]), 0.1)[0]
    assert f != np.float32(1) and abs(1 - float(f) - 1e-7) > 1e-8  # quantized: 19% more decay
    np.testing.assert_array_equal(p.detach().numpy(), before * f)
