"""The optimiser trace of an SFT run: its run description, the callback that writes and assembles
it, and the analysis on the result."""
import json
from types import SimpleNamespace as N

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from analysis import path_consistency, trajectory as tj
from collect import anchors, gradsketch as gs, sft
from collect.tests.models import TinyLM
from gradgeom.data import load_trace


def sft_cfg(**kw):
    opt = N(lr=1e-6, num_warmup_steps=160, adam_betas=[0.9, 0.999], weight_decay=0.1, max_grad_norm=1.0)
    return N(**{"model": N(path="Qwen/Qwen3-1.7B-Base"), "optimizer_config": opt, "run_name": "sft_tulu",
                "pretokenized_dataset_paths": None, "train_datasets": ["allenai/tulu-3-sft-mixture"],
                "train_dataset_splits": ["train[:200000]"],
                "train_on_what": N(value="last_assistant_message"), "batch_size": 512,
                "max_length": 2048, "gradsketch": N(model_name=""), **kw})


def test_run_info():
    info = sft.run_info(sft_cfg())
    assert info["trainer"] == "cross-entropy" and info["steps_per_batch"] == 1
    assert info["sequences_per_step"] == 512 and info["max_tokens"] == 2048
    assert info["data"] == "allenai/tulu-3-sft-mixture train[:200000]"
    assert info["objective"] == "cross-entropy, train_on_what=last_assistant_message"
    assert info["optimizer"] == {"name": "AdamW", "lr": 1e-6, "warmup_steps": 160, "betas": [0.9, 0.999],
                                 "weight_decay": 0.1, "grad_clip_norm": 1.0}
    info = sft.run_info(sft_cfg(pretokenized_dataset_paths=["/data/teacher/positives"], train_datasets=None))
    assert info["data"] == "positives" and info["objective"] == "cross-entropy on the stored loss mask"
    json.dumps(info)


def test_sft_trace_is_a_trace(tmp_path):
    """Cross-entropy steps on a tiny LM, traced as the policy worker does, with the SFT callback around
    them; then anchors from checkpoints, J_path and the trajectory analysis on the assembled trace."""
    pytest.importorskip("skyrl.train.utils.callbacks")
    T, B, every = 60, 4, 20
    trainer = N(cfg=N(trainer=N(export_path=str(tmp_path))), sft_cfg=sft_cfg(batch_size=B))
    callback = sft.trace_callback()
    callback.on_train_start(trainer, None, None)
    torch.manual_seed(0)
    lm = TinyLM()
    opt = torch.optim.AdamW(lm.parameters(), lr=1e-2, weight_decay=1e-3)
    tracer = gs.Tracer(lm, opt, gs.trace_dir(trainer.cfg), buckets=1024, flat_buckets=64, max_norm=1.0)
    save = lambda d: (d.mkdir(parents=True), save_file(
        {k: v.detach().clone() for k, v in lm.state_dict().items()}, str(d / "model.safetensors")))
    save(tmp_path / "base")
    data = torch.randint(0, 17, (16, 10), generator=torch.Generator().manual_seed(1))
    for t in range(T):
        ids = data[(t * B) % 16: (t * B) % 16 + B]
        loss = torch.nn.functional.cross_entropy(lm(ids)[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(lm.parameters(), 1.0)
        opt.step()
        tracer.record(norm)
        opt.zero_grad()
        if (t + 1) % every == 0:
            save(tmp_path / f"global_step_{t + 1}" / "policy")
    callback.on_train_end(trainer, None, None)

    path = tmp_path / "gradsketch" / "trace.npz"
    trace = load_trace(path)
    info = trace.manifest.info
    assert trace.steps == T and info["steps"] == T and info["trainer"] == "cross-entropy"
    assert info["steps_per_batch"] == 1 and info["sequences_per_step"] == B and info["hash"] == "global"
    for s in gs.STREAMS:
        assert trace[s].shape == (T, 64) and trace[f"sq_{s}"].shape == (T, len(trace.manifest.groups))
    assert np.all(trace["lr"] == 1e-2) and np.all(trace["wd"] == 1e-3)

    a = anchors.add_anchors(path, tmp_path / "base", sorted(tmp_path.glob("global_step_*/policy")))
    assert [a[k]["optimizer_steps"] for k in sorted(a, key=int)] == [20, 40, 60]  # one step per batch
    trace = load_trace(path)
    J = path_consistency.j_path(trace, budgets=(8, 1024))["all parameters"]
    assert J[-1]["J"] < 1e-2 and J[0]["J"] > J[-1]["J"]
    S = tj.steps(trace)
    summ = tj.summary(S)
    assert S.shape == (T, 64) and summ["steps"] == T and 0 < summ["efficiency"] <= 1
    assert tj.straight_line_ratio(S) > 1  # full-batch SFT on a fixed set is directed
    assert set(tj.components(trace)) == {"attn", "mlp", "body", "embed", "lm_head", "all"}
    assert all(-1 <= v <= 1 for v in tj.persistence(trace["g"], lengths=(1, 4), skip=4).values())


def test_sft_config_carries_the_trace_switch(tmp_path):
    sc = pytest.importorskip("skyrl.train.config.sft_config")
    if "gradsketch" not in sc.SFTConfig.__dataclass_fields__:
        pytest.skip("SkyRL without collect/skyrl.patch")
    cfg = sc.SFTConfig.from_cli_overrides(["strategy=fsdp", "gradsketch.trace=true",
                                           f"export_path={tmp_path}"])
    skyrl_cfg = sc.build_skyrl_config_for_sft(cfg)
    assert skyrl_cfg.trainer.gradsketch.trace and skyrl_cfg.trainer.export_path == str(tmp_path)
