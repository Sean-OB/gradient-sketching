"""The optimizer trace under SkyRL's SFT trainer (python -m skyrl.train.main_sft gradsketch.trace=true).

The trace itself is the RL one: the policy worker's tracer records every optimizer step in
FSDPStrategy.optimizer_step, which SFT reaches through the same worker. This module adds the SFT run
description and assembles the trace when training ends. One SFT step is one optimizer step on
batch_size sequences.
"""
import json
from pathlib import Path

from collect.gradsketch import assemble_trace, trace_dir


def run_info(c) -> dict:
    """The run description of an SFT trace, from its SFTConfig."""
    o = c.optimizer_config
    if c.pretokenized_dataset_paths:  # the config is normalized: this or train_datasets is set
        data = [Path(p).name for p in c.pretokenized_dataset_paths]
        objective = "cross-entropy on the stored loss mask"
    else:
        data = [f"{d} {s}" for d, s in zip(c.train_datasets, c.train_dataset_splits)]
        objective = f"cross-entropy, train_on_what={c.train_on_what.value}"
    return {"model": c.gradsketch.model_name or c.model.path, "base_model": c.model.path,
            "run": c.run_name,
            "trainer": "cross-entropy", "objective": objective, "sampling": "offline",
            "steps_per_batch": 1, "sequences_per_step": c.batch_size, "max_tokens": c.max_length,
            "data": ", ".join(data),
            "optimizer": {"name": "AdamW", "lr": o.lr, "warmup_steps": o.num_warmup_steps,
                          "betas": list(o.adam_betas), "weight_decay": o.weight_decay,
                          "grad_clip_norm": o.max_grad_norm}}


def trace_callback():
    """A training callback for SFTTrainer: writes the run description at the start of training and
    assembles the trace at the end."""
    from skyrl.train.utils.callbacks import TrainingCallback

    class SFTTraceCallback(TrainingCallback):
        def on_train_start(self, trainer, callback_input, control):
            trace_dir(trainer.cfg).mkdir(parents=True, exist_ok=True)
            (trace_dir(trainer.cfg) / "run.json").write_text(json.dumps(run_info(trainer.sft_cfg)))

        def on_train_end(self, trainer, callback_input, control):
            assemble_trace(trace_dir(trainer.cfg))

    return SFTTraceCallback()
