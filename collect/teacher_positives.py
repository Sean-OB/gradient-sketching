"""The SFT arm's data: correct samples of a teacher on the training prompts, as a pretokenized store.

Every prompt of data.train_data is sampled generator.n_samples_per_prompt times by SkyRL's
generator (the one RL trains with) and scored by the environment's verifier. The correct rollouts
(reward > 0) are written to <export_path>/positives/part_<i>.parquet, one part per
trainer.eval_batch_size prompts; an interrupted run resumes at the first missing part. Pass the
directory to SFT as pretokenized_dataset_paths.

A row's input_ids are the prompt token ids the generator built (the chat template with
add_generation_prompt, as in RL) followed by the sampler's RAW response token ids, and loss_mask is 0
on the prompt and 1 on the response. The response is never rendered through the chat template: for
a [user, assistant] pair Qwen3's template inserts a <think>\\n\\n</think> block the model never
produced, and decoding then re-encoding is not the identity.

    uv run --isolated --extra fsdp -m collect.teacher_positives <SkyRL key=value overrides>
"""
import asyncio
import json
import sys
from pathlib import Path

import pandas as pd
import ray
from skyrl.backends.skyrl_train.inference_servers.engine_utils import get_sampling_params_for_backend
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.entrypoints.main_base import BasePPOExp
from skyrl.train.generators.utils import prepare_generator_input
from skyrl.train.utils.trainer_utils import build_dataloader
from skyrl.train.utils.utils import initialize_ray, validate_generator_cfg


def positives(out: dict, uids) -> pd.DataFrame:
    """The correct rows of a GeneratorOutput, as input_ids / loss_mask rows."""
    rows = []
    for p, r, reward, uid in zip(out["prompt_token_ids"], out["response_ids"], out["rewards"], uids):
        if reward > 0 and len(r):
            rows.append({"input_ids": list(p) + list(r), "loss_mask": [0] * len(p) + [1] * len(r),
                         "prompt": int(uid), "reward": float(reward), "prompt_tokens": len(p),
                         "response_tokens": len(r)})
    return pd.DataFrame(rows, columns=["input_ids", "loss_mask", "prompt", "reward", "prompt_tokens",
                                       "response_tokens"])


class TeacherPositives(BasePPOExp):
    async def generate(self, client):
        cfg, n = self.cfg, self.cfg.generator.n_samples_per_prompt
        await client.wake_up()
        generator = self.get_generator(cfg, self.tokenizer, client)
        sampling = get_sampling_params_for_backend(cfg.generator.inference_engine.backend,
                                                   cfg.generator.sampling_params)
        parts = Path(cfg.trainer.export_path) / "positives"
        parts.mkdir(parents=True, exist_ok=True)
        counts = {"prompts": 0, "rollouts": 0, "positives": 0}
        for i, prompts in enumerate(build_dataloader(cfg, self.train_dataset, is_train=False)):
            path = parts / f"part_{i:05d}.parquet"
            if not path.exists():
                inp, uids = prepare_generator_input(prompts, n, sampling, cfg.environment.env_class,
                                                    "eval", 0)
                df = positives(await generator.generate(inp), uids)
                df.to_parquet(path.with_name(path.name + ".tmp"))
                path.with_name(path.name + ".tmp").rename(path)
            counts["prompts"] += len(prompts)
            counts["rollouts"] += len(prompts) * n
            counts["positives"] += len(pd.read_parquet(path, columns=["prompt"]))
            print(f"part {i}: {counts}", flush=True)
        counts["model"] = cfg.trainer.policy.model.path
        (parts.parent / "positives.json").write_text(json.dumps(counts))
        return counts


@ray.remote(num_cpus=1)
def entrypoint(cfg):
    exp = TeacherPositives(cfg)
    return asyncio.run(exp.generate(exp.get_inference_client()))


def main() -> None:
    cfg = SkyRLTrainConfig.from_cli_overrides(sys.argv[1:])
    validate_generator_cfg(cfg)
    initialize_ray(cfg)
    print(ray.get(entrypoint.remote(cfg)))


if __name__ == "__main__":
    main()
