"""Entry point of the paper's training runs: SkyRL's DAPO trainer with the positives-only objective
(collect/objectives.py) and the aime_frac environment (collect/envs.py) registered, the rollout
cache (trainer.gradsketch.cache_rollouts) and offline replay of a cache
(trainer.gradsketch.replay=<dir>, collect/replay.py).

    uv run --isolated --extra fsdp -m collect.main <SkyRL key=value overrides>
"""
import sys

import ray
from examples.train.algorithms.dapo.main_dapo import DAPOConfig, DAPOExp, DAPOTrainer
from skyrl.train.utils import initialize_ray, validate_cfg

from collect import envs, objectives, replay

objectives.register()
envs.register()


class Trainer(DAPOTrainer):
    def postprocess_generator_output(self, generator_output, uids):
        if self.cfg.trainer.gradsketch.cache_rollouts:  # before DAPO's reward shaping
            replay.write_batch(replay.cache_dir(self.cfg), self.global_step, generator_output, uids)
        return super().postprocess_generator_output(generator_output, uids)


class Exp(DAPOExp):
    def get_trainer(self, *args, **kwargs):
        return Trainer(*args, **kwargs)

    def get_generator(self, cfg, tokenizer, inference_engine_client):
        generator = super().get_generator(cfg, tokenizer, inference_engine_client)
        gs = cfg.trainer.gradsketch
        if gs.replay:
            return replay.ReplayGenerator(gs.replay, cfg.generator.n_samples_per_prompt, gs.replay_seed,
                                          generator, gs.replay_logprobs)
        return generator


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg):
    Exp(cfg).run()


def main() -> None:
    cfg = DAPOConfig.from_cli_overrides(sys.argv[1:])
    validate_cfg(cfg)
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg))


if __name__ == "__main__":
    main()
