"""aime_frac: the math environment with \\dfrac and \\tfrac read as \\frac in both the answer and the
reference, the reward of the Llama-3.1-8B-Instruct run behind the probe cells. The verifier compares strings,
and DeepMath-103K writes most of its fractions as \\dfrac.
"""
import re

from skyrl_gym.envs.aime.env import AIMEEnv

FRAC = re.compile(r"\\[dt]frac")


class AIMEFracEnv(AIMEEnv):
    def __init__(self, env_config=None, extras={}):
        super().__init__(env_config, extras)
        self.ground_truth = FRAC.sub(r"\\frac", self.ground_truth)

    def step(self, action: str):
        return super().step(FRAC.sub(r"\\frac", action))


def register() -> None:
    from skyrl_gym.envs.registration import register, registry

    if "aime_frac" not in registry:
        register(id="aime_frac", entry_point="collect.envs:AIMEFracEnv")
