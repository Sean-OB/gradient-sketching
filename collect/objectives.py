"""The positives-only objective of the paper's 4B grid.

Advantage 1 on every response token of a correct rollout (reward > 0) and 0 on every other
rollout: no group baseline and no negatives. It is registered as the advantage estimator
"positives" and runs with loss_reduction=positive_token_mean (collect/skyrl.patch), which
divides by the number of tokens that carry a nonzero advantage. With token_mean the denominator
would count the rejected rollouts too, so the size of a step would follow the batch's pass rate.

The estimator registry cloudpickles what it registers, so these are pure tensor functions.
"""
import torch

OBJECTIVES = {"grpo": "GRPO", "positives": "positives only (advantage 1 on correct rollouts)"}


def positives_advantage(token_level_rewards: torch.Tensor, response_mask: torch.Tensor, index=None,
                        **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    keep = (token_level_rewards.sum(-1, keepdim=True) > 0).to(token_level_rewards.dtype)
    adv = keep * response_mask
    return adv, adv


def positive_token_mean(advantages: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Advantages scaled so that the summed loss is a mean over the tokens with a nonzero advantage."""
    return advantages / (loss_mask * (advantages != 0)).sum().clamp(min=1)


def register() -> None:
    from skyrl.backends.skyrl_train.utils.ppo_utils import AdvantageEstimatorRegistry

    if "positives" not in AdvantageEstimatorRegistry.list_available():
        AdvantageEstimatorRegistry.register("positives", positives_advantage)
