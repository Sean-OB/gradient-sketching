#!/usr/bin/env bash
# RL on DAPO-Math-17k on one node of 8 GPUs, with the optimizer trace on (trainer.gradsketch.trace).
# The defaults are the recipe of the paper's traced Qwen3-0.6B and Qwen3-1.7B runs (GRPO, online);
# collect/README.md lists the settings of every other run.
# Run from the patched SkyRL checkout:  bash <release>/collect/train.sh [extra key=value overrides]
# Writes <OUT>/gradsketch/trace.npz, checkpoints to probe as <OUT>/global_step_<N>/policy and, with
# CACHE=on, the rollouts as <OUT>/gradsketch/rollouts.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" SKYRL_PYTHONPATH_EXPORT=1

: "${MODEL:=Qwen/Qwen3-0.6B-Base}"
: "${NAME:=}"                   # model label for the manifest, e.g. Qwen3-0.6B (default: MODEL)
: "${DATA:=$HOME/data/dapo/dapo-math-17k-cleaned.parquet}"  # deduplicated, not language-filtered
: "${NUM_GPUS:=8}"
: "${EPOCHS:=20}"
: "${LENGTH_PENALTY:=on}"      # DAPO's soft overlong penalty over the last 4096 tokens
: "${DYNAMIC_SAMPLING:=on}"    # DAPO's filter: drop prompts whose rollouts all agree, resample
: "${HF_SAVE_INTERVAL:=25}"    # rollout batches between checkpoints (for probes and anchors)
: "${OBJECTIVE:=grpo}"         # grpo, or positives: advantage 1 on correct rollouts, 0 otherwise
: "${TIS:=on}"                 # token-level importance sampling of the sampler, truncated at 2
: "${CACHE:=off}"              # on: write every rollout batch to <OUT>/gradsketch/rollouts
: "${REPLAY:=}"                # a rollout cache to train on instead of generating (with TIS=off)
: "${OUT:=$HOME/gradsketch/train}"

if [ "$LENGTH_PENALTY" = on ]; then
  LP=(trainer.algorithm.overlong_buffer_len=4096 trainer.algorithm.overlong_buffer_penalty_factor=1.0
      generator.apply_overlong_filtering=true)
else
  LP=(trainer.algorithm.overlong_buffer_len=0 trainer.algorithm.overlong_buffer_penalty_factor=0.0
      generator.apply_overlong_filtering=false)
fi
DS=()
[ "$DYNAMIC_SAMPLING" = on ] && DS=(trainer.algorithm.dynamic_sampling.type=filter)
case "$OBJECTIVE" in
  grpo) OBJ=(trainer.algorithm.advantage_estimator=grpo trainer.algorithm.loss_reduction=token_mean) ;;
  positives) OBJ=(trainer.algorithm.advantage_estimator=positives
                  trainer.algorithm.loss_reduction=positive_token_mean) ;;
  *) echo "OBJECTIVE must be grpo or positives" >&2; exit 1 ;;
esac
IS=(trainer.algorithm.off_policy_correction.tis_ratio_type=null)
[ "$TIS" = on ] && IS=(trainer.algorithm.off_policy_correction.tis_ratio_type=token
                       trainer.algorithm.off_policy_correction.token_tis_ratio_clip_high=2.0)
RC=(trainer.gradsketch.cache_rollouts=$([ "$CACHE" = on ] && echo true || echo false))
[ -n "$REPLAY" ] && RC+=(trainer.gradsketch.replay="$REPLAY")

uv run --isolated --extra fsdp -m collect.main \
  data.train_data="['$DATA']" \
  environment.env_class=aime \
  trainer.policy.model.path="$MODEL" \
  "${OBJ[@]}" \
  trainer.algorithm.grpo_norm_by_std=false \
  trainer.algorithm.policy_loss_type=dual_clip \
  trainer.algorithm.clip_ratio_c=10.0 \
  trainer.algorithm.eps_clip_low=0.2 \
  trainer.algorithm.eps_clip_high=0.28 \
  trainer.algorithm.use_kl_loss=false \
  "${IS[@]}" \
  "${LP[@]}" \
  "${DS[@]}" \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy.optimizer_config.num_warmup_steps=160 \
  trainer.policy.optimizer_config.adam_betas="[0.9,0.999]" \
  trainer.policy.optimizer_config.weight_decay=0.1 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.logprobs=1 \
  generator.sampling_params.max_generate_length=8192 \
  trainer.max_prompt_length=2048 \
  generator.n_samples_per_prompt=16 \
  trainer.train_batch_size=512 \
  trainer.policy_mini_batch_size=32 \
  trainer.update_epochs_per_batch=1 \
  trainer.micro_forward_batch_size_per_gpu=8 \
  trainer.micro_train_batch_size_per_gpu=4 \
  trainer.epochs=$EPOCHS \
  trainer.strategy=fsdp \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_GPUS \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.enforce_eager=true \
  generator.inference_engine.gpu_memory_utilization=0.8 \
  generator.batched=true \
  trainer.gradsketch.trace=true \
  trainer.gradsketch.model_name="$NAME" \
  "${RC[@]}" \
  trainer.eval_interval=-1 \
  trainer.eval_before_train=false \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=$HF_SAVE_INTERVAL \
  trainer.resume_mode=null \
  trainer.export_path="$OUT" \
  trainer.ckpt_path="$OUT/ckpt" \
  trainer.log_path="$OUT/logs" \
  trainer.logger=console \
  trainer.project_name=gradsketch \
  trainer.run_name=train \
  "$@"
