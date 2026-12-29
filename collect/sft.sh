#!/usr/bin/env bash
# Two SFT runs (not used in the paper; no SFT traces are shipped) on one node of 8 GPUs, with the optimiser trace on (gradsketch.trace):
#   ARM=tulu          the Tulu 3 SFT mixture, first 200k rows, cross-entropy on the last assistant
#                     turn, sequences cut at 2048 tokens
#   ARM=teacher_data  the data of the next arm: K samples of every training prompt from TEACHER,
#                     verified, the correct ones kept with their raw token ids (teacher_positives.py)
#   ARM=teacher       cross-entropy on those responses (prompt tokens masked), up to 10240 tokens
# Both SFT arms: Qwen3-1.7B-Base, 1600 optimiser steps of 512 sequences, AdamW lr 1e-6 after 160
# warmup steps then constant, betas (0.9, 0.999), weight decay 0.1, gradient clipping at 1.0.
# Run from the patched SkyRL checkout:  ARM=... bash <release>/collect/sft.sh [extra key=value overrides]
# Writes <OUT>/gradsketch/trace.npz (teacher_data: <OUT>/positives/part_*.parquet).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" SKYRL_PYTHONPATH_EXPORT=1

: "${ARM:=tulu}"
: "${MODEL:=Qwen/Qwen3-1.7B-Base}"
: "${NAME:=}"            # model label for the manifest, e.g. Qwen3-1.7B (default: MODEL)
: "${NUM_GPUS:=8}"
: "${TEACHER:=Qwen/Qwen3-4B-Base}"
: "${K:=8}"                                                  # samples per prompt
: "${DATA:=$HOME/data/dapo/dapo-math-17k-cleaned.parquet}"   # the RL runs' training prompts
: "${POSITIVES:=$HOME/gradsketch/teacher_data/positives}"
: "${HF_SAVE_INTERVAL:=0}"     # steps between checkpoints; the paper's SFT runs saved none
: "${OUT:=$HOME/gradsketch/$ARM}"

if [ "$ARM" = teacher_data ]; then
  exec uv run --isolated --extra fsdp -m collect.teacher_positives \
    data.train_data="['$DATA']" \
    environment.env_class=aime \
    trainer.policy.model.path="$TEACHER" \
    generator.n_samples_per_prompt=$K \
    generator.sampling_params.temperature=1.0 \
    generator.sampling_params.top_p=1.0 \
    generator.sampling_params.max_generate_length=8192 \
    trainer.max_prompt_length=2048 \
    trainer.train_batch_size=1024 \
    trainer.eval_batch_size=1024 \
    trainer.placement.colocate_all=false \
    trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
    generator.inference_engine.num_engines=$NUM_GPUS \
    generator.inference_engine.tensor_parallel_size=1 \
    generator.inference_engine.backend=vllm \
    generator.inference_engine.run_engines_locally=true \
    generator.inference_engine.gpu_memory_utilization=0.8 \
    generator.batched=true \
    trainer.export_path="$OUT" \
    trainer.logger=console \
    "$@"
fi

case "$ARM" in
  tulu) DATA_ARGS=(train_datasets="['allenai/tulu-3-sft-mixture']" train_dataset_splits="['train[:200000]']"
                   messages_key=messages train_on_what=last_assistant_message max_length=2048) ;;
  teacher) DATA_ARGS=(pretokenized_dataset_paths="['$POSITIVES']" max_length=10240) ;;
  *) echo "ARM must be tulu, teacher_data or teacher" >&2; exit 1 ;;
esac

uv run --isolated --extra fsdp -m skyrl.train.main_sft \
  strategy=fsdp \
  model.path="$MODEL" \
  "${DATA_ARGS[@]}" \
  num_steps=1600 \
  batch_size=512 \
  micro_train_batch_size_per_gpu=4 \
  remove_microbatch_padding=true \
  seed=42 \
  optimizer_config.lr=1.0e-6 \
  optimizer_config.num_warmup_steps=160 \
  optimizer_config.scheduler=constant_with_warmup \
  optimizer_config.adam_betas="[0.9,0.999]" \
  optimizer_config.weight_decay=0.1 \
  optimizer_config.max_grad_norm=1.0 \
  placement.num_nodes=1 \
  placement.num_gpus_per_node=$NUM_GPUS \
  fsdp_config.cpu_offload=false \
  fsdp_config.reshard_after_forward=true \
  gradsketch.trace=true \
  gradsketch.model_name="$NAME" \
  hf_save_interval=$HF_SAVE_INTERVAL \
  export_path="$OUT" \
  logger=console \
  project_name=gradsketch \
  run_name="sft_$ARM" \
  "$@"
