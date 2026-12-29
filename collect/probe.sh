#!/usr/bin/env bash
# Probe one checkpoint: ROLLOUTS samples of each prompt in PROMPTS and a sketch of the score gradient
# of every sample, importance-sampling corrected token by token (trainer.gradsketch.probe). No
# weights are updated. With ROLLOUTS set to an earlier probe's OUT instead of a number, the rollouts
# that probe saved are scored under MODEL and nothing is sampled. collect/README.md has the recipe
# of each of the paper's cells (validation, depth, breadth, staleness).
# Run from the patched SkyRL checkout:  MODEL=... bash <release>/collect/probe.sh [key=value ...]
# Writes <OUT>/gradsketch/cell.npz and rollouts.npz. Shards of one cell share OUT; prompt ids are
# row numbers of PROMPTS. Rerunning an interrupted shard only probes its missing prompts.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" SKYRL_PYTHONPATH_EXPORT=1

: "${MODEL:?set MODEL to a Hugging Face checkpoint (directory or hub name)}"
: "${PROMPTS:=$REPO/collect/prompts/breadth256.parquet}"   # any parquet in the DAPO-Math format
: "${ROLLOUTS:=512}"     # samples per prompt, or an earlier probe's OUT to re-score its rollouts
: "${NSHARD:=8}"        # the run takes rows SHARD, SHARD + NSHARD, ... of PROMPTS
: "${SHARD:=0}"
: "${NAME:=}"           # model label for the manifest, e.g. Qwen3-4B (default: MODEL)
: "${STAGE:=}"          # label for the manifest, e.g. base or "step 200"
: "${NUM_GPUS:=8}"
: "${OUT:=$HOME/gradsketch/probe}"

mkdir -p "$OUT"
SET="$OUT/prompts.shard${SHARD}of${NSHARD}.parquet"
RESCORE=()
case $ROLLOUTS in *[!0-9]*) RESCORE=(trainer.gradsketch.rollouts="$ROLLOUTS") ;; esac
SIZES=$(uv run --isolated --extra fsdp python -c "
import json, os
import numpy as np, pandas as pd
d = pd.read_parquet('$PROMPTS').iloc[$SHARD::$NSHARD]
d.to_parquet('$SET')
r = '$ROLLOUTS'
if not r.isdigit():  # as many samples per prompt as the earlier probe saved
    f = os.path.join(r, 'gradsketch', 'rollouts.npz') if os.path.isdir(r) else r
    r = json.loads(str(np.load(f)['manifest']))['rollouts_per_prompt']
print(len(d), r)" | tail -1)
read -r N SAMPLES <<< "$SIZES"

uv run --isolated --extra fsdp -m skyrl.train.entrypoints.main_base \
  data.train_data="['$SET']" \
  environment.env_class=aime \
  trainer.algorithm.use_kl_loss=false \
  trainer.policy.model.path="$MODEL" \
  trainer.gradsketch.probe=true \
  trainer.gradsketch.model_name="$NAME" \
  trainer.gradsketch.stage="$STAGE" \
  trainer.gradsketch.shard=$SHARD \
  trainer.gradsketch.num_shards=$NSHARD \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.sampling_params.logprobs=1 \
  generator.sampling_params.max_generate_length=8192 \
  trainer.max_prompt_length=2048 \
  generator.n_samples_per_prompt=$SAMPLES \
  trainer.train_batch_size=$N \
  trainer.policy_mini_batch_size=$N \
  trainer.micro_forward_batch_size_per_gpu=4 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.strategy=fsdp \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_GPUS \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.enforce_eager=true \
  generator.inference_engine.gpu_memory_utilization=0.7 \
  generator.batched=true \
  trainer.eval_interval=-1 \
  trainer.eval_before_train=false \
  trainer.ckpt_interval=-1 \
  trainer.hf_save_interval=-1 \
  trainer.resume_mode=null \
  trainer.export_path="$OUT" \
  trainer.ckpt_path="$OUT/ckpt" \
  trainer.log_path="$OUT/logs" \
  trainer.logger=console \
  trainer.project_name=gradsketch \
  trainer.run_name=probe \
  "${RESCORE[@]}" \
  "$@"
