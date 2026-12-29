# Collecting gradient sketches with SkyRL

Two collection modes, added to upstream [SkyRL](https://github.com/NovaSky-AI/SkyRL) by a small
patch, and the recipes of every training run behind the paper's traces and checkpoints. The
sketching is in `gradsketch.py`; both modes write the formats read by `gradgeom.data`.

| mode | when | output |
|---|---|---|
| probe | at a fixed checkpoint | `cell.npz`: per trajectory, count-sketches of the score gradient (two independent hashes, 1024 buckets per parameter group, or one flat sketch), exact per-group squared norms, prompt id, 0/1 outcome, response length, log pi(o) under the trainer and the sampler; optionally more gradient streams and exact Grams. `rollouts.npz`: the trajectories themselves, which a later probe can re-score under another checkpoint |
| trace | at every optimiser step of an RL or SFT run | `trace.npz`: sketches of g, g/sqrt(v_hat), m and the Adam step m_hat/sqrt(v_hat), flat and per group, exact per-group squared norms, lr, weight decay and the gradient-clipping factor |

## Install

Needs one node of NVIDIA GPUs and [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/NovaSky-AI/SkyRL.git && cd SkyRL
    git checkout 9719b4f74ae9cbb6ec022a8d67c1e8a835b52c7d
    git apply <release>/collect/skyrl.patch
    bash examples/train/algorithms/dapo/prepare_dapo_data.sh   # DAPO-Math-17k -> ~/data/dapo

The patch is against commit `9719b4f` (2026-08-19), the last SkyRL commit whose dependencies are
built for CUDA 12 (torch 2.11 + cu128, vLLM 0.26). Later commits move to CUDA 13, which needs an
NVIDIA driver of version 580 or newer. The patch adds 97 lines and changes 2 in 8 files: the two
modes and the probe's options, the rollout cache and replay switches, the `positive_token_mean` loss
reduction and the trace under the SFT trainer. On later commits most hunks apply with offsets and
the worker hunk needs a small manual merge. SkyRL is Apache-2.0; this release is MIT.

## Run

From the SkyRL checkout:

    bash <release>/collect/train.sh
    MODEL=$HOME/gradsketch/train/global_step_100/policy SHARD=0 STAGE="step 100" \
        bash <release>/collect/probe.sh
    python -m collect.anchors $HOME/gradsketch/train/gradsketch/trace.npz Qwen/Qwen3-0.6B-Base \
        $HOME/gradsketch/train/global_step_*/policy                  # from the release root
    ARM=tulu bash <release>/collect/sft.sh

All scripts take `MODEL`, `NAME` (the model label written to the manifest, e.g. `Qwen3-4B`),
`NUM_GPUS` and `OUT` from the environment, and extra `key=value` overrides as arguments. They put
the release on `PYTHONPATH` and export it to the Ray workers.

- `train.sh`: RL, by default the recipe of the paper's long GRPO runs. Qwen3-0.6B-Base, GRPO on
  DAPO-Math-17k (deduplicated, not language-filtered). The batch is 512 prompts x 16 rollouts, taken
  as 16 optimiser steps of 32 prompts each, and responses are capped at 8192 tokens. Advantages are
  not divided by the group standard deviation. The loss is dual-clip PPO (eps 0.2 / 0.28, c = 10),
  averaged over the tokens of each optimiser step, with token-level importance sampling (TIS)
  truncated at 2. Sampling is at temperature 1.0 and top-p 1.0. AdamW: lr 1e-6 after 160 warmup
  steps, betas (0.9, 0.999), weight decay 0.1, gradient clipping at 1.0. `LENGTH_PENALTY` (on:
  DAPO's overlong penalty over the last 4096 tokens, plus overlong filtering) and `DYNAMIC_SAMPLING`
  (on: DAPO's filter) match the Qwen3-0.6B and 1.7B runs. Hugging Face checkpoints are saved every
  `HF_SAVE_INTERVAL=25` rollout batches. `OBJECTIVE=positives` trains on the correct rollouts only
  (below), `TIS=off` drops the importance correction, `CACHE=on` stores every rollout batch and
  `REPLAY=<OUT of a cached run>/gradsketch/rollouts` trains on a stored run's rollouts instead of
  sampling. The runs are listed under Training runs.
- `sft.sh` (not used by the paper, which has no SFT runs; its traces are not shipped): SFT with the trace on, through SkyRL's SFT trainer. `ARM=tulu` is the Tulu 3 run,
  `ARM=teacher_data` samples the teacher positives and `ARM=teacher` trains on them.
- `probe.sh`: `ROLLOUTS` (512) samples of every prompt in shard `SHARD` of `NSHARD` (8) of
  `PROMPTS`, a parquet in the DAPO-Math format (default `prompts/breadth256.parquet`, below). Shard
  k holds rows k, k + NSHARD, ..., and prompt ids are row numbers of `PROMPTS`, so no prompt may be
  longer than the 2048-token prompt limit. With `ROLLOUTS` set to an earlier probe's `OUT`, nothing
  is sampled: that probe's saved rollouts are scored under `MODEL` (re-scoring, below).
- `anchors.py`: adds `anchors` to a trace, the exact Adam-only displacement ||theta_k - P_k
  theta_0|| at each checkpoint. Here P_k is the product of AdamW's float32 weight-decay factors
  fl32(1 - lr wd) over the first k steps. `analysis.path_consistency` needs these anchors.

Outputs, under `OUT/gradsketch/`:

    cell.npz   rollouts.npz   trace.npz    the release files, e.g. gradgeom.data.load_cell("cell.npz")
    probe_parts/prompt_<id>.npz            one per prompt (cell rows and rollouts), written when done
    probe_parts/gram.npz                   exact Grams, with trainer.gradsketch.exact_gram
    trace_parts/step_<t>.npz               one per optimiser step
    rollouts/step_<t>/                     one per rollout batch of a training run, with CACHE=on

The shards of a probe write to the same `OUT`, and each assembles the parts present when it ends.
Rerunning an interrupted shard skips its prompts that already have a part. After an interruption, or
once every shard has finished, `python -m collect.gradsketch OUT/gradsketch` (from the release root)
assembles whatever parts exist.

## The paper's cells

Each recipe runs from the SkyRL checkout, one node per command; `R` is the release root and `CKPT` a
checkpoint (a Hugging Face directory, e.g. `global_step_200/policy` of `train.sh`, or
`Qwen/Qwen3-4B-Base` for "base"). File names are those the figure scripts look for under
`<data>/cells/` and `<data>/s0/`.

The prompt sets are rows of DeepMath-103K in the DAPO-Math format, taken from the probed runs' training file: `breadth256.parquet` (256 prompts), `depth64.parquet`
(64), `depth16.parquet` (every 4th row of `depth64`, the depth cells' 16), `validation.parquet`
(rows 0, 4, 8 and 12 of `depth16`) and `stale16.parquet` (16 rows of `breadth256` with both outcomes
at both checkpoints of the staleness pair).

**Validation cells** (`s0/<model>_<stage>.npz`, the sketch validation): 4 prompts x 16 rollouts, the
plain score gradient, one group per transformer block, two seeds and the exact Grams. The paper has
Qwen3-0.6B at base, step 20 and step 200, Qwen3-1.7B at step 200 and Qwen3-4B at base and step 200
(with `generator.inference_engine.gpu_memory_utilization=0.45`).

    MODEL=$CKPT PROMPTS=$R/collect/prompts/validation.parquet ROLLOUTS=16 NSHARD=1 STAGE="step 200" \
      OUT=$HOME/gradsketch/validation bash $R/collect/probe.sh "trainer.gradsketch.streams=[raw]" \
      trainer.gradsketch.group_by=layer trainer.gradsketch.exact_gram=true \
      trainer.gradsketch.collection=validation

**Depth cells** (`cells/<model>_<stage>_depth.npz`): 16 prompts x 2048 rollouts in 4 shards of 4.
All 64 prompts of `depth64.parquet` are the same recipe with `NSHARD=16`.

    for k in 0 1 2 3; do
      MODEL=$CKPT PROMPTS=$R/collect/prompts/depth16.parquet ROLLOUTS=2048 NSHARD=4 SHARD=$k \
        STAGE="step 20" OUT=$HOME/gradsketch/depth bash $R/collect/probe.sh trainer.gradsketch.collection=depth
    done

**Breadth cells** (`cells/<model>_<stage>_breadth.npz`): 256 prompts x 2048 rollouts with a flat
sketch, as four probes of 512 rollouts (each in 8 shards of 32 prompts) merged. This is the Qwen3-4B
recipe; the released Qwen3-0.6B and 1.7B cells merge two probes (1,024 rollouts per prompt) and the
Llama-3.1-8B-Instruct cells hold one probe (512). Each probe needs its
own sampling seed (`trainer.seed`): a seeded sampler may repeat its draws, and `merge` refuses
repeated seeds.

    for g in 0 1 2 3; do for k in $(seq 0 7); do
      MODEL=$CKPT ROLLOUTS=512 NSHARD=8 SHARD=$k STAGE="step 200" OUT=$HOME/gradsketch/breadth$g \
        bash $R/collect/probe.sh trainer.gradsketch.flat=true trainer.seed=$g trainer.gradsketch.collection=breadth
    done; done
    python -m collect.gradsketch merge $HOME/gradsketch/breadth{0,1,2,3} -o cells/qwen3-4b_step200_breadth.npz

The multi-prompt and allocation figures read the first probe with its per-group sketch (`--data` of
`s1q2_f3_multiprompt`, `--breadth-data` of the allocation surfaces), and the width check of the Gram
heatmap reads all four probes per group (Qwen3-4B, 111 groups x 1024 buckets). Both are the same
rollouts re-scored with the default per-group layout: `ROLLOUTS=$HOME/gradsketch/breadth$g` with the
same `MODEL`, `NSHARD` and `SHARD` and a new `OUT`, then merged as above.

**Staleness pair** (`cells/qwen3-4b_step21.npz`, `cells/qwen3-4b_step20_scored_step21.npz`):
rollouts of checkpoint 20 scored with the parameters of checkpoint 21, beside fresh rollouts of 21.
16 prompts (`stale16.parquet`) x 2048 rollouts in 4 shards of 4, flat sketches. The checkpoints are
two consecutive rollout batches of a Qwen3-4B run (`train.sh` with `HF_SAVE_INTERVAL=1`, say).

    P=$R/collect/prompts/stale16.parquet S=$HOME/gradsketch/stale
    for k in 0 1 2 3; do
      MODEL=$CKPT20 PROMPTS=$P ROLLOUTS=2048 NSHARD=4 SHARD=$k STAGE="step 20" OUT=$S/step20 \
        bash $R/collect/probe.sh trainer.gradsketch.flat=true
      MODEL=$CKPT21 PROMPTS=$P ROLLOUTS=2048 NSHARD=4 SHARD=$k STAGE="step 21" OUT=$S/step21 \
        bash $R/collect/probe.sh trainer.gradsketch.flat=true "trainer.gradsketch.streams=[is,raw]"
    done
    python -m collect.gradsketch $S/step20/gradsketch      # the complete rollout file
    for k in 0 1 2 3; do
      MODEL=$CKPT21 PROMPTS=$P ROLLOUTS=$S/step20 NSHARD=4 SHARD=$k STAGE="step 21" OUT=$S/step20_on21 \
        bash $R/collect/probe.sh trainer.gradsketch.flat=true "trainer.gradsketch.streams=[is,raw,tis]"
    done

`$S/step21/gradsketch/cell.npz` is `qwen3-4b_step21.npz` and `$S/step20_on21/gradsketch/cell.npz` is
`qwen3-4b_step20_scored_step21.npz`: `sketch` (token IS), `sketch_raw`, `sketch_tis` (truncated at
`is_clip` = 2), `logp_policy` (step 21), `logp_sample` (the step-20 sampler) and `logp_prev` (step
20's trainer), the arrays `analysis.stale` reads.

## Training runs

Every training run behind a released trace or checkpoint, as flags of `train.sh` on one
node of 8 H100s. `<name>` stands for the `OUT` of the run of that name. The two long runs used
DAPO's filter, so how many rollout batches their 20 epochs gave depends on the draws;
`trainer.max_training_steps`, counted in rollout batches, stops a rerun at the released length. The
released traces hold whole flushes of 25 optimiser steps only, so the 4B traces hold 1,575 of their
1,584 steps.

A `_path` trace is its run's trace with `anchors` added (the released files stop at the last
anchor). Any checkpoints serve; the paper's are those its runs kept: rollout batches 33, 50, 66, 99,
132, 150 and 165 for Qwen3-0.6B (1.7B: the same and 100, 198, 200, 231, 250; 4B: 25, 33, 50, 66,
75). Besides their regular checkpoints the paper's runs kept one every 33 rollout batches;
`HF_SAVE_INTERVAL=33` reproduces the mini file, the 0.6B run's first 66 batches with anchors at 33
and 66.

| release | run | recipe |
|---|---|---|
| `traces/qwen3-0.6b_grpo_online` | GRPO, online, 3,000 steps | `MODEL=Qwen/Qwen3-0.6B-Base bash train.sh trainer.max_training_steps=188` |
| `traces/qwen3-1.7b_grpo_online` | GRPO, online, 4,125 steps | `MODEL=Qwen/Qwen3-1.7B-Base bash train.sh trainer.max_training_steps=258` |
| `traces/qwen3-4b_grpo_online` | GRPO, online, 99 batches | `MODEL=Qwen/Qwen3-4B-Base LENGTH_PENALTY=off DYNAMIC_SAMPLING=off EPOCHS=3 CACHE=on bash train.sh` |
| `traces/qwen3-4b_positives_online` | positives only, online | as above, with `OBJECTIVE=positives` |
| `traces/qwen3-4b_grpo_offline` | GRPO, offline replay | `MODEL=Qwen/Qwen3-4B-Base LENGTH_PENALTY=off DYNAMIC_SAMPLING=off EPOCHS=3 TIS=off REPLAY=<qwen3-4b_grpo_online>/gradsketch/rollouts bash train.sh` |
| `traces/qwen3-4b_positives_offline` | positives only, offline replay | as above, with `OBJECTIVE=positives REPLAY=<qwen3-4b_positives_online>/gradsketch/rollouts` |
| `traces/qwen3-{0.6b,1.7b,4b}_grpo_path` | the path references of the three `_grpo_online` runs | the run's own trace, with anchors from its checkpoints: `python -m collect.anchors <name>/gradsketch/trace.npz <base model> <name>/global_step_*/policy`, with Hugging Face checkpoints saved by `HF_SAVE_INTERVAL` (see above) |
| `cells/qwen3-0.6b_*`, `s0/qwen3-0.6b_*` | GRPO on DeepMath-103K, checkpoints 20 and 200 | `MODEL=Qwen/Qwen3-0.6B-Base <R> HF_SAVE_INTERVAL=20 bash train.sh <R overrides> trainer.max_training_steps=200` |
| `cells/qwen3-1.7b_*`, `s0/qwen3-1.7b_*` | the same, Qwen3-1.7B | as above, with `MODEL=Qwen/Qwen3-1.7B-Base` and `generator.inference_engine.engine_init_kwargs.kv_cache_dtype=fp8` |
| `cells/qwen3-4b_*`, `s0/qwen3-4b_*` | the same, Qwen3-4B | as above, with `MODEL=Qwen/Qwen3-4B-Base` and `trainer.ckpt_interval=20` (step 21 resumes from its `global_step_20`) |
| `cells/qwen3-4b_step21`, `cells/qwen3-4b_step20_scored_step21` | one further batch of the 4B run, with `train.sh`'s defaults | `MODEL=Qwen/Qwen3-4B-Base HF_SAVE_INTERVAL=1 bash train.sh trainer.resume_mode=from_path trainer.resume_path=<the 4B run above>/ckpt/global_step_20 trainer.max_training_steps=21` |
| `cells/llama-3.1-8b-instruct_*` | the same, Llama-3.1-8B-Instruct, checkpoints 20 and 90 | `MODEL=NousResearch/Meta-Llama-3.1-8B-Instruct <R> HF_SAVE_INTERVAL=10 bash train.sh <R overrides> trainer.max_training_steps=90 environment.env_class=aime_frac generator.inference_engine.engine_init_kwargs.kv_cache_dtype=fp8 trainer.micro_forward_batch_size_per_gpu=2 trainer.micro_train_batch_size_per_gpu=1` |

The probe cells were taken at checkpoints of four other GRPO runs, one per model, which share a
recipe: `<R>` is `DATA=<DeepMath> LENGTH_PENALTY=off DYNAMIC_SAMPLING=off EPOCHS=5` and `<R
overrides>` is `generator.n_samples_per_prompt=8 trainer.algorithm.eps_clip_high=0.2 trainer.seed=43
trainer.micro_forward_batch_size_per_gpu=4 trainer.micro_train_batch_size_per_gpu=2`. That is
DeepMath-103K in the DAPO-Math format (`python -m collect.deepmath <DeepMath>`, from the release
root, rebuilds the exact 101,877 prompts), 8 rollouts per prompt, a symmetric clip of 0.2, the
reward exactly +-1 (no length penalty, no filter) and seed 43; the rest is `train.sh`'s. A rollout
batch is 512 prompts x 8, taken as 16 optimiser steps of 32 prompts, so checkpoint 200 follows 3,200
optimiser steps. The base cells are the base models. The 1.7B and Llama runs sampled with an fp8 KV
cache. The Llama run's reward read `\dfrac` and `\tfrac` as `\frac` (the `aime_frac` environment of
`envs.py`), since DeepMath writes most fractions as `\dfrac` and the verifier compares strings. The
Qwen3-4B checkpoint 21 of the staleness pair continued the 4B run from checkpoint 20 for one rollout
batch with `train.sh`'s defaults, so its last step differs from the first 20 in data, rollouts per
prompt, clip, length penalty and filter.

The two cells of a column of the 4B grid see identical data: an offline cell replays its online
counterpart's cache, every rollout exactly once, in a shuffled order of whole groups (seed 42). The
replay trains with the online cell's batch and optimiser-step structure, from the same base model;
the prompts the trainer requests only set the batch size. Neither importance correction applies to
replayed rollouts: the staleness of the cache (the replaying policy against the policy that sampled
it) is not corrected, and neither is the sampler-trainer mismatch that TIS corrects online, since
the paper's offline cells had no sampler logprobs; hence `TIS=off`. The PPO ratio and its clip are
computed against the replaying policy's own log-probabilities at the start of each rollout batch, as
online.

## Configuration

`trainer.gradsketch.*`:

- `probe`, `trace`: the two modes, both off by default.
- `buckets`: buckets per group, 1024. `flat_buckets`: width of the flat sketches, 4096.
- `flat`: the probe sketches all parameters as one group `all` of `flat_buckets` buckets.
- `group_by`: `component` (the default: `layer_<i>.attn`, `.mlp`, `.norm`) or `layer` (one group
  `layer_<i>` per transformer block, as in the paper's validation cells). Probe only.
- `seed`: 0.
- `streams`: the probe's gradient streams, `[is]` by default: `raw` (plain score gradient), `is`
  (token-level importance sampling, untruncated) and `tis` (truncated at `is_clip`).
- `is_clip`: truncation of the `tis` weights, 2.
- `exact_gram`: exact per-group Grams of the first stream (validation cells).
- `rollouts`: an earlier probe's export path (or its `rollouts.npz`) to re-score; set by `probe.sh`.
- `model_name`, `stage`, `collection`: labels for the manifest, e.g. `Qwen3-4B`, `step 200` and
  `depth` (`model_name` defaults to the model path).
- `shard`, `num_shards`: set by `probe.sh`.
- `cache_rollouts`: write every rollout batch to `OUT/gradsketch/rollouts`, off by default.
- `replay`: a rollout cache to train on instead of sampling, none by default.
- `replay_seed`: seed of the replay's shuffle, 42.
- `replay_logprobs`: give the trainer the cached sampler logprobs, so that TIS (on) corrects the
  staleness too. Off by default and in the paper.

The SFT trainer takes the same switches as `gradsketch.*`; only `trace` applies there.

## What is computed

- Coordinates are hashed by their global index in the concatenation of the trainable parameters, in
  `named_parameters()` order, with `gradgeom.sketch.hash_coords`. Every FSDP rank sketches its own
  shard and the sketches are summed over ranks, so the result does not depend on the world size.
  Seeds: per-group sketches use seed (seed + 1 for a probe's `sketch2`), flat sketches seed + 2
  (seed + 3), in both modes, so a probe and a trace with the same seed and width share a projection.
- Groups: `embed`, `layer_<i>.attn`, `layer_<i>.mlp`, `layer_<i>.norm`, `final_norm`, `lm_head`, in
  model order. The manifest lists them with their bucket and global parameter counts.
- Probe: one forward and backward pass per trajectory and stream, of sum_t w_t log pi(o_t) over the
  response tokens. The sum is plain, with no length or loss-reduction normalisation. The weight is
  w_t = 1 for `raw`, w_t = exp(log pi(o_t) - log pi_sampler(o_t)) for `is`, with the log-ratio
  clamped at +-20, and min(that, `is_clip`) for `tis`, all detached. The sketch holds +grad (a score
  gradient, not a loss gradient) at the sampling temperature. The first stream goes to `sketch`,
  `sketch2` and `sqnorm`, the others to `sketch_<stream>`. Sequence-level weightings are not
  applied: they follow from `logp_policy` and `logp_sample`. Every rank processes the same
  trajectory, so FSDP's gradient average is the gradient itself.
- Exact Grams: after each backward of the first stream, every rank copies its float32 shard of the
  gradient to host memory. At the end, each rank forms per-group Grams of its coordinates in
  float64, in blocks on the GPU, and the Grams are summed over ranks: `gram__<group>` and
  `gram__full` (their sum), rows in cell order. This holds 4 n P bytes of host memory per node for n
  trajectories of P parameters: for the paper's 64 trajectories, 192 GB for Qwen3-0.6B (0.75B
  trainable parameters, the untied `lm_head` included), 520 GB for Qwen3-1.7B and 1.13 TB for
  Qwen3-4B. The Gram spans the whole cell, so it needs one shard, and a rerun probes every prompt
  again.
- Rollouts: `rollouts.npz` has the rows of `cell.npz` in the same order: `prompt`, `reward`,
  `logp_policy`, `logp_sample`, and ragged `prompt_tokens`, `response_tokens` and `logp_tokens` (the
  sampler's log-probability of each response token), row i spanning `[prompt_offsets[i],
  prompt_offsets[i + 1])` and `[response_offsets[i], response_offsets[i + 1])`.
- Re-scoring: the saved rollouts take the generator's place, the r-th sample of a prompt being the
  r-th saved rollout of it, so the cell rows are those of the saving probe. `logp_sample` and the
  importance weights stay relative to the original sampler, `logp_policy` is `MODEL`'s, `logp_prev`
  is the saving probe's `logp_policy`, and the manifest records `sampled_at` and `scored_at`. Under
  the saving probe's own checkpoint it reproduces that probe's arrays: exactly for the
  log-probabilities, and the gradients up to the nondeterminism of flash-attention's backward (two
  backwards of one sequence differ by about 0.3% of the gradient's norm, most in the first layers;
  with `trainer.flash_attn=false`, SDPA attention, they were identical in our tests).
- Merge: `python -m collect.gradsketch merge <cell or OUT>... -o merged.npz` concatenates probes of
  one checkpoint and prompt set. Rows are prompt-major, then in argument order within a prompt, so
  `analysis.allocation.Pool(cell, first=512)` takes the first probe. The manifest gets the number of
  probes (`generations`), the total `rollouts_per_prompt` and every `sampling_seed`. Cells that
  differ in layout, buckets, seeds, model, stage or streams, cells with exact Grams, and probes with
  the same sampling seed are refused.
- Trace: recorded after `optimizer.step()`, from the clipped gradient and the updated moments, with
  AdamW's own bias corrections and eps. `g` is the loss gradient. Flat sketches are stored under
  `<stream>`, per-group sketches under `<stream>_grp`, exact per-group squared norms under
  `sq_<stream>`, and the per-step scalars under `lr`, `wd` and `clip` = min(1, max_norm / ||g||).
  AdamW satisfies theta_{t+1} = fl32(1 - lr_t wd) theta_t - lr_t upd_t. Under SFT the trace is
  recorded the same way, since the SFT trainer steps through the same policy worker; one step is one
  batch of `batch_size` sequences.
- Positives only (`objectives.py`, registered as the advantage estimator `positives`): advantage 1
  on every response token of a rollout with reward > 0, 0 on the others, with no group baseline. Its
  loss reduction `positive_token_mean` divides by the number of tokens with a nonzero advantage in
  each optimiser step, where `token_mean` would divide by all tokens and make the step size follow
  the batch's pass rate. The PPO loss, clipping and TIS are those of GRPO.
- Rollout cache and replay (`replay.py`, through the entry point `main.py`): the cache holds each
  batch the trainer trains on, after DAPO's filter and before its reward shaping (which a replay
  applies again): prompt and response token ids, sampler logprobs, loss masks, rewards, uids and
  stop reasons, the n rollouts of a prompt consecutive. The replay emits whole groups back to back,
  so they line up with the trainer's grouping of rows by prompt, and reshuffles when the cache is
  exhausted. It refuses a batch that is not whole groups, and a cache with a different number of
  rollouts per prompt.
- Teacher positives (`teacher_positives.py`): SkyRL's generator samples every training prompt, the
  environment's verifier scores the samples (for DAPO-Math, the "Answer:" line against the reference
  answer), and the correct ones are stored as the prompt token ids followed by the sampler's raw
  response token ids, with the loss on the response. Rendering the response through the chat
  template instead would change it: Qwen3's template adds an empty think block to a final assistant
  turn, and decoding then re-encoding is not the identity.

Supported: the FSDP backend on one node (a 1-D device mesh), full fine-tuning, no sequence
parallelism, single-turn environments for the probe (the loss mask is the response), and
sequence-level rewards for the rollout cache. `export_path` must be visible to the trainer process
and to rank 0.

## Tests

CPU only, about a minute: from the release root, with torch, numpy, safetensors, cloudpickle, pandas
and pytest installed (`pip install -e ".[collect-test]"`),

    python -m pytest collect/tests

They include real FSDP2 sharding over gloo at world sizes 1, 2 and 4. The tests of the positives
objective, the rollout cache and replay, and the SFT trace that need SkyRL itself run when it is
importable (with the patch applied) and are skipped otherwise.

On GPUs (Qwen3-0.6B-Base), the traced Adam steps of an RL or SFT run on 1 or 2 GPUs reproduce the
displacement of its saved float32 checkpoint to a relative error of 3.4e-4 (1.2e-2 without the
float32 weight-decay factors). The same saved rollouts scored on 1 and on 2 GPUs give identical
log-probabilities and sketches that agree to a cosine of 0.999 or more in every parameter group; the
remainder is the bf16 backward, whose run-to-run noise is largest in the first layers. With
flash-attention 2 the backward is itself nondeterministic, by about 3e-3 of the gradient norm.
