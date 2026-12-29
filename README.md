# Measuring Gradient Geometry in Language-Model RLVR with Sketched Gradients

Sean O'Brien, Miguel Romero-Calvo, Soham Dan, Ying Liu and Daniel Zhang

Code and a small dataset for the paper. Every analysis in the paper runs from a count-sketch of each
trajectory's gradient, or of each optimizer step, collected during RL fine-tuning. A few thousand
numbers stand in for billions.

```
gradgeom/    the core: count-sketch, cosine matrices, J_Gram, the data format, figure style
analysis/    one module per question (below); analysis/extended/ for the additional checks
figures/     one script per group of paper figures; each writes PNGs and the CSVs behind them;
             figures/extended/ for Figures 3(b), 4, 14 and 15
collect/     collection on SkyRL: a sketching module and a small patch against upstream SkyRL
data/mini/   a reduced dataset, enough to run every analysis end to end
paper/       the paper's exact figures and tables, the data behind each, and the scripts that drew them
tests/
```

## What is where

- `paper/` holds the exact figures and tables of the paper and the data underlying each of them (one
  or more CSVs per figure and table); `paper/README.md` maps every figure and table number to its
  file, its data and its script. These are the paper's numbers.
- `data/mini/` is a reduced dataset for running the code end to end. Its numbers differ from the
  paper's (fewer prompts, rollouts and sketch buckets); see below.

## Quick start

```
pip install -e .                 # numpy and matplotlib
pip install -e ".[extended]"     # adds scipy and pyarrow, for analysis/extended and figures/extended
bash scripts/run_all.sh          # every figure and table from data/mini into results/
pytest tests
```

The mini data runs every figure script at reduced scale. It holds the six sketch-validation cells
(`s0/`); the Qwen3-0.6B path trace (66 rollout batches, per-group sketches of 32 buckets) and all
six training traces (online GRPO on Qwen3-0.6B, 1.7B and 4B; the Qwen3-4B positives-only runs, online
and offline; and a Qwen3-4B offline GRPO run that is not in the paper), each at most 1,600 steps with
flat sketches of 256 buckets (`traces/`); and the
offline cells of Qwen3-4B (depth: base, step 20, step 200; breadth: base, step 200), of Qwen3-1.7B
(breadth, step 200) and a Qwen3-4B staleness pair (not in the paper), with fewer prompts and rollouts and sketches of
128 buckets (`cells/`). Grid panels of other checkpoints read "not in this dataset".

Numbers therefore differ from the paper. Three results do not resolve at this scale: the training
runs' noise scale (no usable fit at 256 buckets), the trained model's cross-prompt Gram (at the
1/sqrt(128) noise floor) and the staleness crossover (an analysis not in the paper).
And one ordering reverses: rollouts to E[cos] = 0.5, extrapolated in the paper too, put step 200
below step 20 here, where the paper has step 20 below step 200 (1,300 against 1,600 rollouts for
GRPO on Qwen3-4B, both extrapolated; Table 14 of the paper). The
other findings keep their shape and ordering. On full-scale data the same scripts reproduce the
paper's numbers (see Reproducing the paper).

## The pipeline

1. **Collect** (`collect/`). Train on SkyRL (online GRPO, and positives-only training online or from an
   offline replay buffer) with the
   optimizer trace on, and probe checkpoints: many rollouts per prompt, each rollout's score
   gradient count-sketched per parameter group. Outputs are cells and traces in the format below.
   `collect/README.md` has a patch against upstream SkyRL, the recipe of every run and cell, and the
   paper's prompt sets.
2. **Validate the sketch** (`analysis/sketch_validation.py`, `analysis/path_consistency.py`).
   Against exact per-trajectory Grams and exact checkpoints: how well does a sketch of a given
   size reproduce the angles between trajectory gradients, and the distance a run travels?
3. **Offline estimability** (`analysis/reliability.py`, `noise_scale.py`, `prompts.py`,
   `targets.py`, `baselines.py`, `allocation.py`, `stale.py`). How many rollouts it takes to see a
   prompt's gradient, how prompts relate, which objectives are estimable, how to split a rollout
   budget, and what importance corrections cost (`stale.py` also covers staleness, which is not in
   the paper).
4. **Trajectory analysis** (`analysis/trajectory.py`). Where a run goes in parameter space.

## Data format

Two file types, both plain `.npz` with a JSON `manifest` (parameter groups, sketch buckets per
group, parameters per group, model, stage). Full field lists are in `gradgeom/data.py`.

A **cell** holds one checkpoint's trajectories on a fixed prompt set: `sketch` (n × D, groups
concatenated), `prompt`, `correct`, optionally `sketch2` (a second, independent hash),
`sqnorm` (exact per-group squared norms), `logp_policy` / `logp_sample` (sequence
log-probabilities under the trained policy and the sampler), `length` and, for validation cells,
`gram__<group>` (exact per-group Grams). Sketches are of the score gradient, grad log pi.

A **trace** holds one training run: `lr`, `wd`, per-step sketches of streams such as the Adam
update (`upd`, `upd_grp`) and the loss gradient (`g`), their exact per-group squared norms
(`sq_upd`, ...), and `anchors`, exact displacement references taken from checkpoints.

```python
from gradgeom import load_cell, cosine_matrix, j_gram
c = load_cell("data/mini/s0/qwen3-4b_step200.npz")
S = c.sketch("all", width=256)           # fold every group to 256 buckets
print(j_gram(cosine_matrix(c.gram()), cosine_matrix(S @ S.T)))
```

## Figures

| paper | script | data |
|---|---|---|
| sketch vs proxies: Gram error against storage, per component, at matched budget; two-seed split | `figures/s0_sketch.py` | `s0/` |
| path consistency; combined sketch-validation figure | `figures/s0_path.py` | `traces/*_path` |
| per-prompt reliability against rollouts (median and bands over prompts) | `figures/s1q1_f1_reliability_curves.py` | `cells/*_depth` |
| distribution of per-prompt reliability at powers-of-two budgets (not in the paper) | `figures/s1q1_f2_violins.py` | `cells/*_depth` |
| rollouts to E[cos] = 0.5; reliability against pass rate | `figures/s1q1_f3_rollouts_to_half.py` | `cells/*_depth` |
| per-prompt noise scale against the measured crossing | `figures/s1q1_f4_noise_scale.py` | `cells/*_depth` |
| cosine Gram of the per-prompt gradients | `figures/s1q2_f1_gram_heatmap.py` | `cells/*_breadth` |
| per-prompt gradient norm against pass rate, with the split-half check | `figures/s1q2_f2_norms.py` | `cells/*_breadth` |
| multi-prompt E[cos] against total rollouts | `figures/s1q2_f3_multiprompt.py` | `cells/*_breadth` |
| S1 tables: reliability by budget, rollouts to 0.5, per-prompt curves, coherence | `figures/s1_tables.py` | `cells/` |
| cosines between the aggregate gradients of objectives that weight prompts differently | `figures/s1q3_f1_target_gram.py` | `cells/*_breadth` |
| how estimable each objective is: split-half cosine and norm of its gradient | `figures/s1q3_f2_target_estimability.py` | `cells/*_breadth` |
| successes against failures within a prompt | `figures/s1q3_f3_pos_vs_neg.py` | `cells/*_breadth` |
| the GRPO family: GRPO and its success and failure terms | `figures/s1q3_f4_target_family.py` | `cells/*_breadth` |
| S1-Q3 tables: agreement and estimability of the objectives, across models | `figures/s1q3_tables.py` | `cells/*_breadth` |
| group-mean baseline against fixed baselines | `figures/s1_baselines_tables.py` | `cells/*_depth` |
| allocation: fixed-budget slices through the (prompts x rollouts) surface | `figures/s1q4_f1_alloc_slices.py` | `cells/qwen3-4b_step200_breadth` |
| allocation surface (not in the paper) | `figures/s1q4_f2_alloc_surface.py` | `cells/qwen3-4b_step200_breadth` |
| allocation rules against total budget | `figures/s1q4_f3_methods.py` | `cells/qwen3-1.7b_step200_breadth` |
| allocation surfaces of every cell, and where their optima lie | `figures/s1q4_appendix.py` | `cells/` |
| gradient norm removed by each staleness correction (not in the paper) | `figures/qa_f1_clipped_mass.py` | `cells/qwen3-4b_step21*` |
| recovering the on-policy gradient from one-step-stale rollouts (not in the paper) | `figures/qa_f2_stale_reliability.py` | `cells/qwen3-4b_step2*` |
| alignment of each step with the base-to-final direction (not in the paper) | `figures/s2_f1_final_direction_quiver.py` | `traces/` |
| straight-line ratio, whole model and per component | `figures/s2_straight_line.py` | `traces/` |
| persistence of the gradient direction across windows (not in the paper) | `figures/s2_persistence.py` | `traces/` |
| where along the run the progress was made (not in the paper) | `figures/s2_projection_profile.py` | `traces/` |
| gradient noise scale of every traced RL run, raw and Adam-preconditioned (not in the paper) | `figures/s2_noise_scale.py` | `traces/` |

## Not in the paper

Kept in the code, but not part of the paper; `scripts/run_all.sh` skips the figure scripts (run one with
`python -m figures.<name> --data data/mini --out results`):

- figure scripts: `s1q1_f2_violins` (reliability violins), `s1q4_f2_alloc_surface` (allocation surface),
  `qa_f1_clipped_mass` and `qa_f2_stale_reliability` (staleness corrections), `s2_f1_final_direction_quiver`
  and `s2_projection_profile` (projection onto the final direction), `s2_persistence` (direction
  persistence), `s2_noise_scale` (noise scale during training);
- data: the Qwen3-4B offline GRPO trace and the Qwen3-4B staleness cells in `data/mini/`;
- collection: `collect/sft.sh`, `collect/sft.py` and `collect/teacher_positives.py` (SFT runs; the paper
  has none), with their tests.

## Extended analyses

`analysis/extended/` holds the scripts behind the paper's additional checks, `figures/extended/` the
scripts that draw Figures 3(b), 4, 14 and 15, and `paper/data/extended/` their outputs at full scale.
They need the `extended` extra (`pip install -e ".[extended]"`) and run from the repository root. Most
of them read the full-scale caches, the raw probe cells or the training-log exports, which are not in
this repository; the CSVs below are their outputs. The three figure scripts and `decay_null_shift.py`
run on the shipped CSVs, and `cellpass.py` and `finite_group.py` also run on a cell of `data/mini/`
(with different numbers). `traj_nulls.py` needs a full trace: it reads the `g_v` stream (g /
sqrt(v_hat)), which the traces in `data/mini/traces/` do not carry.

Paper locations follow the paper's numbering; scripts are in `analysis/extended/` unless a path is
given. "None" marks a file that no script in this repository produces.

| data (`paper/data/extended/`) | contents | paper | script |
|---|---|---|---|
| `s1q4_f1_neyman_ratio.csv` | Neyman over uniform allocation at the same total budget | Figure 3(b) | `figures/extended/fig3b_ratio.py` |
| (`../s1q3_objectives_print.csv`, `../s1q3_f2_grid.csv`) | cosines between objectives, split-half reliability on the diagonal, unreliable objectives hatched | Figure 4 | `figures/extended/fig4_marked.py` |
| (`../s1q3_f1_grid.csv`, `../s1q3_f4_grid.csv`, `../s1q3_f2_grid.csv`) | the same for every model and checkpoint | Figures 14 and 15 | `figures/extended/fig_grids_marked.py` |
| `item_0_1_sanity.csv` | published values recomputed from the full-scale cells with the released functions; its "Table 17" rows check `../s1q3_f1_grid.csv`, the data of Figure 14 | check, not in the paper | `cellpass.py`, `aggregate.py` |
| `item_1_1_*.csv`, `item_1_x_release_prompt_id_map.csv` | the probe prompts are DeepMath-103K rows of the probed runs' training file; released prompt ids against prompt-file rows | Table 3, Appendix B.2 | none |
| `item_1_4_cells.csv` | the full-scale cells: prompts, rollouts, stream, sketch layout | Table 3, Appendix C.1 | `logp_stream.py` |
| `item_2_1_noise_scale.csv`, `item_2_2_median_uncertainty.csv`, `item_2_4_unresolved_lower_bound.csv` | median noise scale, its 95% interval, unresolved prompts and lower bounds on their noise scale | Table 8, Appendix D.1 | `cellpass.py`, `aggregate.py` |
| `item_2_3_pool_size.csv` | median noise scale from the first half of each prompt's pool | Appendix D.1 | `cellpass.py`, `aggregate.py` |
| `item_2_5_two_hashes.csv`, `item_2_5_two_hashes_per_prompt.csv` | noise scales from two independent sketches of the same rollouts | Appendix D.1 | `raw_cells.py` (part `hash`) |
| `item_2_6_*.csv` | reliability predicted from 512 rollouts per prompt against that measured on the other 1,536; depth noise scales with intervals | Appendix B.3 | `depth_post.py` |
| `item_2_8_kappa.csv`, `item_2_8_residual_ratio.csv` | the pass-rate fit kappa and its R^2, with intervals | Table 8, Appendix D.1 | `aggregate.py` |
| `item_2_9_*.csv` | crossings of cosine 0.5 and noise scales for each baseline | Table 14 (last two blocks) | `depth_post.py` |
| `item_2_10_adam_metric.csv` | noise scales in the Adam-preconditioned metric | not in the paper | `raw_cells.py` (part `adam`) |
| `item_3_1_*.csv` | baselines on the 256-prompt collection at 8, 16 and 32 rollouts per prompt | Table 15(b) | `baselines_breadth.py`, `agg2.py` |
| `item_3_2_cispo_observer_cosines.csv` | CISPO runs | not in the paper | none |
| `item_4_1_maxrl_order.csv` | MaxRL truncated at T = 15 against T = 16 | Appendix G.2 | `cellpass.py`, `aggregate.py` |
| `item_4_2_finite_group_maxrl.csv` | finite-group MaxRL estimators against their targets | Appendix G.2 | `finite_group.py` |
| `item_4_3_crosshalf.csv` | noise-corrected cosines between objectives (32 random half splits) | Table 17 | `cellpass.py`, `aggregate.py` |
| `item_4_4_predicted_reliability.csv` | split-half reliability of each objective predicted as in Appendix A.6, against the measured value | Appendix A.6, Table 16 | `agg2.py` |
| `item_5_1_*.csv` | one step of staleness: agreement with the on-policy target, gradient norm removed by each rule, contrasts | Appendix I | none |
| `item_5_2_stale_ratio.csv`, `item_5_3_*.csv` | sequence and token ratios between the step-21 policy and the step-20 sampler; shard check | Appendix I | `logp_stream.py`, `raw_cells.py` |
| `item_6_1_logp_gap.csv`, `item_6_2_*.csv`, `item_6_3_token_logw.csv` | gap between trainer and sampler log-probabilities; importance-weighted against raw stream; token log-weights | Appendix B.2 (sketched stream) | `logp_stream.py`, `raw_cells.py` |
| `item_7_1_null_repro.csv` | the simulated null, recomputed | Table 18 | none |
| `item_7_2_empirical_nulls.csv` | data-driven and batch-sign nulls | Table 18, Appendix H | none (summary of `traj_nulls.py` output) |
| `item_7_3_ema_vs_upd.csv` | the recorded update against the update rebuilt from `g_v` | Appendix H | none (summary of `traj_nulls.py` output) |
| `item_7_4_lagcos_<trace>.csv` | cosines between steps by lag, within and across rollout batches | Appendix H | `traj_nulls.py` (its `<trace>_lagcos.csv`) |
| `item_7_5_horizons.csv` | R and the data-driven null at other horizons and after the warmup | Table 19 | none (summary of `traj_nulls.py` output) |
| `item_7_6_power.csv` | R with a constant direction added to the sign-flipped stream | Table 19, Appendix H | none (summary of `traj_nulls.py` output) |
| `item_7_7_*.csv` | full-scale outputs of `figures/s0_path.py` and the `figures/s2_*` scripts | Tables 4 and 18; the rest not in the paper | none |
| `item_7_8_sketch_se.csv` | R over 100 re-sketchings of the recorded updates | Appendix H | none (summary of `traj_nulls.py` output) |
| `item_7_9_participation_ratio.csv` | effective dimension (participation ratio) of the step noise | Appendix H | none (summary of `traj_nulls.py` output) |
| `item_7_10_grad_clip.csv` | share of steps with active gradient clipping | Section 5 | none (summary of `traj_nulls.py` output) |
| `item_7_11_weight_decay.csv` | decoupled weight decay against the Adam-only path | Appendix B.4 | `weight_decay.py`; `decay_null_shift.py` prints the shifts in R from it |
| `item_8_2_traced_rewards.csv` | reward and clip curves of the traced runs | not in the paper | `rewards.py` |
| `item_9_1_nstar_prediction.csv` | predicted best rollouts per prompt against the Monte Carlo optimum | Table 11 | none |

The SFT traces in the `item_7_*` files (`qwen3-1.7b_sft_*`) belong to runs that are not in the paper.

## Reproducing the paper

From scratch, in three steps:

1. **Train** every run behind a probed checkpoint or a trace with `collect/train.sh`, as listed under
   Training runs in `collect/README.md`. Traced runs write
   `trace.npz`; `python -m collect.anchors` adds the exact path references from their checkpoints.
2. **Probe** the checkpoints with `collect/probe.sh`, following The paper's cells in
   `collect/README.md`: validation, depth and breadth cells (the staleness cells serve analyses not
   in the paper), under the file names the
   figure scripts read.
3. **Analyze**: `bash scripts/run_all.sh <data root> <out dir>`. The data root holds `s0/`,
   `traces/` and `cells/` like `data/mini/`, and the scripts run on it unchanged.

Every command runs on one node of 8 GPUs. The validation cells and the traced runs take hours; the
depth and breadth cells need thousands of rollouts per prompt and several GPU-days in all.

The paper's offline cells come in five sets. Depth cells, 16 prompts x 2048 rollouts with a
per-group sketch, feed the reliability, noise-scale and baseline analyses. Breadth cells, 256
prompts x 512-2048 rollouts (2,048 for Qwen3-4B, 1,024 for Qwen3-0.6B and 1.7B, 512 for Llama) with a flat sketch, feed the cross-prompt structure,
the objectives and (from their first probe) the allocation rules. The first probe of each breadth
cell alone, with its per-group sketch, is the `--data` of `s1q2_f3_multiprompt` and the
`--breadth-data` of the allocation surfaces (`s1q4_f1`, `s1q4_f2`, `s1q4_appendix`). One wide cell
(Qwen3-4B step 200, 113,664 buckets) is the width check of the Gram heatmap. And a staleness pair
holds rollouts sampled at step 20, scored at step 21, beside fresh step-21 rollouts. The Monte Carlo
figures default to fewer designs than the paper, so the mini run takes minutes: pass `--designs
2000` to `s1q2_f3_multiprompt` and the allocation surfaces to match the paper's Monte Carlo error.

Two properties of the collected data matter for exact reproduction. The sketches in the paper were
hashed per shard-local coordinate, which adds a seed-independent term to the Gram error on the
transformer blocks and the final norm (it is visible in the two-seed split); `collect/` hashes the
global coordinate instead, which removes it. And decoupled weight decay is not part of the recorded
Adam steps, so path references are Adam-only displacements.
