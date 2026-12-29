# The paper's figures, tables and data

Exact copies of every figure and table in the paper, the data underlying each (CSV, in `data/`), and the
scripts that drew the ones redrawn for the final layout (`scripts/` and `../figures/extended/`). Numbering
follows the paper's PDF (16 figures, 19 tables). These are the paper's numbers; the reduced dataset in
`../data/mini/` gives different numbers. Paths in the last two columns are relative to the repository root.

| paper | file | data | drawn by | reduced-scale run |
|---|---|---|---|---|
| Figure 1 | `figures/f0_hero_figure_v2.png` | -- | illustration (no data) | -- |
| Figure 2 | `figures/s1q2_f1_row_tight.png` | `data/s1q2_f1_row_print.csv` | `paper/scripts/s1q2_f1_row_tight.py` | `figures/s1q2_f1_gram_heatmap.py`, `figures/s1q1_f1_reliability_curves.py` |
| Figure 3 | (a) `figures/s1q4_f1_alloc_slices_print.png`, (b) `figures/s1q4_f1_neyman_ratio.png` | (a) `data/s1q4_f1_alloc_slices_print.csv`; (b) `data/extended/s1q4_f1_neyman_ratio.csv`, from `data/allocation_gain.csv` | (a) `paper/scripts/main_figs_nolabel.py`; (b) `figures/extended/fig3b_ratio.py` | `figures/s1q4_f1_alloc_slices.py`, `figures/s1q4_f3_methods.py` |
| Figure 4 | `figures/s1q3_objectives_print_marked.png` | `data/s1q3_objectives_print.csv`; diagonal `data/s1q3_f2_grid.csv` | `figures/extended/fig4_marked.py` | `figures/s1q3_f1_target_gram.py`, `figures/s1q3_f4_target_family.py` |
| Figure 5 | `figures/s0_f3_componentwise.png` | `data/s0_f3_componentwise.csv` | pipeline (not shipped) | `figures/s0_sketch.py` |
| Figure 6 | `figures/s1q1_f4_noise_scale.png` | `data/s1q1_f4_noise_scale.csv`, `data/s1q1_f4_noise_scale_summary.csv` | pipeline (not shipped) | `figures/s1q1_f4_noise_scale.py` |
| Figure 7 | `figures/s1q1_f1_reliability_curves_grid.png` | `data/reliability_per_prompt.csv` | pipeline (not shipped) | `figures/s1q1_f1_reliability_curves.py` |
| Figure 8 | `figures/s1q4_f5_noise_vs_pass.png` | `data/s1q4_f5_noise_vs_pass.csv` | pipeline (not shipped) | `analysis/noise_scale.py` |
| Figure 9 | `figures/s1q4_f5_noise_model_2panel.png` | `data/s1q4_f5_noise_model.csv` | pipeline (not shipped) | `analysis/noise_scale.py` |
| Figure 10 | `figures/s1q2_f1_grid.png` | `data/s1q2_f1_grid_rows.csv`, `data/s1q2_f1_grid_gram_big_q06_base_breadth_d1024.csv`, `data/s1q2_f1_grid_gram_big_q06_l200_breadth_d1024.csv` (+6 more) | `paper/scripts/s1q2_f1_grid_rows.py` | `figures/s1q2_f1_gram_heatmap.py` |
| Figure 11 | `figures/s1q2_f2_grid.png` | `data/s1q2_f2_grid.csv`, `data/s1q2_f2_grid_fit.csv` | pipeline (not shipped) | `figures/s1q2_f2_norms.py` |
| Figure 12 | `figures/s1q4_f1_grid.png` | `data/s1q4_f1_grid.csv` | pipeline (not shipped) | `figures/s1q4_f1_alloc_slices.py` |
| Figure 13 | `figures/s1q4_f4_pilot.png` | `data/s1q4_f4_pilot.csv` | pipeline (not shipped) | `figures/s1q4_f3_methods.py` |
| Figure 14 | `figures/s1q3_f1_grid_marked.png` | `data/s1q3_f1_grid.csv`; diagonal `data/s1q3_f2_grid.csv` | `figures/extended/fig_grids_marked.py` | `figures/s1q3_f1_target_gram.py` |
| Figure 15 | `figures/s1q3_f4_grid_marked.png` | `data/s1q3_f4_grid.csv`; diagonal `data/s1q3_f2_grid.csv` | `figures/extended/fig_grids_marked.py` | `figures/s1q3_f4_target_family.py` |
| Figure 16 | `figures/s1q3_f3_grid.png` | `data/s1q3_f3_grid.csv`, `data/s1q3_f3_grid_summary.csv` | pipeline (not shipped) | `figures/s1q3_f3_pos_vs_neg.py` |
| Table 1 | `tables/tab_sketch_main.tex` | `data/sketch_main.csv` | `paper/scripts/tab_sketch_main_v2.py` | `figures/s0_sketch.py` |
| Table 2 | `tables/tab_tracing_main.tex` | `data/tracing_statistics.csv`, `data/trajectory_ci.csv` | `paper/scripts/tab_tracing_main.py` | `figures/s2_straight_line.py` |
| Table 3 | (inline in the paper) | `data/settings.csv` | inline (experimental settings) | -- |
| Table 4 | (inline in the paper) | `data/s0_f2_grid.csv` (also in `data/extended/item_7_7_s0_path.csv`) | inline (path reconstruction error) | `figures/s0_path.py` |
| Table 5 | `tables/tab_gram_error.tex` | `data/gram_error.csv`, `data/gram_offdiag_norms.csv`, `data/gram_error_llama_l90.csv` | pipeline; caption by `paper/scripts/patch_table_captions.py` | `figures/s0_sketch.py` |
| Table 6 | `tables/tab_adam_gram_error.tex` | `data/adam_gram_error_run3.csv` | `paper/scripts/tab_adam_gram_error_v2.py` | -- |
| Table 7 | `tables/tab_reliability_budget.tex` | `data/reliability_budget.csv` | pipeline; caption by `paper/scripts/patch_table_captions.py` | `figures/s1_tables.py` |
| Table 8 | (inline in the paper) | `data/s1q4_f5_noise_summary.csv`; median, interval and unresolved prompts `data/extended/item_2_1_noise_scale.csv`, `data/extended/item_2_2_median_uncertainty.csv` | inline (noise scales); `analysis/extended/cellpass.py`, `analysis/extended/aggregate.py` | `analysis/noise_scale.py` |
| Table 9 | `tables/tab_coherence.tex` | `data/s1q2_f1_grid.csv` | pipeline (not shipped) | `figures/s1_tables.py` |
| Table 10 | `tables/tab_prompt_splithalf.tex` | `data/prompt_splithalf.csv`, `data/prompt_splithalf_curve.csv` | pipeline (not shipped) | -- |
| Table 11 | (inline in the paper) | `data/extended/item_9_1_nstar_prediction.csv`; `data/alloc_optima_summary.csv`, `data/alloc_optima.csv` | inline (best and predicted rollouts per prompt) | `figures/s1q4_appendix.py` |
| Table 12 | `tables/tab_score_norms.tex` | `data/score_norms_summary.csv`, `data/score_norms_by_reward.csv` | pipeline (not shipped) | -- |
| Table 13 | `tables/tab_baselines.tex` | `data/baseline_reliability.csv` | pipeline; caption by `paper/scripts/patch_table_captions.py` | `figures/s1_baselines_tables.py` |
| Table 14 | `tables/tab_baselines_n05.tex` | `data/baselines_n05.csv`; last block (noise scales) `data/extended/item_2_9_baseline_noise_scale.csv` | pipeline (not shipped); last block `analysis/extended/depth_post.py` | `figures/s1_baselines_tables.py` |
| Table 15 | `tables/tab_baselines_models.tex` | (a) `data/baseline_reliability.csv`; (b) `data/extended/item_3_1_baselines_breadth.csv`, `data/extended/item_3_1_grpo_vs_fixed_at16.csv` | pipeline (not shipped); (b) `analysis/extended/baselines_breadth.py`, `analysis/extended/agg2.py` | `figures/s1_baselines_tables.py` |
| Table 16 | (inline in the paper) | `data/s1q3_f2_grid.csv` | inline (target split-half) | `figures/s1q3_f2_target_estimability.py` |
| Table 17 | `tables/tab_target_crosshalf.tex` | `data/extended/item_4_3_crosshalf.csv` | pipeline (not shipped); data by `analysis/extended/cellpass.py`, `analysis/extended/aggregate.py` | `analysis/extended/cellpass.py` |
| Table 18 | (inline in the paper) | `data/tracing_statistics.csv`, `data/trajectory_ci.csv`; data-driven null `data/extended/item_7_2_empirical_nulls.csv` | inline (trajectory statistics) | `figures/s2_straight_line.py` |
| Table 19 | (inline in the paper) | `data/extended/item_7_5_horizons.csv`; $s$ `data/extended/item_7_6_power.csv` | inline (after the warmup) | -- |

Notes. "pipeline (not shipped)": drawn by the authors' plotting pipeline from full-scale caches that are
too large to ship; every plotted number is in the listed CSV, and the listed script reproduces the same
analysis end to end on `../data/mini/` (`bash ../scripts/run_all.sh`). Inline tables are typed in the
paper's source; their numbers are in the listed CSVs. `data/settings.csv` lists the experimental settings
of Table 3 without file paths. `data/s1q2_f1_grid_gram_<cell>.csv`: the eight cosine matrices of Figure 10
(first column the prompt's pass rate; the figure orders prompts by it). `data/extended/` holds the data of
the paper's additional checks; `../README.md` (Extended analyses) maps each of its files to the paper.

Not used by any figure or table of the paper, kept for reference: `data/s0_f1_row_plateau.csv` (the Gram
error of Table 1 at the plateau checkpoints, as plotted data); `data/s1q3_f1_target_gram_l200.csv`,
`data/s1q3_f2_target_reliability_l200.csv` and `data/s1q3_f4_target_family_l200.csv` (cosines and
split-half reliabilities of the objectives at one step-200 checkpoint; Figures 14 and 15 and Table 16
give them for every checkpoint); `data/target_crosshalf.csv` (same-rollout, cross-half and disattenuated
cosines between objectives; Table 17 uses `data/extended/item_4_3_crosshalf.csv`); and
`data/trajectory_noise_prediction.csv` (the straight-line ratio predicted from each traced run's noise
scale).
