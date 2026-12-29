#!/usr/bin/env bash
# Reproduce every figure and table from a data directory (default: the bundled mini data).
#   bash scripts/run_all.sh [data dir] [output dir]
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${1:-data/mini}
OUT=${2:-results}
# Analyses kept in the code but not in the paper (see README, "Not in the paper"); run one with
#   python -m figures.<name> --data data/mini --out results
NOT_IN_PAPER=" qa_f1_clipped_mass s2_noise_scale s1q1_f2_violins s1q4_f2_alloc_surface s2_f1_final_direction_quiver s2_projection_profile qa_f2_stale_reliability s2_persistence "
for f in figures/[a-z]*.py; do
    m=$(basename "$f" .py)
    case "$NOT_IN_PAPER" in *" $m "*) continue ;; esac
    echo "== $m"
    python -m "figures.$m" --data "$DATA" --out "$OUT"
done
echo "figures and tables in $OUT/"
