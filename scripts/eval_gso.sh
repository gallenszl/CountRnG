#!/bin/bash
# Evaluate CountRnG on GSO and print its row of the paper's table (every column except the Chamfer distance).
#
#   bash scripts/eval_gso.sh <weights file> <GSO renderings directory> <output directory> [number of input views]
#
# Run it from the repository root. The number of input views is 4 by default (Tab. 1 of the paper); 1, 2 and 8
# reproduce the table "Different numbers of input views" of the supplementary material.
# Two passes over the 1,030 objects are made, each with the same N input views:
#   novel_view   10 novel target views per object -> pose of the input views, novel-view depth, novel-view synthesis
#   source_view  the N input views are also the targets -> source-view depth
# The view tables are in data/eval_views/ (N = 4 is the evaluation split of RnG). Results are written to
# <output directory>/<N>_input_views/. A pass that is already complete is skipped.
#
# Environment variables: PYTHON (default: python), NPROC (number of GPUs / processes, default 1; the numbers in the
# README were obtained with 1).
set -euo pipefail
[ $# -eq 3 ] || [ $# -eq 4 ] || { sed -n 2,15p "$0"; exit 1; }
WEIGHTS=$1; GSO=$2; N=${4:-4}; OUT=$3/${N}_input_views
PYTHON=${PYTHON:-python}
NPROC=${NPROC:-1}
[ -f inference.py ] && [ -f configs/countrng_256.yaml ] || { echo "run this script from the repository root"; exit 1; }
[ -f "$WEIGHTS" ] || { echo "weights file not found: $WEIGHTS"; exit 1; }
[ -d "$GSO" ] || { echo "GSO directory not found: $GSO"; exit 1; }
[ -f "data/eval_views/gso_${N}in_10tgt.json" ] || { echo "number of input views must be 1, 2, 4 or 8 (got: $N)"; exit 1; }
NOBJ=$(grep -c . data/gso.txt)

run_pass() {   # <name> [key=value overrides ...]
  local name=$1; shift
  local dir=$OUT/$name
  if [ -f "$dir/average_metrics_pose.txt" ] && [ "$(ls -1d "$dir"/[0-9]* 2>/dev/null | wc -l)" = "$NOBJ" ]; then
    echo "== $name: already complete ($NOBJ objects), skipping"; return 0
  fi
  if [ -d "$dir" ] && [ -n "$(ls -A "$dir")" ]; then
    echo "== $name: $dir exists but is incomplete; remove it and run again"; exit 1
  fi
  echo "== $name ($N input views): start $(date '+%F %T')"
  "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$NPROC" \
    inference.py --config configs/countrng_256.yaml \
    inference.weights="$WEIGHTS" \
    training.val_dataset_cfgs.root_dir="$GSO" \
    training.val_dataset_cfgs.training.num_input_views="$N" \
    inference_out_dir="$dir" "$@"
  local n; n=$(ls -1d "$dir"/[0-9]* 2>/dev/null | wc -l)
  [ "$n" = "$NOBJ" ] || { echo "== $name: $n of $NOBJ objects were written"; exit 1; }
  echo "== $name: done $(date '+%F %T')"
}

run_pass novel_view \
  inference.view_idx_file_path="data/eval_views/gso_${N}in_10tgt.json"
run_pass source_view \
  inference.view_idx_file_path="data/eval_views/gso_${N}in_srcview.json" \
  training.val_dataset_cfgs.training.num_target_views="$N"
"$PYTHON" tools/print_table.py "$OUT/novel_view" "$OUT/source_view" "$N"
