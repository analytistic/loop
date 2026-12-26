#!/usr/bin/env bash
# Reproduce the Amazon history and exit study on CUDA or MPS.
set -euo pipefail
cd "$(dirname "$0")"
seed="${1:-42}"
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "Usage: bash ttt.sh [seed]"; exit 2; }
if [[ ! -f LoopCTR/code/scripts/train.py ]]; then git submodule update --init --recursive; fi
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHON="${PYTHON:-python}"
if [[ ! -f results/amazon_masked_seed42/test_trajectories.npz || ! -f results/loop_policy/validation_prefix.npy ]]; then
  echo "Run bash gpu.sh study-amazon first to build the index and baseline trajectories." >&2
  exit 1
fi
if [[ ! -f "results/amazon_masked_seed${seed}/best.pt" ]]; then
  echo "Missing checkpoint. Train with python train_amazon.py --seed $seed --epochs 2" >&2
  exit 1
fi
run() { "$PYTHON" -u -m "loop_ttt.$1" "${@:2}"; }
run memory
run season
run collect --seed "$seed"
run forecast "$seed" 85 base
run forecast "$seed" 32 large
run experiment fit "$seed" large
run experiment predict "$seed" large
run evaluate "$seed" large
run disjoint "$seed" large
run ablate "$seed"
run budget "$seed"
run benchmark --seed "$seed"
if [[ "$seed" == 42 ]]; then
  run diagnosis 42 large
  run field
  run support
  run gradient
  run slates
fi
