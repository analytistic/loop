#!/usr/bin/env bash
# CUDA_VISIBLE_DEVICES=0,1 bash readout.sh [first|all|smoke|summarize]
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
mode="${1:-all}"
case "$mode" in first|all|smoke|summarize) ;; *) echo 'Usage: bash readout.sh [first|all|smoke|summarize]' >&2; exit 2;; esac
if [[ ! -f LoopCTR/code/scripts/train.py ]]; then git submodule update --init --recursive; fi
if [[ "$mode" != summarize ]]; then
  "$PYTHON" -c 'import torch,sys; assert sys.version_info>=(3,11); assert torch.cuda.is_available(), "Select a CUDA environment"; print("Visible GPUs",torch.cuda.device_count())'
  bash data/launch.sh amazon
  "$PYTHON" amazon_data.py
fi
exec "$PYTHON" -u readout_grid.py "$mode"
