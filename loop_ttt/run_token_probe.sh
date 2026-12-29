#!/usr/bin/env bash
# Run inside the checkout containing the existing 22 and 33 checkpoints.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON="$PWD/.venv/bin/python"; else PYTHON=python; fi
fi
seed="${1:-42}"
if [[ $# -gt 0 ]]; then shift; fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
"$PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('No CUDA device visible. Use the existing CUDA PyTorch environment.')
print('Using',torch.cuda.get_device_name(0),torch.__version__)
PY
"$PYTHON" -m unittest -v loop_ttt.test_token_probe
mkdir -p "runs/token_probe/seed$seed"
"$PYTHON" -u -m loop_ttt.token_probe --seed "$seed" "$@" 2>&1 | tee -a "runs/token_probe/seed$seed/console.log"
