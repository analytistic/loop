#!/bin/bash
# One device, no sharing across training processes. Use the scheduler's visible device.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON="$PWD/.venv/bin/python"; else PYTHON=python; fi
fi
export PYTHON
SEED="${1:-42}"
[[ -e LoopCTR/code/src/models/loopctr.py ]] || git submodule update --init --recursive
"$PYTHON" - <<'PY'
import sys
import torch
from amazon_data import accelerator
assert sys.version_info >= (3,11), 'Use Python >= 3.11'
where = accelerator()
if sys.platform != 'darwin' and where != 'cuda':
    raise SystemExit('A visible CUDA GPU is required on the Linux server')
print('torch',torch.__version__,'device',where,
      torch.cuda.get_device_name(0) if where=='cuda' else '')
PY
if [[ ! -s data/amazon_prefix_v1/manifest.json ]]; then
  bash data/launch.sh amazon
fi
OMP_NUM_THREADS=2 "$PYTHON" -m unittest -v loop_ttt.test_token_depth
"$PYTHON" -u -m loop_ttt.train_token_depth --seed "$SEED"
"$PYTHON" -u -m loop_ttt.token_depth_report --seed "$SEED" --test
