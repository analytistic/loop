#!/usr/bin/env bash
# One GPU per invocation. The default queue runs all 99 cells serially.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON="$PWD/.venv/bin/python"; else PYTHON=python; fi
fi
export PYTHON
export ROLE_RUNS="${ROLE_RUNS:-$PWD/runs/role_study}"
mkdir -p "$ROLE_RUNS"
if [[ "${1:-}" == --background ]]; then
  shift
  log="$ROLE_RUNS/launch-$(date +%Y%m%d-%H%M%S)-$$"
  "$PYTHON" - "$log" "$@" <<'PY'
from pathlib import Path
import subprocess, sys
base = sys.argv[1]
command = 'log="$1"; shift; bash loop_ttt/run_role_study.sh "$@"; rc=$?; echo "$rc" > "$log.exit"; exit "$rc"'
with open(base+'.log','xb') as out:
    process = subprocess.Popen(['bash','-c',command,'role-study',base,*sys.argv[2:]],
        stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
Path(base+'.pid').write_text(str(process.pid)+'\n')
PY
  echo "Submitted, follow the log at $log.log"
  echo "Check the exit code at $log.exit"
  exit 0
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
[[ -e LoopCTR/code/src/models/loopctr.py ]] || git submodule update --init --recursive
if [[ "$(git -C LoopCTR rev-parse HEAD)" != "$(git rev-parse HEAD:LoopCTR)" ]]; then
  echo 'LoopCTR submodule revision differs from the experiment revision.' >&2
  exit 1
fi
"$PYTHON" - <<'PY'
import sys,torch
if sys.version_info<(3,11):
    raise SystemExit('Use Python 3.11+ with the CUDA PyTorch environment')
if torch.cuda.is_available():
    print('Visible GPU 0:',torch.cuda.get_device_name(0),torch.__version__)
PY
if [[ " $* " != *" --report-only "* ]]; then
  "$PYTHON" -m unittest -v loop_ttt.test_token_depth loop_ttt.test_role_study
fi
"$PYTHON" -u -m loop_ttt.role_study "$@" 2>&1 | tee -a "$ROLE_RUNS/console-$$.log"
