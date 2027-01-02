#!/usr/bin/env bash
# Each arm uses one GPU. Respect the allocation inherited from the job scheduler.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-run}"
workers="${CTR18_GPUS:-1}"
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid CTR18_GPUS" >&2; exit 2; }
case "$mode" in
    check|prepare|smoke|run|report) ;;
    *) echo "Usage: bash run_ctr18.sh [check|prepare|smoke|run|report]" >&2; exit 2 ;;
esac
rev=be32b9a7aacc05b9a92281d0ee3d911673081776
if [[ ! -f LoopCTR/code/src/models/loopctr.py ]]; then
    git submodule update --init --depth 1 -- LoopCTR
fi
[[ "$(git -C LoopCTR rev-parse HEAD)" == "$rev" ]] || { echo "Wrong LoopCTR commit" >&2; exit 1; }
git -C LoopCTR diff --quiet HEAD -- code || { echo "Local modifications to LoopCTR/code" >&2; exit 1; }
if [[ -z "${PYTHON:-}" ]]; then
    for candidate in "$PWD/.venv/bin/python" "$PWD/../loop-ctr12/.venv/bin/python" "$PWD/../loop/.venv/bin/python" python3; do
        if "$candidate" -c 'import sys,torch; assert sys.version_info>=(3,11)' 2>/dev/null; then
            PYTHON="$candidate"
            break
        fi
    done
fi
: "${PYTHON:?Set PYTHON to the absolute path of a Python 3.11+ interpreter with PyTorch}"
export PYTHON
"$PYTHON" - "$mode" "$workers" <<'PY'
import sys, torch
if sys.version_info < (3,11):
    sys.exit('Python 3.11+ required')
print('Python',sys.version.split()[0],'PyTorch',torch.__version__)
if sys.argv[1]=='run':
    if not torch.cuda.is_available():
        sys.exit('No CUDA device visible. Check the job allocation and PYTHON.')
    n = int(sys.argv[2])
    if torch.cuda.device_count() < n:
        sys.exit(f'Requested {n} GPUs, only {torch.cuda.device_count()} visible')
    print('GPUs', [torch.cuda.get_device_name(i) for i in range(n)])
PY
if ! "$PYTHON" -c 'import numpy,scipy,ruamel.yaml,h5py' 2>/dev/null; then
    "$PYTHON" -m pip install 'numpy>=1.24' 'scipy>=1.10' 'ruamel.yaml>=0.17' 'h5py>=3.9'
fi
if [[ "$mode" == check || "$mode" == smoke || "$mode" == run ]]; then
    "$PYTHON" -m unittest -v loop_ttt.test_stackctr loop_ttt.test_ctr12 loop_ttt.test_ctr18
fi
if [[ "$mode" == check ]]; then exit 0; fi
cache="${CTR_CACHE:-$HOME/loop_cache/ctr12_amazon}"
out="${CTR18_OUT:-$PWD/runs/ctr18}"
controls="${CTR12_FULL:-$PWD/../loop-ctr12/runs/ctr12/full}"
archive=AmazonElectronics_x1.zip
if [[ ! -f "$cache/manifest.json" && ! -e "data/$archive" ]]; then
    for prior in ../loop-ctr12 ../loop; do
        if [[ -f "$prior/data/$archive" ]]; then
            cp -n "$prior/data/$archive" "data/$archive"
            break
        fi
    done
fi
args=(--cache "$cache" --out "$out" --workers "$workers")
if [[ -d "$controls" ]]; then
    echo "Candidate CTR12 controls: $controls"
    args+=(--controls "$controls")
fi
echo "CTR18 output: $out"
if [[ "$mode" == run ]]; then
    "$PYTHON" - "$out" <<'PYLOCK'
import fcntl, pathlib, sys
p = pathlib.Path(sys.argv[1])/'full'
p.mkdir(parents=True, exist_ok=True)
with (p/'.ctr12.lock').open('a') as f:
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f'CTR18 already running in {p}. Leave that run intact.')
PYLOCK
    "$PYTHON" -u -m loop_ttt.ctr18 smoke "${args[@]}"
fi
exec "$PYTHON" -u -m loop_ttt.ctr18 "$mode" "${args[@]}"
