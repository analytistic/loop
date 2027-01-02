#!/usr/bin/env bash
# Evaluate existing CTR54 baseline checkpoints sequentially on one visible device.
set -euo pipefail
cd "$(dirname "$0")"
export ROLE_CACHE="${ROLE_CACHE:-$HOME/loop_cache/ctr54_v1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if [[ -z "${PYTHON:-}" ]]; then
    for py in .venv/bin/python ../loop-ctr18/.venv/bin/python ../loop-ctr12/.venv/bin/python ../loop/.venv/bin/python python3; do
        if "$py" -c 'import sys,torch,numpy,scipy,ruamel.yaml; assert sys.version_info >= (3,11)' 2>/dev/null; then
            PYTHON="$py"
            break
        fi
    done
fi
exec "${PYTHON:?Set PYTHON to your CTR54 Python interpreter}" -u -m loop_ttt.history_overlap "$@"
