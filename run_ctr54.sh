#!/usr/bin/env bash
# Amazon + TaobaoAds + KuaiVideo, one independent model per allocated GPU.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-run}"
case "$mode" in
  check|prepare|smoke|run|report) ;;
  *) echo 'Usage: bash run_ctr54.sh [check|prepare|smoke|run|report]' >&2; exit 2;;
esac
export CTR18_GPUS="${CTR18_GPUS:-8}"
export ROLE_CACHE="${ROLE_CACHE:-$HOME/loop_cache/ctr54_v1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if [[ -z "${PYTHON:-}" ]]; then
    for path in "$PWD/.venv/bin/python" "$PWD/../loop-ctr18/.venv/bin/python" "$PWD/../loop-ctr12/.venv/bin/python" "$PWD/../loop/.venv/bin/python" python3; do
        if "$path" -c 'import sys,torch; assert sys.version_info >= (3,11)' 2>/dev/null; then
            PYTHON="$path"
            break
        fi
    done
fi
export PYTHON="${PYTHON:?Set PYTHON to an interpreter with Python 3.11+ and torch}"
bash run_ctr18.sh check
"$PYTHON" -m unittest -v loop_ttt.test_ctr54
if [[ "$mode" == check ]]; then exit 0; fi
if [[ "$mode" == run ]]; then
    "$PYTHON" - <<'PY'
import os,torch
n = int(os.environ['CTR18_GPUS'])
if torch.cuda.device_count() < n:
    raise SystemExit(f'Need {n} visible GPUs, found {torch.cuda.device_count()}')
print('Allocation', [torch.cuda.get_device_name(i) for i in range(n)])
PY
fi
out="${CTR54_OUT:-$PWD/runs/ctr54}"
amazon="${CTR18_OUT:-$PWD/runs/ctr18}"
cache="${CTR_CACHE:-$HOME/loop_cache/ctr12_amazon}"
controls="${CTR12_FULL:-$PWD/../loop-ctr12/runs/ctr12/full}"
if [[ -z "${CTR18_OUT:-}" && ! -e "$amazon" && -d "$PWD/../loop-ctr18/runs/ctr18" ]]; then
    amazon="$PWD/../loop-ctr18/runs/ctr18"
fi
# Look for locally prepared RecZoo data before invoking the verified downloader.
for archive in AmazonElectronics_x1.zip TaobaoAd_x1.zip KuaiVideo_x1.zip; do
    [[ ! -e "data/$archive" ]] || continue
    if [[ "$archive" == Amazon* && -f "$cache/manifest.json" ]]; then continue; fi
    if [[ "$archive" != Amazon* && -n "${CTR54_PROCESSED:-}" ]]; then continue; fi
    for src in ../loop/data ../loop-ctr12/data ../loop-ctr18/data; do
        if [[ -f "$src/$archive" ]]; then
            cp -n "$src/$archive" "data/$archive"
            break
        fi
    done
done
args=(--workers "$CTR18_GPUS" --out "$out" --amazon "$amazon" --cache "$cache")
if [[ -d "$controls" ]]; then args+=(--controls "$controls"); fi
echo "CTR54 output: $out; Amazon: $amazon; cache: $ROLE_CACHE; workers: $CTR18_GPUS"
if [[ "$mode" == run ]]; then
    "$PYTHON" -u -m loop_ttt.ctr54 smoke "${args[@]}"
fi
exec "$PYTHON" -u -m loop_ttt.ctr54 "$mode" "${args[@]}"
