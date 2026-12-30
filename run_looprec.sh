#!/usr/bin/env bash
# Single visible GPU by default. No global Git or device configuration changes.
set -euo pipefail
cd "$(dirname "$0")"
mode="${1:-run}"
case "$mode" in run|prepare|check|report) ;; *) echo "Usage: bash run_looprec.sh [run|prepare|check|report]" >&2; exit 2;; esac
upstream=646e5c7ed161127fb43e488b02f1d1abe09c4c66
if [[ ! -f LoopRec/src/models/LoopRec.py ]]; then
  git submodule update --init --depth 1 -- LoopRec
fi
[[ "$(git -C LoopRec rev-parse HEAD)" == "$upstream" ]] || { echo "Unexpected LoopRec revision" >&2; exit 1; }
if [[ -z "${PYTHON:-}" ]]; then
  for exe in .venv/bin/python LoopRec/.venv/bin/python python3; do
    if "$exe" -c 'import sys,torch; assert sys.version_info >= (3,10)' 2>/dev/null; then
      PYTHON="$exe"
      break
    fi
  done
fi
: "${PYTHON:?Set PYTHON to Python 3.10+ with PyTorch installed}"
"$PYTHON" -c 'import sys,torch; assert sys.version_info >= (3,10); print(sys.version.split()[0],torch.__version__)'
if ! "$PYTHON" -c 'import pandas, numpy, tqdm, pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pip install 'pandas>=1.5' 'numpy>=1.24' 'tqdm>=4.66' 'pytest>=8'
fi
"$PYTHON" -m pytest -q test_looprec.py
if [[ "$mode" == check ]]; then exit; fi
device="${DEVICE:-cuda}"
if [[ "$device" == cuda && "$mode" != prepare ]]; then
  "$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "No visible CUDA device"; print(torch.cuda.get_device_name(0))'
fi
root="${LOOPREC_DATA_ROOT:-$PWD/LoopRec/datasets}"
dst="$root/processed_clean_v3_rearec"
data="$dst/Software"
if [[ ! -s "$data/Software.train.remap.csv" || ! -s "$data/Software.valid.remap.csv" || ! -s "$data/Software.test.remap.csv" ]]; then
  raw="$root/raw/Software"
  mkdir -p "$raw"
  archive="$raw/Software.jsonl.gz"
  if [[ ! -s "$raw/Software.jsonl" ]]; then
    if [[ ! -f "$archive" ]]; then
      curl --fail --show-error --location --retry 5 --connect-timeout 30 --continue-at - \
        'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Software.jsonl.gz' -o "$archive.part"
      mv "$archive.part" "$archive"
    fi
    "$PYTHON" - "$archive" <<'PY'
import hashlib,sys
h=hashlib.sha256()
with open(sys.argv[1],'rb') as f:
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
if h.hexdigest()!='ad5ee05daaa71932a211d123d496c0b744eba9caa026ba667cd4a0986ebb31be':
    sys.exit('Raw Software download mismatch. Check the archive before preprocessing.')
PY
    gzip -dc "$archive" > "$raw/Software.jsonl.part"
    mv "$raw/Software.jsonl.part" "$raw/Software.jsonl"
  fi
  "$PYTHON" LoopRec/datasets/scripts/amazon-preprocess-abs.py --profile amazon_abs_v1 \
    --dataset Software --raw-root "$root/raw" --output-root "$root/processed_clean"
  "$PYTHON" LoopRec/datasets/scripts/amazon-preprocess-abs.py --profile amazon_abs_v3_rearec \
    --dataset Software --canonical-input-root "$root/processed_clean" --output-root "$dst"
fi
if [[ "$mode" == prepare ]]; then exit; fi
out="${LOOPREC_OUT:-$PWD/runs/looprec_$device}"
read -r -a seeds <<< "${SEEDS:-42 73 137 202 3407}"
read -r -a arms <<< "${ARMS:-adaptive memory fixed sasrec}"
opts=(--device "$device" --seeds "${seeds[@]}" --arms "${arms[@]}" --out "$out" --data "$dst")
if [[ "$mode" == run ]]; then
  "$PYTHON" -u train_looprec.py "${opts[@]}"
fi
"$PYTHON" -u looprec_report.py "${opts[@]}"
