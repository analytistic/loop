#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
dataset="${1:-amazon}"
if [ "$#" -gt 0 ]; then shift; fi
case "$dataset" in
  amazon) opts=(training.epochs=2);;
  taobaoads) opts=(model.d_attn=64 training.epochs=1);;
  kuaivideo) opts=(training.weight_decay=0.0005 model.moe_balance_coeff=0.0 training.epochs=1);;
  study-amazon) opts=();;
  *) echo 'Usage: bash gpu.sh {amazon|taobaoads|kuaivideo|study-amazon} [overrides]' >&2; exit 2;;
esac
if [ ! -f LoopCTR/code/scripts/run.sh ]; then git submodule update --init --recursive; fi
export PYTHON="${PYTHON:-python}"
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "A CUDA enabled PyTorch installation and a visible GPU are required"; print(torch.cuda.get_device_name(0),torch.cuda.device_count())'
if [[ "$dataset" == study-amazon ]]; then
  if [ "$#" -gt 0 ]; then echo "study-amazon takes no configuration overrides" >&2; exit 2; fi
  bash data/launch.sh amazon
  "$PYTHON" -u train_amazon.py --epochs 2
  "$PYTHON" -u amazon_assess.py
  "$PYTHON" -u extract_prefix.py
  exit 0
fi
bash data/launch.sh "$dataset" --prepare
bash LoopCTR/code/scripts/run.sh "$dataset" loopctr "dataset.data_dir=$root/data/processed/$dataset" \
  "checkpoint_dir=$root/runs/" model.loop_count=3 model.moe_balance_mode=masked \
  training.batch_size=2048 training.test_batch_size=2048 "${opts[@]}" "$@"
