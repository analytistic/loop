#!/bin/zsh
set -eu
cd "${0:A:h}"
.venv/bin/python -u train_amazon.py --epochs 2
.venv/bin/python -u amazon_assess.py
