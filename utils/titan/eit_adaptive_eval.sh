#!/usr/bin/env bash
# 复制为 Titan 上 EIT 评测目录的 eval.sh。
set -euo pipefail

run="$(cd "$(dirname "$0")" && pwd)"
release="$run/runtime-adaptive-eval"
python="$HOME/venvs/atdc-gpu-20261105/bin/python"
export PYTHONPATH="$release/src:$release:$release/build"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

exec "$python" -m utils.adaptive_eval \
  --run-dir "$run/trainer/obs64" \
  --report-dir "$run/trainer/eval/panel-adaptive-256pairs-obs64" \
  --setup "$HOME/code/junqi/runs/titan-human-pieces-20261125/inputs/holdout.json" \
  --pairs 256 --batch-size 4 --history-length 64 --seed 2026111399 \
  --workers 16 --devices cuda:0 cuda:1 cuda:2 cuda:3
