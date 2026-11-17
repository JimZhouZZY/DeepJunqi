#!/usr/bin/env bash
# Install as eval.sh in the Titan run directory, next to inputs/ and runtime/.
set -euo pipefail

run="$(cd "$(dirname "$0")" && pwd)"
python="$HOME/venvs/atdc-gpu-20261105/bin/python"
export PYTHONPATH="$run/runtime/python:$run/runtime/build"
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

routine_seed=2026111399
seed="$routine_seed"
pairs=64
report_dir="$run/trainer/eval/panel-11072-1504"
snapshot_args=(--keep-recent 12 --keep-daily 7)
opponents=(--opponent "$run/inputs/reference-11072.pt"
           --opponent "$run/inputs/reference-1504.pt")

if [[ "$#" -gt 0 ]]; then
    if [[ "$1" != milestone || "$#" -lt 2 || "$#" -gt 3 ]]; then
        printf 'Usage: %s [milestone CHECKPOINT [SEED]]\n' "$0" >&2
        exit 2
    fi
    checkpoint="$2"
    if [[ ! "${checkpoint##*/}" =~ ^checkpoint_[0-9]+\.pt$ ]]; then
        printf 'Select an immutable checkpoint_NNNN.pt snapshot.\n' >&2
        exit 2
    fi
    seed="${3:-$("$python" -c 'import secrets; print(secrets.randbits(63))')}"
    if [[ ! "$seed" =~ ^(0|[1-9][0-9]*)$ || "$seed" == "$routine_seed" ]]; then
        printf 'Use a nonnegative integer seed different from %s.\n' "$routine_seed" >&2
        exit 2
    fi
    pairs=256
    report_dir="$run/trainer/eval/milestone-11072-1504/seed-$seed"
    snapshot_args=(--checkpoint "$checkpoint")
    opponents+=(--opponent "$run/inputs/continuation.pt"
                --opponent "$run/inputs/start.pt")
fi

exec 9>"$run/eval.lock"
if ! /usr/bin/flock -n 9; then
    printf 'Another Junqi evaluation is holding %s.\n' "$run/eval.lock" >&2
    if [[ "$pairs" == 64 ]]; then
        exit 0
    fi
    exit 75
fi

if [[ "$pairs" == 256 && ! -f "$checkpoint" ]]; then
    printf 'Checkpoint not found: %s\n' "$checkpoint" >&2
    exit 2
fi

exec "$python" -u -m junqi.monitor \
    --run-dir "$run/trainer" --report-dir "$report_dir" --setup "$run/inputs/holdout.json" \
    "${opponents[@]}" \
    --pairs "$pairs" --batch-size 64 --seed "$seed" --threads 1 --device cuda --once \
    "${snapshot_args[@]}"
