#!/usr/bin/env bash
set -euo pipefail

release="$(cd "$(dirname "$0")/../.." && pwd)"
run="$(cd "${1:?Pass the EIT run directory}" && pwd)"
output="$run/trainer/obs64"
python="${JUNQI_PYTHON:-/opt/conda/envs/ai4cfd/bin/python}"
stop="$output/stop"

mkdir -p "$output"
exec 9>"$run/train.lock"
flock -n 9

export PYTHONPATH="$release/src:$release:$release/build"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NCCL_IB_DISABLE=1 NCCL_P2P_DISABLE=0

launch=(
  "$python" -u -m torch.distributed.run --standalone --nproc-per-node=8 -m junqi.move_train
  --device cuda --threads 1 --output-dir "$output" --updates 0 --stop-file "$stop"
  --latest-every 2 --checkpoint-every 4 --snapshot-weights-only
)
fresh=(
  --architecture ataraxos --width 384 --transformer-depth 8 --transformer-heads 8
  --history-limit 64 --precision bf16 --fused-adam
  --cuda-judge-library "$release/build-cuda/libjunqi_cuda_rollout.so"
  --seed 2026112701 --envs 1536 --minibatch 2048 --epochs 1
  --setup-policy "$run/inputs/train.json" --random-setup-fraction 0
  --greedy-fraction 0 --imitation-updates 0
  --allow-pass --max-plies 800 --length-penalty-start 500
  --quiet-draw-penalty .5 --quiet-draw-penalty-basis remaining-pieces
  --lr .00001 --lr-end .00001 --lr-decay-updates 0
  --damping .005 --damping-end .005 --damping-updates 0
  --target-kl .1 --entropy .004 --advantage-quantile .75 --clip .2
)

for attempt in 1 2 3; do
  if [[ -e "$stop" ]]; then
    printf '%s Stop requested for %s\n' "$(date -Is)" "$output"
    exit 0
  fi
  args=("${fresh[@]}")
  if [[ -f "$output/latest.pt" ]]; then
    args=(--resume "$output/latest.pt")
  elif [[ -s "$output/metrics.jsonl" ]] || compgen -G "$output/checkpoint_*.pt" > /dev/null; then
    printf '%s\n' "Missing latest.pt for an existing training run in $output" >&2
    exit 1
  elif [[ -f "$output/initial.pt" ]]; then
    args=(--resume "$output/initial.pt")
  fi
  printf '%s Starting EIT workers (attempt %s, release %s)\n' "$(date -Is)" "$attempt" "$release"
  if "${launch[@]}" "${args[@]}"; then
    exit 0
  fi
  printf '%s EIT workers exited with an error (attempt %s)\n' "$(date -Is)" "$attempt" >&2
  if (( attempt < 3 )); then
    sleep 30
  fi
done
exit 1
