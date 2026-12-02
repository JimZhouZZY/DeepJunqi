#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
ruleset=four-dark-v1
if [[ "${1:-}" == --ruleset ]]; then
  ruleset="${2:?expected four-dark-v1 or two-dark-v1}"
  shift 2
elif [[ "${1:-}" == --ruleset=* ]]; then
  ruleset="${1#--ruleset=}"
  shift
fi

case "$ruleset" in
  four-dark-v1)
    variant=four_dark
    out="${1:-$root/build-cuda}"
    library=libjunqi_cuda_rollout.so
    arch="${CUDA_ARCH:-sm_61}"
    ;;
  two-dark-v1)
    variant=two_dark
    out="${1:-$root/build-cuda-two}"
    library=libjunqi_two_cuda_rollout.so
    arch="${CUDA_ARCH:-sm_80}"
    ;;
  *)
    echo "unknown ruleset: $ruleset" >&2
    exit 2
    ;;
esac

if [[ $# -eq 1 && "$1" == --help ]]; then
  echo "Usage: bash utils/build_cuda.sh [--ruleset four-dark-v1|two-dark-v1] [output-dir]"
  exit 0
fi
if [[ "${1:-}" == -* || $# -gt 1 ]]; then
  echo "unexpected arguments: $*" >&2
  exit 2
fi

mkdir -p "$out"
out="$(cd "$out" && pwd)"
native="$root/src/native"
src="$native/cuda/$variant"
board="$native/engine/${variant}/board.cpp"
# 每个后端从对应 CPU 棋盘导出拓扑，再链接共用的设备内核。
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$native" -c "$board" -o "$out/board.o"
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$native" -c "$src/topology.cpp" -o "$out/topology.o"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch="$arch" -Xcompiler=-fPIC -shared \
  "$src/rollout.cu" "$out/board.o" "$out/topology.o" -o "$out/$library"
