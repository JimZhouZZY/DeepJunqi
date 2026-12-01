#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/build-cuda-two}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$root/src/native/two_dark" \
  -c "$root/src/native/two_dark/board.cpp" -o "$out/board.o"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_80}" -Xcompiler=-fPIC -shared \
  -I"$root/src/native/two_dark" -I"$root/src/native/cuda_two" \
  "$root/src/native/cuda_two/rollout.cu" "$root/src/native/cuda_two/topology.cpp" "$out/board.o" \
  -o "$out/libjunqi_two_cuda_rollout.so"
