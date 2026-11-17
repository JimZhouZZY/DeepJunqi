#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/build-cuda}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$root/include" -c "$root/src/board.cpp" -o "$out/board.o"
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$root/include" -c "$root/cuda/topology.cpp" -o "$out/topology.o"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_61}" -Xcompiler=-fPIC -shared \
    "$root/cuda/rollout.cu" "$out/board.o" "$out/topology.o" -o "$out/libjunqi_cuda_rollout.so"
