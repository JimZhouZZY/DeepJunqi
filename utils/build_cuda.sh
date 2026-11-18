#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/build-cuda}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"

# CPU 棋盘以 C++20 导出，CUDA 共享库直接复用这份拓扑。
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$root/src/native/include" \
  -c "$root/src/native/engine/board.cpp" -o "$out/board.o"
"${CXX:-c++}" -O3 -std=c++20 -fPIC -I"$root/src/native/include" \
  -c "$root/src/native/cuda/topology.cpp" -o "$out/topology.o"

"${NVCC:-nvcc}" -std=c++17 -O3 -arch="${CUDA_ARCH:-sm_61}" -Xcompiler=-fPIC -shared \
  "$root/src/native/cuda/rollout.cu" "$out/board.o" "$out/topology.o" -o "$out/libjunqi_cuda_rollout.so"
