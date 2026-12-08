#!/usr/bin/env bash
# 在 Titan 上当前最空闲的 GPU 启动分析棋盘，并把端口转发到本机。
#
# 用法：utils/titan/workbench.sh [utils.web 的参数，路径按 Titan 上的位置填写]
# 例如：utils/titan/workbench.sh --search-model models/eit-9504.pt --layouts holdout.json
# 相对路径以远端目录 $REMOTE 为基准。按 Ctrl-C 同时结束转发和远端服务。
set -euo pipefail

HOST="${JUNQI_TITAN_HOST:-titan}"
REMOTE="${JUNQI_TITAN_WORKBENCH:-/home/zhouzhiyu/code/junqi/runs/workbench}"
PORT="${JUNQI_WORKBENCH_PORT:-8791}"
PYTHON="${JUNQI_TITAN_PYTHON:-/home/zhouzhiyu/venvs/atdc-gpu-20261105/bin/python}"
# 构建工具目录提供 cmake 和 pybind11。
TOOLS="${JUNQI_TITAN_TOOLS:-/home/zhouzhiyu/code/junqi/.junqi-tools}"
CMAKE="$TOOLS/cmake/data/bin/cmake"

cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
revision="$(git rev-parse HEAD)"
if ! git diff --quiet HEAD; then
  echo "注意：未提交的改动不会同步，远端使用 $revision" >&2
fi

# 源码按提交整体替换，原生扩展在固定目录增量构建。
ssh "$HOST" "mkdir -p '$REMOTE' && rm -rf '$REMOTE/source' && mkdir '$REMOTE/source'"
git archive HEAD | ssh "$HOST" "tar -x -C '$REMOTE/source'"
ssh "$HOST" "cd '$REMOTE' && echo $revision > revision.txt \
  && PYTHONPATH='$TOOLS' '$CMAKE' -S source -B build -DCMAKE_BUILD_TYPE=Release -DJUNQI_PYTHON=ON \
     -DJUNQI_BENCHMARK=OFF -DBUILD_TESTING=OFF -DPython_EXECUTABLE='$PYTHON' > build.log 2>&1 \
  && '$CMAKE' --build build -j 8 >> build.log 2>&1" || {
  echo "远端构建失败，见 $HOST:$REMOTE/build.log" >&2
  exit 1
}

# 先比利用率，再比已用显存。
gpu="$(ssh "$HOST" "nvidia-smi --query-gpu=utilization.gpu,memory.used,index \
  --format=csv,noheader,nounits | sort -t, -k1,1n -k2,2n | head -n 1 | cut -d, -f3 | tr -d ' '")"
echo "使用 $HOST 的 GPU $gpu，本机地址 http://127.0.0.1:$PORT" >&2

arguments=""
for argument in "$@"; do
  arguments+=" $(printf '%q' "$argument")"
done
# 分配终端后，本机断开连接会一并结束远端服务。
exec ssh -tt -o ExitOnForwardFailure=yes -L "$PORT:127.0.0.1:$PORT" "$HOST" \
  "cd '$REMOTE' && PYTHONPATH='$REMOTE/source/src:$REMOTE/source:$REMOTE/build' \
   PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu \
   exec '$PYTHON' -u -m utils.web --device cuda --port $PORT$arguments"
