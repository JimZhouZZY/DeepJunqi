# Junqi

面向四暗四国军棋研究的 C++20 裁判引擎和 Python 批量环境。它支持合法布阵、确定性复盘、逐席观测、稳定动作编号和供裁判侧模拟使用的独立分支。

- [规则及信息可见性](docs/rules.md)
- [里程碑和验收记录](docs/milestones.md)
- [Python 接口](python/README.md)
- [Titan 训练与配对评测](docs/titan-training.md)
- [Titan 四卡基础策略](docs/titan-four-gpu.md)
- [Ataraxos 规格的军棋训练](docs/titan-ataraxos.md)

## 本地构建和测试

需要 CMake 3.20 或以上、支持 C++20 的编译器，以及启用 Python 接口时所需的 Python、NumPy 和 pybind11。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy pybind11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DJUNQI_PYTHON=ON -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

原生构建可以省略 Python 相关选项。已经打开 Python 的构建目录可用 `-DJUNQI_PYTHON=OFF` 关闭。

## 批量自博弈

```sh
PYTHONPATH=python:build .venv/bin/python - <<'PY'
import junqi
import numpy as np

rng = np.random.default_rng(7)
batch = junqi.Batch(16, seed=42)
while True:
    obs = batch.observe(canonical=True)
    ids, offsets = batch.legal_actions(canonical=True)
    actions = np.full(len(batch), junqi.NO_ACTION, dtype=np.int32)
    for i in range(len(batch)):
        if offsets[i] < offsets[i + 1]:
            actions[i] = rng.choice(ids[offsets[i]:offsets[i + 1]])
    if np.all(actions == junqi.NO_ACTION):
        print("每局步数", obs["global"][:, 2])
        print("胜方", batch.observe()["global"][:, 5])
        break
    batch.step(actions, canonical=True)
PY
```

策略应只接收正在行动的席位的观测和合法动作数组。裁判侧使用 `junqi.judge` 保存全信息棋谱、重放和建立分支。棋谱包含私有阵型，应与对局期间可见的事件分开管理。

## 浏览器复盘

将裁判棋谱导出为单个 HTML 文件，然后用浏览器打开。页面提供单步、连续播放、进度跳转、裁判视角和四个席位的可见视角。示例使用 Titan 冻结的行棋模型对阵均匀随机合法走法的实际对局，双方均为合法随机布阵。

```sh
PYTHONPATH=python:build .venv/bin/python -m junqi.replay \
  examples/replays/ai-vs-random.json -o build/ai-vs-random.html
```

自己的棋谱可用同一命令导出。输入是 `junqi.judge.record(game)` 或 `record_at(batch, index)` 的 JSON 形式，将其中的 NumPy 数组用 `.tolist()` 转成列表即可。可选的 `metadata` 字段支持标题、队名、起始步和关键步注释。导出的 HTML 包含裁判掌握的完整棋谱，四暗视角用于复盘展示。

## 性能基准

```sh
./build/junqi_benchmark 768
```

默认测量 32、256 和 1,024 个环境。可在轮数后指定单个批大小。输出包含每秒走子、校验和及进程峰值内存。
