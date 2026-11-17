# DeepJunqi

## 概览

DeepJunqi 是面向四暗四国军棋的自博弈 AI，用 C++20 实现四暗裁判和批量环境，通过 Python 训练布阵与行棋策略，并提供模型评估、网页对弈和确定性复盘。四个席位各自读取本席观测，对家组队，共享终局回报。

行棋与布阵 Transformer 参考 [Ataraxos](https://www.nature.com/articles/s41586-026-11036-y)。项目同时保留轻量图网络、表格布阵策略、人类阵型池，以及五种启发式对手。训练支持 PPO、模仿学习、分布式采样和断点恢复。

## 项目架构

运行源码放在 `src/`，构建、测速和运维工具放在 `utils/`，测试放在 `tests/`。Python 模块按功能组织，共用推理、断点和基础数据操作。

下图列出各文件的职责及模块间的主要调用方向。Python 文件均位于 `src/junqi/`。

```mermaid
flowchart TB
  subgraph native["src/native：原生环境"]
    board["board.hpp / board.cpp<br/>格点、道路、铁路与旋转"]
    engine["engine.hpp / engine.cpp<br/>布阵、走子、战斗、身份约束和终局"]
    observation["observation.hpp / observation.cpp<br/>本席可见信息与 canonical 编码"]
    batch["batch.hpp / batch.cpp<br/>批量推进、重置与独立分支"]
    bindings["bindings/python.cpp<br/>pybind11 与 NumPy 数据转换"]
    device["cuda/device.cuh<br/>GPU 棋盘、状态与历史布局"]
    legal["cuda/legal.cuh / step.cuh<br/>GPU 合法动作与状态转移"]
    rollout["cuda/rollout.cu / topology.cpp<br/>CUDA 内核、C 接口与拓扑导出"]
    engine --> board
    observation --> engine
    batch --> engine
    bindings --> observation & batch
    legal --> device
    rollout --> legal & board
  end

  subgraph python["src/junqi：策略与应用"]
    api["__init__.py<br/>Game、Batch、常量与枚举"]
    judge["judge.py<br/>裁判快照、阵型、重放与分支"]
    cuda["cuda_rollout.py<br/>CudaBatch、stream 与设备缓冲"]
    graphnet["policy.py<br/>图网络、网络工厂与张量采样"]
    move["ataraxos_move.py<br/>行棋 Transformer 与胜和负价值头"]
    setup["ataraxos_setup.py<br/>布阵 Transformer 与增量采样"]
    tabular["setup_policy.py<br/>表格布阵、镜像几何与统一加载"]
    human["human_layouts.py<br/>JQL 导入、镜像分组切分与阵型池"]
    heuristic["heuristics.py<br/>random、greedy、tactical、strategic、railguard"]
    inference["inference.py<br/>模型加载、观测适配、温度与动作选择"]
    checkpoint["checkpoint.py<br/>权重、Adam、随机状态与快照协议"]
    common["utils.py<br/>稀疏动作、观测行选择与原子文件写入"]
    training["training.py<br/>行棋采样、回报、PPO、模仿、DDP 与计时"]
    setup_training["setup_training.py<br/>神经网络和表格布阵训练"]
    play["play.py<br/>单局、批量对弈与棋谱生成"]
    evaluation["evaluation.py<br/>配对评估、布阵分配与统计诊断"]
    replay["replay.py<br/>棋谱校验、元数据和逐帧 HTML 导出"]
    web["web.py<br/>HTTP、对局会话、例题与模型分析"]
    assets["assets/replay_viewer.html<br/>离线回放模板<br/>assets/web_ui/index.html / style.css / app.js<br/>在线页面、样式和棋盘交互"]

    api & judge --> bindings
    cuda --> rollout
    graphnet --> move
    inference --> graphnet & heuristic & checkpoint
    setup --> tabular & checkpoint
    human --> tabular
    training --> graphnet & inference & tabular & checkpoint
    setup_training --> setup & tabular & play & checkpoint
    evaluation --> play & inference
    play --> inference & judge
    replay --> judge & assets
    web --> inference & tabular & replay & assets
    graphnet & training & play & checkpoint --> common
  end

  subgraph tools["utils：项目工具"]
    monitor["monitor.py<br/>定期评测、报告与快照保留"]
    titan["titan/human_eval.sh<br/>固定对手面板、里程碑复验与互斥锁"]
    benchmark["benchmarks/benchmark.cpp<br/>CPU 推进、观测与分支测速<br/>benchmarks/benchmark_cuda_rollout.py<br/>相同动作下的 CPU/GPU 与模型采样测速"]
    build["build_cuda.sh<br/>构建 CUDA 共享库"]
    titan --> monitor
    monitor --> evaluation & checkpoint
    benchmark --> batch & cuda & training
    build --> rollout
  end

  configuration["CMakeLists.txt / pyproject.toml<br/>原生构建、Python 包、可选训练依赖与资源安装"]
  validation["tests/<br/>规则、信息隔离、网络契约、完整恢复、评估和网页<br/>tests/cuda/check_rollout.py：CPU/CUDA 一致性"]
  configuration --> native
  validation -.-> native & python & tools
```

## 快速开始

使用 Python 3.10 或以上及支持 C++20 的编译器，在项目根目录安装：

```sh
python -m pip install -e ".[train]"
```

**1. 打开对弈与分析页面。**

```sh
python -m junqi.web
```

浏览器打开 [本机工作台](http://127.0.0.1:8765)。载入权重时添加 `--model 当前模型=runs/demo/train/latest.pt`，可重复传入多个模型。页面支持人机对弈、模型互弈、四席视角、候选走法和局面复盘。

**2. 生成并回放一盘棋。**

```sh
python -m junqi.play --north-south tactical --east-west random --output runs/demo/game.json
python -m junqi.replay runs/demo/game.json -o runs/demo/game.html
```

用浏览器打开生成的 HTML，可逐步查看棋盘、交战和亮旗过程。仓库中的 [示例棋谱](examples/replays/ai-vs-random.json) 也可直接导出。

## 训练与评估

先用轻量网络完成一轮采样和 PPO 更新，再与随机策略进行换边评估：

```sh
python -m junqi.training --output-dir runs/demo/train --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
python -m junqi.evaluation --candidate runs/demo/train/latest.pt --opponent random --device cpu --pairs 4 --seed 42
```

`latest.pt` 包含模型、优化器和随机状态。继续训练时读取该断点：

```sh
python -m junqi.training --output-dir runs/demo/train --resume runs/demo/train/latest.pt --updates 1
```

使用 Ataraxos 行棋网络时选择 `--architecture ataraxos`，训练设备由 `--device` 指定：

```sh
python -m junqi.training --architecture ataraxos --output-dir runs/ataraxos --device cuda --envs 16 --updates 8
```

布阵训练使用冻结的行棋策略。默认训练 Transformer，`--architecture tabular` 选择表格策略；行棋训练通过 `--setup-policy` 读取布阵权重或阵型池：

```sh
python -m junqi.setup_training --output runs/setup.pt --checkpoint runs/demo/train/latest.pt --pairs 4 --iterations 1
```

评估以一对换边对局为单位，记录胜、和、负及配对置信区间。`--diagnostics` 同时输出静默和棋与无交战折返统计。

## 开发与文档

```sh
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -p "test_*.py"
python -m ruff check src utils tests
python -m ruff format --check src utils tests
```

原生引擎可独立构建和验证：

```sh
cmake -S . -B build-native
cmake --build build-native --config Release
ctest --test-dir build-native -C Release --output-on-failure
```

| 文档 | 内容 |
| --- | --- |
| [规则](docs/rules.md) | `four-dark-v1` 棋盘、布阵、战斗、可见信息与终局约定 |
| [Python 接口](docs/python-api.md) | 观测形状、动作编码、批量操作和裁判接口 |
| [工作台与复盘](docs/workbench.md) | 模型加载、候选走法、视角、例题和静默和棋观测 |
| [基础设施记录](docs/milestones.md) | 规则参考实现、功能验收与 CPU 性能基线 |
| [Titan 基础训练](docs/titan-training.md) | 环境、短跑和断点恢复 |
| [四卡基础策略](docs/titan-four-gpu.md) | 图网络、自博弈、布阵与推理实验 |
| [Ataraxos 训练](docs/titan-ataraxos.md) | Transformer、人类阵型、持续训练和评测交接 |
| [CUDA 采样原型](docs/cuda-rollout.md) | 构建、CPU 裁判一致性验证与测速 |
