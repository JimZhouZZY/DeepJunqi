# DeepJunqi

## 概览

DeepJunqi 是面向四暗四国军棋的自博弈 AI，用 C++20 实现四暗裁判和批量环境，通过 Python 训练布阵与行棋策略，并提供模型评估、网页对弈和确定性复盘。四个席位各自读取本席观测，对家组队，共享终局回报。

行棋与布阵 Transformer 参考 [Ataraxos](https://www.nature.com/articles/s41586-026-11036-y)。项目同时保留轻量图网络、表格布阵策略、人类阵型池，以及五种启发式对手。训练支持 PPO、模仿学习、分布式采样和断点恢复。

## 项目架构

`src/native/` 负责规则与环境，`src/junqi/` 用 9 个文件组织网络、策略、训练和评估。网页、回放、阵型导入、CUDA 原型与运维工具放在 `utils/`，测试放在 `tests/`。

下图列出各文件的职责及主要调用方向。核心不依赖工具模块，网络定义集中在一个文件中。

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

  subgraph python["src/junqi：9 个核心文件"]
    api["__init__.py<br/>Game、Batch、规则常量与枚举"]
    judge["judge.py<br/>裁判真值、阵型、重放与分支接口"]
    networks["networks.py<br/>PolicyValueNet、AtaraxosMoveNet、AtaraxosSetupNet<br/>网络层、前向计算与布阵增量解码"]
    agent["agent.py<br/>观测与动作打包、网络工厂、权重推理<br/>启发式适配、布阵采样与人类阵型池"]
    heuristic["heuristics.py<br/>random、greedy、tactical、strategic、railguard"]
    checkpoint["checkpoint.py<br/>权重、Adam、随机状态与断点恢复<br/>快照协议、原子文件和 JSON 写入"]
    move_train["move_train.py<br/>行棋采样、回报、PPO、模仿、DDP 与计时"]
    setup_train["setup_train.py<br/>神经网络和表格布阵训练"]
    evaluate["evaluate.py<br/>单局与批量对弈、棋谱生成<br/>配对换边、置信区间与折返诊断"]

    api & judge --> bindings
    networks --> api
    agent --> networks & heuristic & checkpoint
    move_train --> agent & checkpoint
    setup_train --> networks & agent & evaluate & checkpoint
    evaluate --> agent & judge & checkpoint
  end

  subgraph tools["utils：展示、数据与项目工具"]
    web["web.py<br/>HTTP、对局会话、候选分析和战术例题"]
    replay["replay.py<br/>棋谱校验、逐帧重建与独立 HTML 导出"]
    assets["assets/replay_viewer.html<br/>离线回放模板<br/>assets/web_ui/index.html / style.css / app.js<br/>在线页面、样式和棋盘交互"]
    layouts["import_layouts.py<br/>JQL 解码、类别筛选、去重与镜像分组切分"]
    cuda["cuda_rollout.py<br/>CudaBatch、stream 与借用设备缓冲"]
    monitor["monitor.py<br/>定期评测、报告与快照保留"]
    titan["titan/human_eval.sh<br/>固定对手面板、里程碑复验与互斥锁"]
    benchmark["benchmarks/benchmark.cpp<br/>CPU 推进、观测与分支测速<br/>benchmarks/benchmark_cuda_rollout.py<br/>CPU/GPU 与模型采样对照"]
    build["build_cuda.sh<br/>构建 CUDA 共享库"]

    web --> agent & judge & replay & assets
    replay --> judge & assets
    layouts --> agent & checkpoint
    cuda --> rollout
    titan --> monitor
    monitor --> evaluate & agent & checkpoint
    benchmark --> batch & cuda & agent & move_train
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
python -m utils.web
```

浏览器打开 [本机工作台](http://127.0.0.1:8765)。载入权重时添加 `--model 当前模型=runs/demo/train/latest.pt`，可重复传入多个模型。页面支持人机对弈、模型互弈、四席视角、候选走法和局面复盘。

**2. 生成并回放一盘棋。**

```sh
python -m junqi.evaluate play --north-south tactical --east-west random --output runs/demo/game.json
python -m utils.replay runs/demo/game.json -o runs/demo/game.html
```

用浏览器打开生成的 HTML，可逐步查看棋盘、交战和亮旗过程。仓库中的 [示例棋谱](examples/replays/ai-vs-random.json) 也可直接导出。

## 训练与评估

先用轻量网络完成一轮采样和 PPO 更新，再与随机策略进行换边评估：

```sh
python -m junqi.move_train --output-dir runs/demo/train --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
python -m junqi.evaluate --candidate runs/demo/train/latest.pt --opponent random --device cpu --pairs 4 --seed 42
```

`latest.pt` 包含模型、优化器和随机状态。继续训练时读取该断点：

```sh
python -m junqi.move_train --output-dir runs/demo/train --resume runs/demo/train/latest.pt --updates 1
```

使用 Ataraxos 行棋网络时选择 `--architecture ataraxos`，训练设备由 `--device` 指定：

```sh
python -m junqi.move_train --architecture ataraxos --output-dir runs/ataraxos --device cuda --envs 16 --updates 8
```

布阵训练使用冻结的行棋策略。默认训练 Transformer，`--architecture tabular` 选择表格策略；行棋训练通过 `--setup-policy` 读取布阵权重或阵型池：

```sh
python -m junqi.setup_train --output runs/setup.pt --checkpoint runs/demo/train/latest.pt --pairs 4 --iterations 1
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
