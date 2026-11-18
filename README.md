# DeepJunqi

## 概览

DeepJunqi 是面向四暗四国军棋的自博弈 AI，用 C++20 实现四暗裁判和批量环境，通过 Python 训练布阵与行棋策略，并提供模型评估、网页对弈和确定性复盘。四个席位各自读取本席观测，对家组队，共享终局回报。

行棋与布阵 Transformer 参考 [Ataraxos](https://www.nature.com/articles/s41586-026-11036-y)。项目同时保留轻量图网络、表格布阵策略、人类阵型池，以及六种启发式对手。`strong` 使用公开局面的战果分支与回吃风险评估，可直接对弈、评测或充当训练教师。训练支持 PPO、模仿学习、分布式采样和断点恢复。

## 项目架构

`src/native/` 负责规则与环境，`src/junqi/` 用 9 个文件组织网络、策略、训练和评估。网页、回放、阵型导入、CUDA 原型与运维工具放在 `utils/`，测试放在 `tests/`。

下图列出各文件的职责及主要调用方向。核心不依赖工具模块，网络定义集中在一个文件中。

```mermaid
flowchart TB
  subgraph native["src/native：原生环境"]
    board["board.hpp / board.cpp<br/>格点、道路、铁路射线与旋转"]
    engine["engine.hpp / engine.cpp<br/>布阵、走子、战斗、身份约束和终局"]
    observation["observation.hpp / observation.cpp<br/>本席可见信息、身份概率与静默历史位置<br/>canonical 编码与公共局面资料"]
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
    agent["agent.py<br/>策略工厂、输入适配、权重推理与分析<br/>布阵采样与人类阵型池"]
    heuristic["heuristics.py<br/>random、greedy、tactical、strategic、railguard<br/>strong：战果分支、回吃、保旗与路径评分<br/>统一历史需求、动作评分与推理规则"]
    checkpoint["checkpoint.py<br/>权重、Adam、随机状态与断点恢复<br/>快照协议、原子文件和 JSON 写入"]
    move_train["move_train.py<br/>行棋采样、回报、PPO、模仿、DDP 与计时"]
    setup_train["setup_train.py<br/>神经网络和表格布阵训练"]
    arena["arena.py<br/>单局与批量对弈、棋谱生成<br/>配对换边、置信区间与折返诊断"]

    api & judge --> bindings
    networks --> api
    agent --> networks & heuristic & checkpoint
    heuristic --> api
    move_train --> agent & checkpoint
    setup_train --> networks & agent & arena & checkpoint
    arena --> agent & judge & checkpoint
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
    monitor --> arena & agent & checkpoint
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

浏览器打开 [本机工作台](http://127.0.0.1:8765)，可直接选择“强启发式”或随机策略。载入权重时添加 `--model 当前模型=runs/demo/train/latest.pt`，可重复传入多个模型。页面支持人机对弈、模型互弈、四席视角、候选走法和局面复盘。

**2. 生成并回放一盘棋。**

```sh
python -m junqi.arena play --north-south strong --east-west random --output runs/demo/game.json
python -m utils.replay runs/demo/game.json -o runs/demo/game.html
```

用浏览器打开生成的 HTML，可逐步查看棋盘、交战和亮旗过程。仓库中的 [示例棋谱](examples/replays/ai-vs-random.json) 也可直接导出。

### 开发验证

开发时安装检查工具，运行测试和格式检查：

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

## 训练与评估

先用轻量网络完成一轮采样和 PPO 更新，再与随机策略进行换边评估：

```sh
python -m junqi.move_train --output-dir runs/demo/train --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
python -m junqi.arena --candidate runs/demo/train/latest.pt --opponent random --device cpu --pairs 4 --seed 42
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

启发式对手可直接用名称评测，也可用作模仿教师与 PPO 对手：

```sh
python -m junqi.arena --candidate strong --opponent railguard --pairs 8 --seed 42
python -m junqi.move_train --output-dir runs/strong-teacher --teacher strong --imitation-updates 1 --opponent strong --envs 4 --updates 2 --device cpu
```

## 启发式算法设计

所有启发式策略统一在 `src/junqi/heuristics.py` 中评分和选招，仅接收当前行棋席位的观测与合法动作。并列最佳动作由调用方随机数决定，空行返回 `NO_ACTION`。

| 策略 | 设计 |
| --- | --- |
| `random` | 在给定合法动作中等概率采样。 |
| `greedy` | 以进攻推进和预期交换收益为主，轻度惩罚折返。 |
| `tactical` | 在交换收益上加入行营保护、邻近敌子威胁和对家支援。 |
| `strategic` | 向仍有效的敌方大本营推进，结合交换收益、落点压力、对家支援与折返惩罚。 |
| `railguard` | 在 `strategic` 上检查铁路射线上的首个阻挡子，估计腾空出发点后暴露的回击风险。 |
| `strong` | 按进攻方存活、防守方存活、同归于尽和吃旗分支评分；结合条件身份后验、回吃、两步逼旗应对、五步目标路径和重复局面惩罚。 |

局面信息与决策分开组织。原生 `observation` 层通过 `position_info` 整理可见棋子、身份候选概率和连续静默历史位置；概率使用每席库存上界和军旗数量约束。`position_moves` 与 `combat_outcomes` 提供原生移动和战斗规则查询。Python 策略消费这些资料，在局面副本上计算评分；棋子价值、风险系数、目标选择和重复惩罚均由策略定义。 六种策略共用拓扑缓存、交换收益计算和折返惩罚；各自的价值权重与风险模型保留在策略内部。训练、评估和网页通过 `agent.py` 的统一接口调用策略。

`strong` 会先对同一个回吃或保旗动作的候选身份求期望，再选择应对动作。对家的私有等级保留为未知分布；同队只剩一席时提高保旗优先级。炸弹炸旗也淘汰该席，只有夺取敌队最后一面旗才直接视为必胜动作。策略保留 32 步公开历史，持续身份候选集独立于该窗口，教师与学习网络可以使用不同长度的历史。

## 相关文档

| 文档 | 内容 |
| --- | --- |
| [代码哲学与开发约定](docs/PHILOSOPHY.md) | 目录组织、职责分离、去冗、兼容性与 Agent 开发原则 |
| [规则](docs/rules.md) | `four-dark-v1` 棋盘、布阵、战斗、可见信息与终局约定 |
| [Python 接口](docs/python-api.md) | 观测形状、动作编码、批量操作和裁判接口 |
| [工作台与复盘](docs/workbench.md) | 模型加载、候选走法、视角、例题和静默和棋观测 |
| [基础设施记录](docs/milestones.md) | 规则参考实现、功能验收与 CPU 性能基线 |
| [Titan 基础训练](docs/titan-training.md) | 环境、短跑和断点恢复 |
| [四卡基础策略](docs/titan-four-gpu.md) | 图网络、自博弈、布阵与推理实验 |
| [Ataraxos 训练](docs/titan-ataraxos.md) | Transformer、人类阵型、持续训练和评测交接 |
| [CUDA 采样原型](docs/cuda-rollout.md) | 构建、CPU 裁判一致性验证与测速 |
