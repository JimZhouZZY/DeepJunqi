# DeepJunqi

DeepJunqi 是面向四暗四国军棋的自博弈 AI。四席对家组队，各自只知道本席棋种，通过走子、交战和亮旗推断其他棋子的身份。规则对标 [JJ 四国军棋](https://www.jj.cn/news/320/20110927135600018503.shtml)：军旗被夺或无棋可走的席位退场，一队全部退场即负，连续 70 步无碰撞判和。

训练参考 [Ataraxos](https://www.nature.com/articles/s41586-026-11036-y) 的布阵与行棋建模思路，将两类策略分开学习，并以队伍的终局胜负作为训练反馈。项目提供启发式教师模仿学习、PPO 自博弈训练和换边评估。

仓库同时提供 `two-dark-v1` 双人暗棋裁判、CUDA 批量环境和布阵与行棋联合自博弈，见 [双人暗棋](docs/two-dark.md)。

项目以 C++ 实现裁判和批量环境，以 Python 组织网络、策略与训练，并提供网页对弈和棋谱复盘。源码、工具、测试和文档按职责组织，便于独立开发与验证。

## 项目架构

```mermaid
flowchart TB
  subgraph native["src/native：原生环境"]
    board["board.hpp / board.cpp<br/>格点、道路、铁路射线与旋转"]
    engine["engine.hpp / engine.cpp<br/>布阵、走子、战斗与身份约束<br/>终局、席位淘汰原因与非法动作诊断"]
    observation["observation.hpp / observation.cpp<br/>本席可见信息、身份概率与静默历史位置<br/>canonical 编码与公共局面资料"]
    batch["batch.hpp / batch.cpp<br/>批量推进、重置与独立分支"]
    bindings["bindings/python.cpp<br/>pybind11 与 NumPy 数据转换"]
    device["cuda/device.cuh<br/>GPU 棋盘、状态与历史布局"]
    legal["cuda/legal.cuh / step.cuh<br/>GPU 合法动作与状态转移"]
    rollout["cuda/rollout.cu / topology.cpp<br/>CUDA 内核、C 接口与拓扑导出"]
    two_engine["two_dark/ · _junqi_two<br/>60 格双人规则、席位观测与合法动作"]
    two_device["cuda_two/<br/>双人设备端拓扑、观测与批量推进"]
    two_device --> two_engine
    engine --> board
    observation --> engine
    batch --> engine
    bindings --> observation & batch
    legal --> device
    rollout --> legal & board
  end

  subgraph python["src/junqi：核心模块"]
    api["__init__.py<br/>Game、Batch、规则常量与枚举"]
    judge["judge.py<br/>裁判真值、阵型、重放与分支接口"]
    networks["networks.py<br/>PolicyValueNet、AtaraxosMoveNet、AtaraxosSetupNet<br/>网络层、前向计算与布阵增量解码"]
    agent["agent.py<br/>策略工厂、输入适配、权重推理与分析<br/>布阵采样与人类阵型池"]
    heuristic["heuristics.py<br/>random、greedy、tactical、strategic、railguard<br/>strong：战果分支、回吃、保旗与路径评分<br/>统一历史需求、动作评分与推理规则"]
    checkpoint["checkpoint.py<br/>权重、Adam、随机状态与断点恢复<br/>快照协议、原子文件和 JSON 写入"]
    move_train["move_train.py<br/>行棋采样、回报、PPO、模仿、DDP 与计时"]
    setup_train["setup_train.py<br/>神经网络和表格布阵训练"]
    arena["arena.py<br/>单局与批量对弈、棋谱生成<br/>配对换边、置信区间与折返诊断"]
    two_dark["two_dark.py / two_dark_networks.py<br/>双人环境入口、紧凑布阵与行棋网络"]
    two_train["two_dark_train / two_dark_warmstart / two_dark_teacher<br/>固定布阵 PPO、教师模仿与评分"]
    two_setup["two_dark_setup.py<br/>双人布阵采样与损失"]

    api & judge --> bindings
    networks --> api
    agent --> networks & heuristic & checkpoint
    heuristic --> api
    move_train --> agent & checkpoint
    setup_train --> networks & agent & arena & checkpoint
    two_dark --> two_engine
    two_train --> two_dark & two_cuda
    two_setup --> networks
    arena --> agent & judge & checkpoint
  end

  subgraph tools["utils：展示、数据与项目工具"]
    two_cuda["cuda_two_rollout.py<br/>双人 CUDA 批量接口"]
    two_cuda --> two_device
    web["web.py<br/>HTTP、对局会话、候选分析和战术例题"]
    replay["replay.py<br/>棋谱校验、逐帧重建与独立 HTML 导出"]
    assets["assets/replay_viewer.html / assets/replays/<br/>离线回放模板与示范棋谱<br/>assets/web_ui/index.html / style.css / app.js<br/>在线页面、样式和棋盘交互"]
    layouts["import_layouts.py<br/>JQL 解码、类别筛选、去重与镜像分组切分"]
    cuda["cuda_rollout.py<br/>CudaBatch、stream 与借用设备缓冲"]
    monitor["monitor.py<br/>定期评测、报告与快照保留"]
    elo["elo.py<br/>模型列表单循环与 Elo 拟合<br/>配对换边、逐场保存与断点续赛"]
    titan["titan/human_eval.sh<br/>固定对手面板、里程碑复验与互斥锁"]
    benchmark["benchmarks/benchmark.cpp<br/>CPU 推进、观测与分支测速<br/>benchmarks/benchmark_cuda_rollout.py<br/>CPU/GPU 与模型采样对照"]
    build["build_cuda.sh<br/>构建 CUDA 共享库"]

    web --> agent & judge & replay & assets
    replay --> judge & assets
    layouts --> agent & checkpoint
    cuda --> rollout
    titan --> monitor
    monitor --> arena & agent & checkpoint
    elo --> arena & agent & checkpoint
    benchmark --> batch & cuda & agent & move_train
    build --> rollout
  end

  two_tools["tools/<br/>双人联合训练、独立评测、看板与手动对弈"]
  two_tools --> two_train & two_setup & two_dark
  configuration["CMakeLists.txt / pyproject.toml<br/>原生构建、Python 包、可选训练依赖与资源安装"]
  validation["tests/<br/>规则、信息隔离、网络契约、完整恢复、评估和网页<br/>tests/cuda/check_rollout.py：CPU/CUDA 一致性"]
  configuration --> native
  validation -.-> native & python & tools
```

## 运行

以下命令均在项目根目录执行。

### 安装

使用 Python 3.10 或以上版本及支持 C++20 的编译器，安装项目和训练依赖：

```sh
python -m pip install -e ".[train]"
```

### 网页对弈

启动工作台：

```sh
python -m utils.web
```

浏览器打开 [本机工作台](http://127.0.0.1:8765)。可直接使用内置的“强启发式”或随机策略，选择人机对弈或模型互弈，切换席位视角并查看候选走法。

完成下方训练示例后，可以载入生成的行棋权重：

```sh
python -m utils.web --model "当前模型=runs/demo/train/latest.pt"
```

多个模型可重复添加 `--model 名称=路径`；`--layouts` 可指定布阵权重或人类阵型池。页面操作和局面例题见 [工作台与复盘](docs/workbench.md)。

双人暗棋可双击 `tools/open_human_adapter.cmd`，手动录入走法和战果。载入双人模型后，页面可显示候选动作及其概率。

### 生成棋谱与复盘

让北南队的强启发式与东西队的随机策略对局，并导出 HTML：

```sh
python -m junqi.arena play --north-south strong --east-west random --output runs/demo/game.json
python -m utils.replay runs/demo/game.json -o runs/demo/game.html
```

JSON 保存开局阵型和完整走子记录；用浏览器打开 HTML，即可逐步查看走子、交战、亮旗和各席视角。

也可以直接导出仓库自带的 [示范棋谱](utils/assets/replays/ai-vs-random.json)：

```sh
python -m utils.replay utils/assets/replays/ai-vs-random.json -o runs/demo/example.html
```

### 开发验证

安装开发依赖，运行功能测试和格式检查：

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src utils tests
python -m ruff format --check src utils tests
```

原生引擎也可独立构建和测试：

```sh
cmake -S . -B build-native
cmake --build build-native --config Release
ctest --test-dir build-native -C Release --output-on-failure
```

## 训练

### 行棋训练

先用 CPU 上的小规模图网络完成一次自博弈采样与 PPO 更新：

```sh
python -m junqi.move_train --output-dir runs/demo/train --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
```

`--envs` 指定并行对局数，`--updates` 指定本次新增的训练更新次数。输出目录中的 `metrics.jsonl` 记录训练指标，`latest.pt` 保存模型、优化器和随机状态；继续训练时读取该断点：

```sh
python -m junqi.move_train --output-dir runs/demo/train --resume runs/demo/train/latest.pt --updates 1
```

使用 Ataraxos 行棋网络时选择 `--architecture ataraxos`，通过 `--device` 指定训练设备：

```sh
python -m junqi.move_train --architecture ataraxos --output-dir runs/ataraxos --device cuda --envs 16 --updates 8
```

### 布阵训练

固定行棋策略，通过对局结果更新布阵策略。默认使用 Transformer，`--architecture tabular` 可切换为表格策略：

```sh
python -m junqi.setup_train --output runs/setup.pt --checkpoint runs/demo/train/latest.pt --pairs 4 --iterations 1
```

行棋训练通过 `--setup-policy` 读取布阵权重或阵型池；网页通过 `--layouts` 使用同一份文件。

### 换边评估

将训练权重与随机策略进行配对换边评估：

```sh
python -m junqi.arena --candidate runs/demo/train/latest.pt --opponent random --device cpu --pairs 4 --seed 42 --diagnostics
```

`--pairs 4` 表示四对、共八盘对局。结果包含胜、和、负及配对置信区间；`--diagnostics` 补充静默和棋与折返统计。`--candidate` 和 `--opponent` 均可填写权重路径或内置策略名称。

## PS：启发式策略

六种策略均根据当前行棋席位的可见信息选择合法动作，可用于直接对弈、评估或作为训练教师。

| 策略 | 设计 |
| --- | --- |
| `random` | 在给定合法动作中等概率采样。 |
| `greedy` | 以进攻推进和预期交换收益为主，轻度惩罚折返。 |
| `tactical` | 在交换收益上加入行营保护、邻近敌子威胁和对家支援。 |
| `strategic` | 向仍有效的敌方大本营推进，结合交换收益、落点压力、对家支援与折返惩罚。 |
| `railguard` | 在 `strategic` 上检查铁路射线上的首个阻挡子，估计腾空出发点后暴露的回击风险。 |
| `strong` | 按战果分支评估交换，结合回吃、保旗、目标路径与重复局面惩罚。 |

例如，评估强启发式与铁路防守策略，或先模仿强启发式再进入 PPO 训练：

```sh
python -m junqi.arena --candidate strong --opponent railguard --pairs 8 --seed 42
python -m junqi.move_train --output-dir runs/strong-teacher --teacher strong --imitation-updates 1 --opponent strong --envs 4 --updates 2 --device cpu
```

## Elo

输入模型权重列表，所有模型互相进行配对换边对战：

```sh
python -m utils.elo --models runs/demo/a.pt runs/demo/b.pt runs/demo/c.pt --output runs/demo/elo
```

列表首个模型固定为 1500 分，其余分数根据整批胜、和、负统一拟合。默认每组对战 8 对、共 16 盘，`--pairs` 可调整对数。结果为本联赛中的相对 Elo。

`--device cuda` 使用 GPU，支持时自动采用 BF16，默认以 4 个进程并行对战；CPU 默认使用 1 个进程。`--parallel` 可调整并发数，`--setup` 可指定共用阵型池。每组赛果立即保存，中断后用原命令加 `--resume` 续赛，最终输出 `ratings.json` 和 `ratings.md`。

## 相关文档

| 文档 | 内容 |
| --- | --- |
| [代码哲学与开发约定](docs/PHILOSOPHY.md) | 目录组织、职责分离、去冗、兼容性与 Agent 开发原则 |
| [规则](docs/rules.md) | `four-dark-v1` 棋盘、布阵、战斗、可见信息与终局约定 |
| [Python 接口](docs/python-api.md) | 观测、动作、批量操作、终局原因与非法动作诊断 |
| [工作台与复盘](docs/workbench.md) | 模型加载、候选走法、视角、例题和静默和棋观测 |
| [基础设施记录](docs/milestones.md) | 规则参考实现、功能验收与 CPU 性能基线 |
| [Titan 基础训练](docs/titan-training.md) | 环境、短跑和断点恢复 |
| [四卡基础策略](docs/titan-four-gpu.md) | 图网络、自博弈、布阵与推理实验 |
| [Ataraxos 训练](docs/titan-ataraxos.md) | Transformer、人类阵型、持续训练和评测交接 |
| [双人暗棋](docs/two-dark.md) | 双人规则、观测、训练接口与引擎解耦规划 |
| [双人分支交接](docs/two-dark-release-audit.md) | 构建、验证、评测与文件来源 |
| [双人教师预训练](docs/two-dark-warmstart.md) | 固定布局实验的模仿及热启动命令 |
| [双人手动对弈](docs/human-adapter.md) | 布阵、战果录入、模型建议与复盘 |
| [Elo 评测方法](docs/elo.md) | 四暗联赛的评分基准、拟合与复核 |
| [CUDA 采样原型](docs/cuda-rollout.md) | 构建、CPU 裁判一致性验证与测速 |
