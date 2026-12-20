# DeepJunqi

DeepJunqi 是一个军棋自博弈 AI 项目，支持双人暗棋和四人组队的四暗军棋。两种玩法都从布阵开始，玩家根据走子和交战逐步推断暗子的身份。项目用 C++ 实现裁判，以 Python 组织策略、训练和评估，参考 Ataraxos 的方法分别建模布阵与行棋，并用对局结果训练策略。[Ataraxos 论文](https://www.nature.com/articles/s41586-026-11036-y)

**双暗军棋**使用 12 行 5 列的棋盘，红黑双方各布置 25 枚棋子，轮流行动。玩家知道己方棋子的身份，通过走子和战果推断敌方暗子。夺旗或使对方无棋可走即胜。原生裁判默认在同一局面第三次出现、连续 200 手无交战或全局达到 1000 手时判和，每手指一方行动一次。[双暗规则与接口](docs/two-dark-rules.md)

**四暗军棋**由四人参赛，对面两席为队友。开局时各席只知道自己的布阵，之后可以利用公开战果和司令阵亡后的亮旗信息判断局势。军旗被夺或无棋可走的席位退场，只剩一队在场时该队获胜，两队同时退场判和。连续 71 手走子未发生碰撞时判和，跳过和投降不计入静默步数。[四暗规则](docs/four-dark-rules.md) · [JJ 四国军棋](https://www.jj.cn/news/320/20110927135600018503.shtml)

![四暗军棋界面](docs/assets/four-dark-ui.png)
![双暗军棋界面](docs/assets/two-dark-ui.png)

## 战力

### 双暗

下图展示双暗 v12 正式训练的 Elo 随训练更新数的变化。阴影表示逐点近似 95% 区间。

![双暗 v12 战力图](docs/assets/two-dark-elo.png)

共列出 309 个快照，第 16,750 次更新排名第一（1,653.0 Elo）。[双暗完整战力表（CSV）](docs/assets/two-dark-elo.csv)

### 四暗

下图展示**四暗行棋**模型的 Elo 随累计训练代数的变化。阴影表示各模型 Elo 的 95% 置信区间。

![四暗战力图](docs/assets/four-dark-elo.png)

2026-12-08 的联赛共 357 个模型、1,016,736 盘。以第 396 代为 1,500 Elo，第 9,016 代排名第一（2,207.5）。[四暗完整战力表（CSV）](docs/assets/four-dark-elo.csv) · [补赛布局胜率（CSV）](docs/assets/layout-rates.csv)

另一次联赛以强启发式为 1,500 Elo，162 个选手共打 156,492 盘，覆盖第 396 至 15,444 代。第 14,812 代排名第一（2,268.5 Elo，得分率 76.4%）。两轮基准不同，分数不能直接相比。

## 项目架构

箭头从调用方指向它使用的实现。两种玩法共用 Python 入口，各自保留棋盘、战斗和终局规则。

```mermaid
flowchart TD
  api["junqi/__init__.py · 四暗 Game / Batch<br/>judge.py · 玩法选择、阵型及 CUDA 批量裁判"]
  subgraph cpu["原生 CPU 裁判 · src/native/engine"]
    four["four_dark/ · junqi_four_dark<br/>bindings.cpp Python 绑定 · board.cpp 棋盘 · engine.cpp 走子、战斗与终局<br/>observation.cpp 观测 · batch.cpp 批量环境"]
    two["two_dark/ · junqi_two_dark<br/>bindings.cpp Python 绑定 · board / state 棋盘与状态 · environment 回合与终局<br/>move_generator / combat_resolver 移动与战斗<br/>draw_rules.hpp · CPU/CUDA 共用的和棋规则<br/>setup_generator / setup_validator 布阵 · observation 观测"]
  end
  subgraph gpu["CUDA 批量裁判 · src/native/cuda"]
    gfour["four_dark/ · 四席组队"]
    gtwo["two_dark/ · 红黑对弈"]
    shared["board.cuh 棋盘结构 · legal.cuh 合法走法<br/>rollout.cuh 观测与批量推进"]
    gfour & gtwo --> shared
  end
  api -->|four-dark-v1| four
  api -->|two-dark-v1| two
  api -->|CudaBatch| gfour & gtwo
```

每个 CUDA 玩法目录内，`topology.cpp` 从本玩法的 CPU 棋盘导出拓扑，`device.cuh` 定义状态布局，`step.cuh` 结算回合，`rollout.cu` 提供初始化和批量调用入口。四暗训练可选 CPU 裁判或 CUDA 整局采样，双暗训练用 CUDA 裁判分段采样。

```mermaid
flowchart TD
  subgraph tools["展示、数据与实验工具 · utils"]
    elo["elo.py · 联赛、续赛与评分"]
    ui["web.py / assets/web_ui/ · 双暗与四暗共用工作台<br/>web_session.py · 双暗与四暗的对局、实战录入和分析；replay.py · 四暗离线棋谱"]
    data["import_layouts.py / import_replays.py · 阵型与棋谱导入"]
    positions["build_positions.py · 四暗自博弈起点库"]
    ops["monitor.py / adaptive_eval.py · 快照评测与对手更新<br/>evaluation/ · 双暗评测与诊断<br/>two_dark_page/ · 训练曲线"]
  end
  subgraph core["策略、对局与训练 · src/junqi"]
    arena["arena.py · 对局与换边评估"]
    search["search.py · 四暗推理时搜索<br/>搜索相容世界 · 搜索行棋决策"]
    joint["joint_train.py · 双暗联合训练"]
    belief["belief_train.py · 信念训练：双暗逐子身份预测，四暗自回归阵型预测"]
    rewards["rewards.py · 双暗与四暗的终局收益、和棋罚分及四暗长度扣分"]
    move["move_train.py · 行棋训练与 CPU / CUDA 自博弈采样"]
    setup["setup_train.py · 布阵训练"]
    agent["agent.py · 策略装配、输入适配与权重推理"]
    nets["networks.py · 行棋、布阵与信念网络"]
    heur["heuristics.py · 四暗策略与双暗教师"]
    ckpt["checkpoint.py · 训练数据读写与断点"]
    judge["judge.py / 原生接口 · 局面、合法动作与推进"]
    joint --> move & setup & rewards
    move & setup --> rewards
    belief --> arena & search & agent & nets & judge
    move & setup & arena --> agent
    arena --> search
    search --> agent & judge & move
    setup --> arena
    agent --> nets & heur & ckpt & judge
    move & arena --> judge
  end
  elo --> arena
  positions --> data & ckpt
  data --> judge & ckpt
  ui --> data
  ui --> agent & judge
  ops --> arena
```

`CMakeLists.txt` 和 `pyproject.toml` 构建原生扩展和 Python 包，`utils/build_cuda.sh` 构建 CUDA 裁判。`tests/` 验证规则、权重、训练和工具，`utils/benchmarks/` 测量采样性能。

## 快速开始

### 安装与玩法选择

在项目根目录使用 Python 3.10 或以上版本和支持 C++20 的编译器安装项目。

```sh
python -m pip install -e ".[train]"
```

两种玩法共用 `junqi.move_train`、`junqi.setup_train` 和 `junqi.arena`。命令行通过 `--ruleset` 选择玩法，Python API 使用同名关键字。默认值是 `four-dark-v1`。

```python
from junqi import judge
from junqi.networks import AtaraxosMoveNet

for ruleset in ("two-dark-v1", "four-dark-v1"):
  layouts = judge.random_layouts(seed=7, ruleset=ruleset)
  model = AtaraxosMoveNet(ruleset=ruleset)
  print(ruleset, layouts.shape, model.cell_ids.numel())
```

双暗生成两席阵型和 60 格行棋网络，四暗生成四席阵型和 129 格行棋网络。推理时选择权重所属的玩法。

### 开发与测试

安装开发依赖后，可运行功能测试和格式检查。

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src utils tests
python -m ruff format --check src utils tests
```

原生引擎也可独立构建和测试。

```sh
cmake -S . -B build-native
cmake --build build-native --config Release
ctest --test-dir build-native -C Release --output-on-failure
```

只编译一种 CPU 裁判时，在构建命令末尾加 `--target junqi_two_dark` 或 `--target junqi_four_dark`。通过 pip 安装项目时，两套同名 Python 原生扩展会一并构建。

## 双暗军棋

### 可视化

```sh
python -m utils.web
```

打开“双暗军棋”，在左侧“设置”为红黑双方分别选择真人、强启发式、随机策略或已添加的模型，然后开始实战。可拖动棋子、切换视角或回看走子。同步外部对局时选择“手动录入”。[本机工作台](http://127.0.0.1:8765) · [手动对弈说明](docs/workbench.md#双暗手动录入)

### 训练：行棋

行棋策略从本席可见的局面选择走法，通过自博弈学习。开局默认使用裁判生成的随机合法阵型，也可用 `--layout-library` 指定阵型库。以下示例使用一张 GPU 和支持 NCCL 的 PyTorch，采集两个片段后更新行棋网络。构建 CUDA 裁判前，按设备设置 `CUDA_ARCH`。[双暗构建与训练环境](docs/two-dark-training.md)

```sh
bash utils/build_cuda.sh --ruleset two-dark-v1
python -m torch.distributed.run --standalone --nproc-per-node=1 -m junqi.move_train --ruleset two-dark-v1 --output-dir runs/two-dark --updates 2
```

也可先用 `junqi.move_train --ruleset two-dark-v1 imitate` 模仿启发式教师，再转入自博弈。[教师模仿与热启动](docs/two-dark-training.md#教师模仿与热启动)

### 训练：布阵与联合训练

单独训练布阵时，固定行棋策略，让布阵网络根据对局结果学习如何摆放 25 枚棋子。以下命令读取上一步的行棋权重，保存布阵权重和可供后续对局抽样的阵型库。

```sh
python -m junqi.setup_train --ruleset two-dark-v1 --move-checkpoint runs/two-dark/latest.pt --output runs/two-dark/setup.pt --layout-bank runs/two-dark/layouts.npz --updates 1
```

要同时学习布阵和行棋，可用 `junqi.joint_train`。两套策略共用同一批对局，新局从当前布阵策略生成的阵型池中取阵。联合训练默认禁止同一棋子在两格间往返时的第四手，连续 100 手无交战判和。和棋时双方都承担基础罚分，终局剩子越多，附加罚分越高。[联合训练与续训](docs/two-dark-training.md#联合训练)

```sh
python -m junqi.joint_train --output-dir runs/two-dark-joint --envs 32 --updates 3
```

### 训练：信念

信念模型估计每枚存活敌子属于各个棋种的概率。固定已有行棋策略生成自博弈棋谱，以开局布阵中的真实身份作标签。模型从行动方可见的棋面和走子历史学习，在裁判给出的候选棋种中预测身份。只有仍有多个候选的敌子参与训练和验证。

```sh
python -m junqi.belief_train --ruleset two-dark-v1 --checkpoint runs/two-dark-joint/latest.pt --output runs/two-dark-joint/belief.pt
```

示例使用联合训练权重中的布阵策略生成开局。如果使用单独训练的行棋权重，则加上 `--layout-library runs/two-dark/layouts.npz` 指定阵型来源。验证按整局划分，对照候选棋种等概率猜测的基线，报告负对数似然和身份识别准确率。[信念训练说明](docs/two-dark-training.md#固定局面诊断和信念训练)

### 对战评估

```sh
python -m junqi.arena --ruleset two-dark-v1 --checkpoint runs/two-dark/latest.pt --games 64
```

模型分别执红、执黑与随机对手各跑 64 局。添加 `--reference-checkpoint 路径` 可同时评估冻结对手，`--layout-library` 可固定评测阵型。

## 四暗军棋

### 可视化

```sh
python -m utils.web
```

打开“四暗军棋”，在左侧“设置”点“添加模型”可一次载入多份本地权重，为四席分别选择真人、内置策略或模型，点击“开始对局”。[本机工作台](http://127.0.0.1:8765) · [工作台与复盘](docs/workbench.md)

用北南队的强启发式与东西队的随机策略对弈，生成棋谱并导出可逐手回看的 HTML。

```sh
python -m junqi.arena --ruleset four-dark-v1 play --north-south strong --east-west random --output runs/demo/game.json
python -m utils.replay runs/demo/game.json -o runs/demo/game.html
```

网页的「手动录入」支持指定自己的席位、阵型、先手和行棋方向，按实战结果逐手记录与悔棋。[工作台说明](docs/workbench.md)

也可以直接打开仓库的示范棋谱，或用相同命令将其导出为 HTML。[示范棋谱](utils/assets/replays/ai-vs-random.json)

### 训练：行棋

先以 CPU 上的小规模图网络完成一次 PPO 更新，再从断点续训。`--envs` 指定并行对局数，四暗的 `--updates` 指定本次新增的更新数。

```sh
python -m junqi.move_train --ruleset four-dark-v1 --output-dir runs/demo/train --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
python -m junqi.move_train --ruleset four-dark-v1 --output-dir runs/demo/train --resume runs/demo/train/latest.pt --updates 1
```

`metrics.jsonl` 记录训练指标，`latest.pt` 保存模型、优化器和随机状态。要使用 Ataraxos 行棋网络，选择 `--architecture ataraxos`。新建 Ataraxos 训练默认读取 64 手历史和各棋子的累计击败数。GPU 推理和 CUDA 裁判可以分别启用，配置见[四暗训练](docs/four-dark-training.md)。

```sh
python -m junqi.move_train --ruleset four-dark-v1 --architecture ataraxos --output-dir runs/ataraxos --device cuda --envs 16 --updates 8
```

启用 [CUDA 裁判](docs/four-dark-training.md#cuda-裁判与多卡训练)后可从真人棋谱中途接管。用 `python -m utils.build_positions --source data/replays/train --output runs/positions.npz` 建库，训练时通过 `--replay-start-library runs/positions.npz` 指定起点库。`--replay-start-fraction` 控制接管对局的比例，默认为 0。裁判重放接管前的棋步，PPO 只采集接管后的决策。

### 训练：布阵

固定行棋权重后，可通过换边对局训练布阵策略。默认使用 Transformer，`--architecture tabular` 可选择表格策略。后续行棋训练通过 `--setup-policy` 读取布阵权重或阵型池。

```sh
python -m junqi.setup_train --ruleset four-dark-v1 --output runs/setup.pt --checkpoint runs/demo/train/latest.pt --pairs 4 --iterations 1
```

### 训练：信念

四暗信念网络根据本席观测和行棋历史，逐枚预测其余三席的初始阵型，包括身份未知的阵亡子。训练通过 `--replay-share` 指定真人复盘帧的占比，其余帧来自固定策略的自博弈。`--warm-start-encoder` 从行棋网络初始化编码器，`--initial` 载入整套信念权重。详见[信念网络接口](docs/four-dark-python-api.md#信念网络)。

```sh
python -m junqi.belief_train --ruleset four-dark-v1 --checkpoint runs/ataraxos/latest.pt --output runs/ataraxos/belief.pt --warm-start-encoder --device cuda --rounds 8 --games 64
python -m junqi.belief_train --ruleset four-dark-v1 --checkpoint runs/ataraxos/latest.pt --output runs/ataraxos/belief.pt --replays data/replays --replay-reader jgs --replay-share .75 --validation-replays data/replays-holdout --warm-start-encoder --device cuda
```

使用行棋权重时，可用 `--alex-jepa residual` 开启 [Alex_JEPA](docs/four-dark-alex-jepa.md)，其他目标见[训练接口](docs/four-dark-python-api.md#alex_jepa)。`--best-output` 按验证 NLL 选优，部署前还要核对自由采样和换边赛果。见[信念实验记录](docs/four-dark-belief.md)。

### 对战评估

```sh
python -m junqi.arena --ruleset four-dark-v1 --candidate runs/demo/train/latest.pt --opponent random --device cpu --pairs 4 --seed 42 --diagnostics
```

四对换边共八局，报告胜、和、负及配对置信区间。`--diagnostics` 补充静默和棋局数与最长静默段的中位数。候选和对手均可使用权重路径或内置策略名。

### 推理时搜索

- **搜索相容世界**。固定本席布阵，根据公开走法、交战结果和各席棋种库存，为其余三席的暗子采样可能的身份。默认按规则约束采样，传入 `--belief` 时，由信念网络逐枚采样，缺额再由规则采样补充。裁判用**每份阵型重放棋谱**，只保留逐手公开事件和本席当前观测都吻合的世界。
- **搜索行棋决策**。落子前，让行棋网络提出的候选走法在同一批相容世界中分别试走，随后各席根据自己的观测续走。模拟到终局时按实际赛果计分，到深度上限时用价值头估分。搜索汇总每个候选的平均得分，结合原策略概率和走法先验选择落子。

```sh
python -m junqi.search --checkpoint runs/ataraxos/latest.pt --belief runs/ataraxos/belief.pt --device cuda
```

[搜索可配置参数](docs/four-dark-python-api.md#搜索可配置参数)

## Elo

将同一玩法的行棋权重作为列表传给 `utils.elo`。每对模型在同一开局交换席位，胜计 1 分、和计 0.5 分。首个模型固定为 1500 分，其余分数由全场赛果拟合。默认每组打八对，共十六盘。

```sh
python -m utils.elo --ruleset four-dark-v1 --models runs/demo/a.pt runs/demo/b.pt --output runs/elo-four
python -m utils.elo --ruleset two-dark-v1 --models runs/two-dark/a.pt runs/two-dark/b.pt --output runs/elo-two
```

四暗默认在 CPU 上运行，`--device cuda` 可启用 GPU 推理。双暗使用已构建的 CUDA 裁判，优先读取 EMA 权重，缺省时读取普通行棋权重。两种玩法均可用 `--pairs` 调整换边对数，`--setup` 在四暗指定布阵策略或阵型池，在双暗指定 `.npz` 阵型库。中断后用原命令加 `--resume` 接续，排名见输出目录下的 `ratings.md` 和 `ratings.json`。[评测方法](docs/elo.md)

## 启发式策略

四暗的六种策略均根据本席可见信息选招，可用于对弈、评估或模仿学习。

| 策略 | 设计 |
| --- | --- |
| `random` | 在给定合法动作中等概率采样。 |
| `greedy` | 以进攻推进和预期交换收益为主，轻度惩罚折返。 |
| `tactical` | 在交换收益上加入行营保护、邻近敌子威胁和对家支援。 |
| `strategic` | 向仍有效的敌方大本营推进，结合交换收益、落点压力、对家支援与折返惩罚。 |
| `railguard` | 在 `strategic` 上检查铁路射线上的首个阻挡子，估计腾空出发点后暴露的回击风险。 |
| **`strong`** | 按战果分支评估交换，结合回吃、保旗、目标路径与重复局面惩罚。 |

```sh
python -m junqi.arena --ruleset four-dark-v1 --candidate strong --opponent railguard --pairs 8 --seed 42
python -m junqi.move_train --ruleset four-dark-v1 --output-dir runs/strong-teacher --teacher strong --imitation-updates 1 --opponent strong --envs 4 --updates 2 --device cpu
```

双暗的启发式教师按敌子身份候选估计交换收益，并结合夺旗、护旗与行棋进展选招。它为双暗行棋提供模仿标签，也可作为固定评测对手。[双暗教师与训练](docs/two-dark-training.md#教师模仿与热启动)

## 模型权重

训练好的权重发布在 Hugging Face，仓库与本仓库互指：
**[jimzhouzzy2006/DeepJunqi](https://huggingface.co/jimzhouzzy2006/DeepJunqi)**。

| 文件 | 内容 | 参数量 |
| --- | --- | ---: |
| `junqi-policy-gen18118-obs256.pt` | 四暗行棋网络，累计第 18,118 代 | 14,764,419 |
| `junqi-belief-v4-best.pt` | 四暗信念网络，复盘占比 0.75 | 24,505,743 |
| `junqi-belief-v3-best.pt` | 早期四暗信念权重，可通过 `--belief` 指定 | 24,505,743 |

行棋参数量只计主网络，独立跳过策略头另计。另有第 11,916 代行棋权重与 v2-best 信念权重。发布权重为 FP32，不含优化器状态。行棋训练用 `--warm-start` 热启动，信念训练用 `--initial`。完整续训需要相应训练断点。

[工作台](docs/workbench.md#四暗搜索与分析)默认不加载信念网络。四暗搜索未传 `--belief` 时按规则采样，传入信念权重后由网络生成相容世界。

```sh
hf download jimzhouzzy2006/DeepJunqi junqi-policy-gen18118-obs256.pt --local-dir weights
python -m junqi.arena --ruleset four-dark-v1 \
  --candidate weights/junqi-policy-gen18118-obs256.pt --opponent greedy --pairs 8 --seed 42
```

行棋网络由本仓库的 `junqi.move_train` 自博弈训练，并叠加了一项权重约 0.0022 的人类复盘监督。
仓库提供 JGS 棋谱读取和中盘建库工具。原始复盘涉及昵称与私有布阵，语料与该批行棋训练使用的监督数据提供器未公开。见[三种真人数据用法](docs/four-dark-training.md#三种真人数据用法)。

代码按 Apache-2.0 发布，允许商用；Hugging Face 上的权重沿用该仓库既有的 CC BY-NC-SA 4.0，
**其中的 NC 不是附条件而是禁止商用**，SA 还要求由权重演绎出的模型同样以该许可发布。两份许可
不同，代码是 Apache-2.0 并不使权重可以商用。要商用得另外取得授权，可在本仓库开 issue 询问。

## 相关文档

| 范围 | 文档 | 内容 |
| --- | --- | --- |
| 通用 | [代码哲学与开发约定](docs/PHILOSOPHY.md) | 职责边界、兼容性与验证 |
| 通用 | [工作台与复盘](docs/workbench.md) | 实战、手动录入、模型分析与棋谱导出 |
| 通用 | [Elo 评测方法](docs/elo.md) | 换边赛程、评分基准、置信区间与结果复核 |
| 双暗 | [规则与接口](docs/two-dark-rules.md) | 判和条件、观测与坐标 |
| 双暗 | [训练与评测](docs/two-dark-training.md) | 联合训练、教师模仿、布阵、信念与续训 |
| 双暗 | [战力表（CSV）](docs/assets/two-dark-elo.csv) | v12 各快照的 Elo、名次与赛果 |
| 四暗 | [规则](docs/four-dark-rules.md) | 棋盘、战斗、信息披露与终局 |
| 四暗 | [Python API](docs/four-dark-python-api.md) | 观测、动作、裁判、搜索与信念接口 |
| 四暗 | [行棋与布阵训练](docs/four-dark-training.md) | 网络、PPO、奖励、真人数据与多卡采样 |
| 四暗 | [Alex_JEPA](docs/four-dark-alex-jepa.md) | 跨视角表征、损失与诊断 |
| 四暗 | [信念实验](docs/four-dark-belief.md) | 训练对照、自由采样与换边评测 |
| 四暗 | [搜索实验](docs/four-dark-search.md) | 世界采样、推演预算与选招对照 |
| 四暗 | [战力表（CSV）](docs/assets/four-dark-elo.csv) | obs64 与 obs256 各快照的 Elo、名次与赛果 |
| 四暗 | [训练沿革](docs/four-dark-training-history.md) | Titan 与 EIT 历史配置、赛果和裁判验收 |
