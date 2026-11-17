# DeepJunqi

DeepJunqi 是四暗四国军棋的强化学习研究项目。C++20 裁判与 Python 批量环境提供合法布阵、逐席观测、稳定的动作编号和确定性复盘。仓库包含 PPO 自对弈、固定对手的换边配对评测、网页对弈和局面分析。

- [规则及信息可见性](docs/rules.md)
- [里程碑和验收记录](docs/milestones.md)
- [Python 接口](python/README.md)
- [Titan 训练与配对评测](docs/titan-training.md)
- [Titan 四卡基础策略](docs/titan-four-gpu.md)
- [Ataraxos 规格的军棋训练](docs/titan-ataraxos.md)
- [CUDA 采样原型与 CPU 裁判校验](cuda/README.md)

## 本地构建和测试

需要 CMake 3.20 或以上、支持 C++20 的编译器，以及启用 Python 接口时所需的 Python、NumPy 和 pybind11。以下命令使用 Python 3.12。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy pybind11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DJUNQI_PYTHON=ON -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

原生构建可以省略 Python 相关选项。已经打开 Python 的构建目录可用 `-DJUNQI_PYTHON=OFF` 关闭。

训练、检查点推理和完整的 Python 测试需要 PyTorch。

```sh
.venv/bin/python -m pip install torch
PYTHONPATH=python:build .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
```

训练权重和阵型池在各自的本地运行目录中管理。仓库自带可复盘的示例棋谱。

## 训练与评测

以下命令在 CPU 上从随机合法布阵开始，运行一次小规模 PPO 更新，再将检查点与随机策略进行换边评测。

```sh
PYTHONPATH=python:build .venv/bin/python -m junqi.training \
  --output-dir runs/demo --device cpu --envs 4 --updates 1 --greedy-fraction 0 --seed 7
PYTHONPATH=python:build .venv/bin/python -m junqi.evaluation \
  --candidate runs/demo/latest.pt --opponent random --device cpu --pairs 4 --seed 42
```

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

## 网页对弈与分析

构建 Python 接口后，从仓库根目录启动分析棋盘，再打开 [对弈与分析](http://127.0.0.1:8765)。该命令可以直接使用随机策略。

```sh
PYTHONPATH=python:build .venv/bin/python -m junqi.web
```

已有训练权重时，可在安装 PyTorch 后传入 `--model '当前模型=/path/to/checkpoint.pt'`。`--model 名称=路径` 可以重复传入，用于对比不同检查点。`--layouts` 可指定本地阵型池或布阵检查点，默认使用随机合法阵型。网页服务默认使用本机 CPU 推理。

人机模式中，玩家接管一个席位，其余三席由配置的模型控制。选中自己的棋子后，可从高亮落点中选择走法。轮到自己时，也可以打开候选列表并点击一条走法直接落子。观战模式支持模型互弈、单步、暂停、调速和回看。观战和回看时可以跟随行棋方、切换四席各自的四暗视角，或查看公开信息及全部在盘棋子的身份。北、东、南、西棋子分别为橙、蓝、紫、绿，队伍用两席的色点标记。模型分析对应当步行棋的席位，点击观战候选项可以固定预览。两种模式都可以勾选「在棋盘显示候选走法」，默认显示概率最高的四条，滑块可调至 1–10 条，按当前可用走法数显示。箭头采用行棋方的颜色，以模型给出的实际概率 p（0–1）计算不透明度 0.36 + 0.64 × p^0.45 和线宽，使用跨局面一致的色标。整数概率显示在候选列表中。铁路走法沿可通行的铁路绘制。引擎记录走法的起点和终点，工兵有多条合法路线时画其中一条最短路线。人机对弈时仅显示自己回合的候选走法。

候选概率在全部合法走法上归一化，面板列出前十。最高概率模式显示模型在温度 1 下的概率。Ataraxos 价值头显示当前行棋方所在队伍的胜、和、负估计，旧版行棋只提供标量估计。对局与回看进度保存在当前会话，重新加载页面会开新局。

「局面复盘」可选择策略例题和行棋模型，从关键回合打开棋谱。棋谱含四家开局布阵、首走席位和逐步历史。用走子记录回到开局或走到示范续谱，也可以随时跳回关键回合。切换棋盘视角只影响展示，模型按该步行棋方的四暗观测分析。展开「查看参考解答」可比较棋谱实走和参考走法各自的模型概率及名次。每个例题的参考走法用于展示或检验具体战术。

可重复传入 `--scenario` 加载 JSON 棋谱或棋谱数组。棋谱沿用 `junqi.judge.record` 格式。`metadata` 的 `id` 和 `title` 用于选择棋谱，`target_ply` 是关键着法之前已经走过的步数。`review_question`、`answer` 和 `expected_actions` 可附题目、解答及关键局面的合法走法编号。

在「新对局」中设置静默和棋观测指数 α。设置图的横轴为实际无交战步数，纵轴为模型观测步数，圆点标记实际 35 步的示例。行棋模型在出招和分析时使用 \(r'=1-(1-r)^\alpha\)，其中 \(r\) 是实际无交战步数除以 70。α 取 1–5，默认 1，表示读取真实步数。α = 2 时，实际 35 步无交战对应模型观测 52.5 步。主界面的「走子记录」显示当前所看局面的实际无交战步数和模型观测步数。裁判按连续 70 步无交战判和。 [DeepNash 补充材料](https://arxiv.org/pdf/2206.15378#page=46)

## 性能基准

```sh
./build/junqi_benchmark 768
```

默认测量 32、256 和 1,024 个环境。可在轮数后指定单个批大小。输出包含每秒走子、校验和及进程峰值内存。
