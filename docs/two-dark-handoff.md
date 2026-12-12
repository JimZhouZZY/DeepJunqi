# 双暗军棋训练与交接

## 构建和验证

以下训练命令使用 Linux 或 WSL、带 CUDA 的 PyTorch 和相应的 CUDA 工具链。构建共享库前按目标设备设置 `CUDA_ARCH`。多卡训练进程使用 NCCL。

```sh
python -m pip install -e '.[dev]'
bash utils/build_cuda.sh --ruleset two-dark-v1
cmake -S . -B build-check -DJUNQI_PYTHON=ON
cmake --build build-check --config Release --parallel
ctest --test-dir build-check -C Release --output-on-failure
python -m pytest -q tests/test_two_dark_training_rules.py tests/test_two_dark_segment_terminal.py tests/test_two_dark_setup.py
```

## 联合训练

`junqi.joint_train` 从同一批自博弈中学习行棋和布阵。行棋以相邻两个片段估算回报，后一个片段提供后继状态。已结束的对局在下一片段开始时独立重开，从按最新布阵策略生成的池中取阵。布阵回放保存阵型和对应的终局结果。

```sh
python -m junqi.joint_train --output-dir runs/two-dark-smoke --envs 32 --updates 3
python -m torch.distributed.run --standalone --nproc-per-node="$JUNQI_GPU_COUNT" \
  -m junqi.joint_train --output-dir runs/two-dark --envs 4096 --updates 1000 \
  --milestone-updates 50 --checkpoint-every 10 --retain-every 500
```

`--envs` 是每张卡并行采样的棋局数。多卡运行前请设置该任务获分配的 `CUDA_VISIBLE_DEVICES` 与 `JUNQI_GPU_COUNT`，并从适合实际显存容量的批量开始。

| 参数 | 默认值 | 定义 |
| --- | ---: | --- |
| `--repetition-rule` | `two-square` | 从合法动作中去掉同一棋子在两格间往返时的第四手。另可选 `threefold` 或 `off`。 |
| `--no-combat-limit` | 100 | 连续多少手没有发生战斗时判和。0 表示关闭。 |
| `--max-plies` | 1000 | 每局单方落子总数上限。一手指红方或黑方一次落子。 |
| `--draw-penalty` | 0.02 | 和局的固定成本。 |
| `--draw-material-beta` | 0.2 | 按终局剩余棋子数施加和局成本的系数。 |

和局给双方相同的策略奖励 `-draw_penalty - draw_material_beta × N / 50`，其中 `N` 是两方终局剩余棋子数，50 是开局总数。这个标量进入行棋和布阵的优势估计。价值头仍预测胜、和、负三个类别。评测沿用胜局 1 分、和局 0.5 分、败局 0 分。`metrics.jsonl` 记录决胜局数、各类和局数和平均和局奖励。

常规恢复使用 `--resume runs/two-dark/latest.pt`，自动沿用训练参数并校验进程数。可用 `--resume-override-config` 显式更换训练参数或进程数，网络尺寸沿用快照。新断点逐进程保存布阵回放与 NumPy、PyTorch 随机状态，完整恢复也加载优化器，进行中的对局与阵型池重新生成。旧断点如只保存主进程回放，恢复时各进程沿用该份回放。`--warm-start` 载入权重并从 update 1 建立新运行。评测快照位于 `evaluation-schedule/`，可以用于热启动。按 `--retain-every N` 归档的完整断点位于 `retained/`，评测清理只处理评测目录内的快照。启用剩余棋子惩罚时，恢复早期布阵回放会跳过缺少棋子数的历史和局标签。

## 坐标兼容

新建模型标记 `board-xy-v1`。已知用全零坐标训练的无标签权重，续训或热启动用 `--source-coordinate-format legacy-zero-v1` 声明来源。默认沿用来源编码，旧棋力推理只在该模型输入端代入全零坐标。要将旧模型迁移到真实坐标继续训练，加 `--migrate-legacy-coordinates`，它会把旧坐标的常数项并入线性层偏置，并清零坐标列对应的 Adam 动量。未指定格式的无标签快照沿用上游的真实坐标约定。工作台上传权重时可选择“旧版全零坐标”，本地实战可在开局前选择重复走子规则。只加载可信来源的权重。

## 固定基准评测和看板

```sh
python -m utils.evaluation.eval_watch --run-dir runs/two-dark \
  --reference-checkpoint "$REFERENCE_PT" --own-layouts --games 512 --batch-games 128
python -m utils.evaluation.two_dark_dashboard --run-dir runs/two-dark \
  --output runs/two-dark/dashboard.html
```

首次评测将参考权重固定在 `evaluation-schedule/fixed-reference.pt`。候选与基准分别用自己的布阵策略采样，每组成对交换红黑席位，评测优先用 EMA 权重。参考缺少布阵权重时，可用 `--reference-layout-library` 提供明确的阵型库。共用阵型评测沿用 `--layout-library`，省略 `--own-layouts`。无标签的全零基准需传 `--reference-coordinate-format legacy-zero-v1`。

`--include-random` 可打开额外监控，随机对手的实胜率达到 99% 后停止该项目的评测。固定基准得分用于排名。每次评测保存换边两场的胜、和、负，并写入 `summary.jsonl`。用 `--once` 补完当前已保存的里程碑后退出。评测进程也应只看见分配给它的 GPU。看板从 update 1 起显示本地日志，生成的 HTML 可双击打开。`--watch-seconds 30` 可定时重写该文件。

## 固定局面诊断和信念训练

```sh
python -m utils.evaluation.probe_two_dark capture \
  --checkpoint "$REFERENCE_PT" --bank runs/two-dark/probe.pt
python -m utils.evaluation.probe_two_dark measure \
  --checkpoint runs/two-dark/latest.pt --bank runs/two-dark/probe.pt
python -m junqi.belief_train --ruleset two-dark-v1 --checkpoint runs/two-dark/latest.pt \
  --output runs/two-dark/belief.pt
```

探针复用一组带优势和价值目标的固定局面，报告参考策略相对于当前策略的 KL 散度、策略熵，以及策略损失和价值损失各自的梯度范数。把测量输出逐行写入 `fixed-training-probes.jsonl` 即可在看板显示。信念模型从行动方观测预测存活暗子的身份，使用裁判维护的候选集合约束预测，按整局切分训练和验证。训练输出含负对数似然、候选集合均匀分布基线和识别准确率。

## 提交范围

双暗原生裁判沿用已合入主分支的实现，其中包含此前从 Alphazero 工程移植的代码。运行日志、数据、checkpoint、SSH 配置与机器专用调度由各运行环境管理。
