# 双暗训练与评测

| 目标 | 训练入口 | 布阵来源 |
| --- | --- | --- |
| 同时学习行棋和布阵 | `junqi.joint_train` | 当前布阵策略生成的阵型池 |
| 单独训练行棋 | `junqi.move_train --ruleset two-dark-v1` | 随机合法布阵或固定阵型库 |
| 单独训练布阵 | `junqi.setup_train --ruleset two-dark-v1` | 固定行棋网络，更新布阵网络 |
| 推断存活敌子身份 | `junqi.belief_train --ruleset two-dark-v1` | 冻结联合权重，或给行棋模型配阵型库 |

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

双暗 CPU 裁判包含早期从 Alphazero 工程移植的实现。GPU 采样通过 `junqi.judge.CudaBatch` 选择双暗裁判，历史环长 64 手。各入口的判和条件见[双暗规则](two-dark-rules.md)。以下命令在仓库根目录执行，按分配的卡数设置 `CUDA_VISIBLE_DEVICES` 和 `JUNQI_GPU_COUNT`。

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
| `--max-plies` | 1000 | 双方合计落子的上限。一手指红方或黑方一次落子。 |
| `--draw-penalty` | 0.02 | 和局的固定成本。 |
| `--draw-material-beta` | 0.2 | 按终局剩余棋子数施加和局成本的系数。 |

和局给双方相同的策略奖励 `-draw_penalty - draw_material_beta × N / 50`，其中 `N` 是两方终局剩余棋子数，50 是开局总数。这个标量进入行棋和布阵的优势估计。价值头仍预测胜、和、负三个类别。评测沿用胜局 1 分、和局 0.5 分、败局 0 分。`metrics.jsonl` 记录决胜局数、各类和局数和平均和局奖励。

常规恢复使用 `--resume runs/two-dark/latest.pt`，自动沿用训练参数并校验进程数。可用 `--resume-override-config` 显式更换训练参数或进程数，网络尺寸沿用快照。新断点逐进程保存布阵回放与 NumPy、PyTorch 随机状态，完整恢复也加载优化器，进行中的对局与阵型池重新生成。旧断点如只保存主进程回放，恢复时各进程沿用该份回放。`--warm-start` 载入权重并从 update 1 建立新运行。评测快照位于 `evaluation-schedule/`，可以用于热启动。按 `--retain-every N` 归档的完整断点位于 `retained/`，评测清理只处理评测目录内的快照。启用剩余棋子惩罚时，恢复早期布阵回放会跳过缺少棋子数的历史和局标签。

## 教师模仿与热启动

固定布阵 PPO 支持同席后继的分类 λ 回报、标量 GAE、优势筛选和 EMA。默认先验在合法动作间均匀，可切换为先均匀选可动棋子，再均匀选落点。以下流程可独立运行。示例用单进程启动，增加 `--nproc-per-node` 可扩展到多卡。

1. `junqi.move_train --ruleset two-dark-v1 imitate` 使用合法随机布局和双人启发式教师做模仿学习。
2. `utils/evaluation/build_layout_library.py` 生成带规则集和 SHA-256 的合法布局库。
3. `junqi.move_train --ruleset two-dark-v1` 加载教师预训练得到的行棋权重，重新开始 PPO 计数，在布局库上分段采样。

```sh
python -m junqi.move_train --ruleset two-dark-v1 imitate \
  --output-dir runs/two-dark-warmstart \
  --device cuda --updates 8 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 3 --lr 2e-4

python -m utils.evaluation.build_layout_library \
  --output runs/layout-bank-8192.npz --count 8192

python -m torch.distributed.run --standalone --nproc-per-node=1 \
  -m junqi.move_train --ruleset two-dark-v1 \
  --output-dir runs/two-dark-ppo-layoutbank \
  --warm-start runs/two-dark-warmstart/latest.pt \
  --layout-library runs/layout-bank-8192.npz \
  --updates 100 --envs 128 --max-plies 1000 \
  --history-limit 32 --width 128 --depth 2 --heads 4 \
  --minibatch 256 --epochs 2 --lr-ceil 1e-4 \
  --clip 0.2 --value-weight 0.5
```

布局库格式是 `[N, 2, 25] uint8`，其中每一行是已经通过 `two-dark-v1` 引擎验证的双方紧凑棋子布局。正式训练通过 `--layout-library` 均匀采样布局。省略该参数时仍然使用合法随机布局。

每个采样片段最多推进 `min(max_plies, 2 × train_every_per_player)` 个半回合，示例默认是 202。对已结束的轨迹使用终局结果，未结束的片段使用价值估计计算回报和优势。1000 半回合是整局上限。

## 单独训练布阵

使用已有行棋权重打完整对局。布阵网络按合法前缀选择棋种，产出的阵型库可交给后续行棋训练或评测使用。

```sh
python -m junqi.setup_train --ruleset two-dark-v1 --move-checkpoint runs/two-dark-ppo-layoutbank/latest.pt --output runs/setup.pt --layout-bank runs/layouts.npz --updates 1
```

## 坐标兼容

新建模型标记 `board-xy-v1`。已知用全零坐标训练的无标签权重，续训或热启动用 `--source-coordinate-format legacy-zero-v1` 声明来源。默认沿用来源编码，旧棋力推理只在该模型输入端代入全零坐标。要将旧模型迁移到真实坐标继续训练，加 `--migrate-legacy-coordinates`，它会把旧坐标的常数项并入线性层偏置，并清零坐标列对应的 Adam 动量。未指定格式的无标签快照沿用上游的真实坐标约定。工作台上传权重时可选择“旧版全零坐标”，本地实战可在开局前选择重复走子规则。只加载可信来源的权重。

## 换边评测

`python -m junqi.arena --ruleset two-dark-v1` 支持随机对手与冻结权重换边，使用 `heuristic` 子命令评估教师。评测可选择原始权重或 EMA。实战页面读取原始权重。示例见[双暗军棋](../README.md#双暗军棋)。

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

单独训练行棋的权重可用 `--layout-library runs/layouts.npz` 指定阵型来源。信念损失只统计仍有多种候选的存活敌子。
