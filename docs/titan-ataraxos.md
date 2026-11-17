# Ataraxos 规格的军棋训练

本路线以经典 Stratego 的 Ataraxos 为架构参照。军棋规则、合法动作和可见信息由 `four-dark-v1` 裁判提供。已有小模型用于冷启动和冻结评测。

| 模块 | 四暗军棋 | Ataraxos 经典 Stratego |
| --- | --- | --- |
| 行棋 | 14,592,003 参数，8 层预归一化 Transformer 编码器，宽度 384，8 头，FFN 1536 | 约 1,470 万参数，规格相同 |
| 布阵 | 12,638,224 参数，4 层预归一化因果 Transformer，宽度 512，8 头，FFN 2048 | 约 1,260 万参数，规格相同 |

行棋将 129 个格和一个胜和负值 token 作为输入，使用学习的绝对位置编码和源格、目标格的查询与键乘积。策略只对当前席位的合法走法评分。输入包含最近 32 个公开事件和随存活棋子移动的候选身份。候选身份按席位分别维护，由本席位棋子等级和公开事件推出。在复盘的第 314 步，南方观测仍保留目标可能是军长、司令或地雷，队友视角不共享该条私有证据。

布阵按 25 个合法位置顺序采样。引擎排除违反棋种数量和落子限制的选项，采样使用镜像对称。训练以冻结行棋模型打换边赛，使用前缀胜和负、条件熵与 PPO。行棋按同席位后续决策计算 λ 回报，优势用 0.5、胜和负目标用 0.8。PPO 默认保留绝对优势至少 0.01 且位于最高四分位的样本，约束策略偏离采样策略和合法走法先验。

本轮复用现有完整对局采样器。布阵和行棋通过交替冻结、更新来交换数据，行棋采用一轮 PPO 和适配短跑预算的线性退火。冷启动可用本项目已有策略做行为模仿。这一版实现了行棋、布阵与确定性的棋子身份约束。论文中的独立自回归信念网络、搜索和 EMA 尚待移植。[Ataraxos 补充材料 S2–S3](https://arxiv.org/html/2511.07312v2#S2)

## Titan 运行

沿用 [Titan 环境](titan-training.md#环境)。重新编译 C++ 引擎后，检查 Python 观测包含 `piece_support`。本轮使用 TITAN Xp 的 FP32。

```sh
cd ~/code/junqi
PYTHON="$HOME/venvs/atdc-gpu-20261105/bin/python"
export PYTHONPATH="$PWD/python:$PWD/build:$PWD/.junqi-tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
BASE=runs/titan-four-20261113/blueprint
RUN=runs/titan-ataraxos-20261113
REPRO=runs/titan-ataraxos-reproduction

CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.ataraxos_setup \
  --output "$REPRO/setup-main.pt" --checkpoint "$BASE/move.pt" --opponent "$BASE/move.pt" \
  --teacher-setup "$BASE/setup.json" --imitation-layouts 8192 --opponent-setup "$BASE/setup.json" \
  --device cuda --iterations 8 --pairs 96 --batch-size 96 --minibatch 128 --epochs 3 \
  --seed 2026111353 --checkpoint-every 4 --max-seconds 300

CUDA_VISIBLE_DEVICES=0,1,2,3 "$PYTHON" -m torch.distributed.run --standalone \
  --nproc-per-node=4 -m junqi.training --architecture ataraxos --device cuda --threads 1 \
  --output-dir "$REPRO/move-pilot" --envs 16 --minibatch 128 --updates 24 --max-seconds 480 \
  --checkpoint-every 4 --seed 2026111354 --teacher "$BASE/move.pt" --imitation-updates 8 \
  --opponent "$BASE/move.pt" --setup-policy "$REPRO/setup-main_0008.pt" --random-setup-fraction .25 \
  --damping .025 --damping-updates 24 --lr-decay-updates 24 --lr-end .00003
```

`--resume` 恢复同一配置和优化器状态，行棋应保留原来的四个进程。用更新后的冻结阵型或对手开下一轮时，布阵用 `--initial`，行棋用 `--warm-start`，写入新的目录。行棋检查点的 `latest.pt` 含优化器状态，可以恢复。评测和对弈均接受新旧行棋检查点和新旧布阵文件。

```sh
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.evaluation \
  --candidate "$RUN/move-pilot/checkpoint_0024.pt" --opponent "$BASE/move.pt" \
  --opponent railguard --device cuda --pairs 128 --batch-size 128 --seed 2026111397 \
  --diagnostics --output "$RUN/eval-move-final.json"
```

省略布阵参数时，双方均用引擎随机布阵。加入 `--candidate-setup` 和 `--opponent-setup` 可以测整套策略，也可以令双方使用同一个行棋检查点来单独测布阵。

## 首轮短跑

在 Titan 上，行棋主跑使用 4 张 TITAN Xp 和每卡 16 个环境。8 次模仿更新和 16 次 PPO 更新共 1,536 局、499,098 步。PPO 阶段吞吐中位数为 2,128 步/秒，显存实测约 3.4 GiB/卡。第 24 次更新的检查点已在四卡上恢复并完成第 25 次更新。

用种子 `2026111397` 各评 256 局换边赛，双方随机布阵。

| 候选 | 对手 | 胜 / 和 / 负 | 得分 |
| --- | --- | ---: | ---: |
| 模仿后 | 旧版行棋 | 66 / 2 / 188 | 26.2% |
| PPO 后 | 旧版行棋 | 100 / 16 / 140 | 42.2% |
| PPO 后 | 模仿后行棋 | 163 / 14 / 79 | 66.4% |
| PPO 后 | `railguard` | 120 / 105 / 31 | 67.4% |

布阵主跑模仿了 8,192 个阵型，再用冻结的旧行棋策略完成 8 次 PPO 更新，共 1,536 局。换边评测固定双方行棋均用旧模型。第 8 次更新的布阵对旧布阵得分 44.1%（216 / 20 / 276），对随机布阵得分 51.5%（255 / 17 / 240），每组 512 局。大型布阵模型仍需通过与更新后的行棋模型交替训练验证。

续跑从第 24 次更新热启动，四卡各 24 个环境，完成 40 次 PPO 更新、3,840 局、771,338 步，用时 385.7 秒（采样与优化合计）。续跑前后两阶段累计 5,376 局、1,270,436 步。用引擎随机布阵、同一批 256 局换边赛，续跑末尾对旧版行棋得分 68.9%（150 / 53 / 53），对 `railguard` 得分 65.0%（79 / 175 / 2），对首轮 PPO 检查点 256 局均因连续 70 步无交战判和。续跑训练中 2,813 局判和，占 73.3%。冻结检查点与日志保存于 `move-pilot/` 和 `move-continuation/`。

## 人类阵型下的行棋训练

后续行棋训练从用户提供的 QQ 军棋阵型库抽取开局，每席独立抽样。训练使用 `--setup-policy` 指向训练集 JSON，并令 `--random-setup-fraction 0`，所有席位均从阵型库采样。评测使用 `--shared-setup` 指向留出集 JSON，每对换边赛保留完全相同的四席阵型和先手。布阵 Transformer 已实现并验收，可在后续需要学习阵型时恢复使用。

压缩包中 11,146 份 `.jql` 通过合法性检查。首批选取标有「双明四暗专用」的 3,832 份，去除完全重复后保留 2,923 个有方向的阵型。左右镜像会交换上手侧和下手侧，因此原档中的两个方向各自保留，每席直接从原始方向均匀抽取。切分时用种子 `2026111398` 将互为镜像的两条记录放在同一侧，防止训练集与留出集互相泄漏。训练集有 2,624 个阵型，留出集有 299 个。不同组仍可能是同一阵型系列的变体。[JQL 字节格式](https://www.10100.com/article/146902045)

续跑结束后用这批留出阵型评测，每行 128 局换边赛，种子 `2026111399`。两个检查点此前均未使用该数据库训练。得分为胜局比例加半数和局比例。

| 对手 | 首轮 PPO 得分 | 续跑末尾胜 / 和 / 负 | 续跑末尾得分 |
| --- | ---: | ---: | ---: |
| 旧版行棋 | 50.8% | 70 / 34 / 24 | 68.0% |
| `railguard` | 59.0% | 31 / 95 / 2 | 61.3% |

在人类阵型评测中，续跑末尾对 `railguard` 的无交战折返率为 12.1%，首轮 PPO 检查点为 3.6%。对 `railguard` 的胜局由 47 局降为 31 局，失利减少主要伴随和棋增加。选下一轮起点时需把胜局、和局和折返率一起看。

```sh
HUMAN="$RUN/human-layouts"
"$PYTHON" -m junqi.human_layouts "$EXTRACTED_JQL_DIRECTORY" --archive "$SOURCE_ARCHIVE" \
  --train-output "$HUMAN/train.json" --holdout-output "$HUMAN/holdout.json" \
  --report "$HUMAN/import-report.json" --seed 2026111398

CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.evaluation \
  --candidate "$RUN/move-continuation/latest.pt" --opponent "$BASE/move.pt" \
  --shared-setup "$HUMAN/holdout.json" --device cuda --pairs 64 --batch-size 64 \
  --seed 2026111399 --diagnostics --output "$RUN/eval-human-recheck.json"
```

## 四卡持续训练与交接

2026-11-13 起，Titan 的 `junqi-human-train.service` 以用户服务运行。训练没有固定结束时间，进程异常退出后由服务从最新完整断点恢复。Titan 已为训练账号启用 lingering，服务可在 SSH 断开或正常重启后独立运行。运行目录为 `~/code/junqi/runs/titan-human-long-20261113/`。其中 `runtime/` 固定本次 Python 代码和引擎，`inputs/` 固定模型、阵型和校验值。启动和评测脚本以及服务配置保存在运行目录。

初始权重取 `move-pilot/checkpoint_0024.pt`。它在人类留出阵型上对 `railguard` 的无交战折返率低于续跑末尾检查点。每卡 24 局，PPO 小批量 128，单轮更新。每局四席独立抽取训练集原始方向阵型。前 6,360 次更新中，50% 对局使用旧模型作为冻结对手，其余为当前策略自博弈。学习率 `3e-5` 在 600 次更新内降至 `1e-5`。合法走法先验的 KL 系数 `0.025` 在 900 次更新内降至 `0.005`，采样策略 KL 系数为 `0.1`，熵系数为 `0.004`。

2026-11-14 上海时间 12:54，从完整断点切换为 100% 自博弈。自第 6,361 次更新起，每局四席都由当前模型控制，各自只用本席观测。恢复时延续模型、优化器、随机状态及累计更新编号，只将断点中的 `greedy_fraction` 改为 `0.0`。切换记录见 `trainer/self-play-transition.json`，原始完整断点保留在 `inputs/pre-selfplay-latest.pt`。切换前后使用相同的固定对手评测。训练日志中的整体和棋率对应各阶段的采样配比。

- `trainer/latest.pt` 每 8 次更新原子保存，包括模型、优化器和四个进程的随机状态。异常退出后，日志中超出断点的更新会在恢复时回滚。
- `trainer/checkpoint_*.pt` 每 32 次更新保存纯权重快照，可评测或热启动。每次成功评测后，评测器保留最近 12 份以及近 7 个上海自然日每天最新的一份，回收更旧的纯权重文件。评测结果及 `latest.pt` 不参与轮换。需要长期保留的快照可单独复制到运行目录的其他位置。
- `junqi-human-eval.timer` 每逢整点和半点触发评测服务。第 11072 次更新的快照是当前主对手，1504 延续历史对照。两者固定在 `inputs/reference-11072.pt` 和 `inputs/reference-1504.pt`，独立于训练快照轮换。每个对手跑 64 对（128 局），种子为 `2026111399`。每对从人类留出阵型池抽取四席原始方向的阵型，固定阵型与先手，只交换双方模型。报告记录胜和负、得分的配对 95% 区间、静默判和与候选模型的无交战折返。
- 日常评测在第 4 张卡上与训练并行，完整报告原子写入 `trainer/eval/panel-11072-1504/`。旧面板的结果保存在 `trainer/eval/panel-1504-continuation/`、`trainer/eval/panel-1504/` 和 `trainer/eval/` 根目录，可按共同对手对照。现行 `eval.sh` 的版本见 [Titan 评测脚本](../scripts/titan-human-eval.sh)。

```sh
ssh titan
RUN="$HOME/code/junqi/runs/titan-human-long-20261113"
systemctl --user status junqi-human-train.service junqi-human-eval.timer --no-pager
systemctl --user list-timers junqi-human-eval.timer --no-pager
tail -n 3 "$RUN/trainer/metrics.jsonl"
ls -lt "$RUN/trainer/eval/panel-11072-1504/"
journalctl --user -u junqi-human-train.service -u junqi-human-eval.service -n 30 --no-pager
```

选定里程碑快照后，手动调用同一个脚本，分别对 11072、1504、短跑末尾和首轮 PPO 各跑 256 对（512 局）。下例的 `SNAPSHOT` 是选定的纯权重文件路径。脚本默认生成新种子，也可在命令末尾传入显式种子。报告写入 `trainer/eval/milestone-11072-1504/seed-<种子>/`。里程碑复验与常规评测共用互斥锁，占用期间常规评测跳过该轮，定时器在下一轮继续。两者使用同一留出阵型池，种子更换会重新抽取开局和行棋。对短跑末尾重点复查静默和棋。

```sh
cd "$HOME/code/junqi/runs/titan-human-long-20261113"
bash eval.sh milestone "$SNAPSHOT"
```

需要人工维护时，在 `trainer/` 创建 `stop` 文件会让训练完成当轮并保存后退出。清除该文件再启动 `junqi-human-train.service` 即可从 `latest.pt` 接着跑。

### 2026-11-16 四卡性能维护

在第 13838 次更新的完整断点上对照测速。合并采样张量回传、复用整批观测并缓存模型的阶段归一化常量后，原配置的四卡试验连续 8 次更新的模型、Adam 和各卡随机状态与原版逐项一致。随后测试每卡 24、48、96 和 128 局，以及优化批量、Adam 和 NCCL 传输方式。每卡 96 局、优化批量 256 的试验在预热后完成约 2,426 步/秒和 594 条有效训练样本/秒，原版为 2,067 步/秒和 490 条/秒。测速期间评测独立停用。

生产训练用 `runtime-perf-q1OKHE/` 从第 13838 次更新继续，每次更新采样 384 局。`latest.pt` 每 2 次更新保存，编号快照每 8 次更新保存，以维持原先的大致保存间隔。`trainer/performance-transition.json` 记录断点、配置及回滚文件。完整对照记录位于同级运行目录 `junqi-perf-20261116-q1OKHE/`。半小时评测沿用之前的固定对手、留出阵型和种子。

信念与搜索可以在稳定的行棋、布阵检查点上接入。四暗军棋的未公开棋子包括对家和两位对手，也包括身份不明的阵亡棋子。信念解码可预测其原始阵型，按各席库存和部署规则约束，并用公开轨迹回放验证。搜索的模拟席位各自读取采样世界中自己的棋种和公开事件。首个对照在同一冻结行棋上比较直接出手、规则约束采样加搜索、学习信念加搜索，同时测每步延迟。[Ataraxos 信念与搜索](https://arxiv.org/html/2511.07312v2#S3.SS5)
