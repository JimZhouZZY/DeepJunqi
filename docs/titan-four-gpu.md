# Titan 四卡基础策略

本轮在 `four-dark-v1` 上训练独立布阵和行棋策略。行棋沿用已有的格点网络和 16 步可见历史，使用完整对局的队伍回报和同步 PPO。四张卡分别采样对局，再同步梯度。行棋的合法走法先验从可动棋子中均匀选择，再均匀选择该棋子的合法落点。训练包含向该先验和采样策略的 KL 约束，并逐步降低先验约束与学习率。布阵从手写防守先验出发，逐格按合法掩码采样，由冻结行棋策略的终局回报单独更新。 [Ataraxos 方法](https://www.nature.com/articles/s41586-026-11036-y)

## 运行

先按照 [Titan 环境](titan-training.md#环境) 构建引擎。训练、评测和棋谱都位于 Titan 的 `~/code/junqi/runs/titan-four-20261113/`。

四条单卡短跑从上轮冻结的 `titan-fork-20261113/checkpoint_0012.pt` 恢复，在 PPO 对局中分别混入 `greedy`、`tactical`、`strategic` 或 `random`。每条跑 10 次更新。四卡主跑用 `pilot-greedy/checkpoint_0022.pt` 热启动，并混合自博弈和对冻结的 `pilot-strategic/checkpoint_0022.pt` 的对局。热启动继承模型权重和架构，训练步数与优化器从新一轮开始计算。

```sh
cd ~/code/junqi
PYTHON="$HOME/venvs/atdc-gpu-20261105/bin/python"
export PYTHONPATH="$PWD/src:$PWD:$PWD/build"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
RUN=runs/titan-four-20261113
REPRO=runs/titan-four-reproduction
START=runs/titan-fork-20261113/checkpoint_0012.pt

card=0
for opponent in greedy tactical strategic random; do
  CUDA_VISIBLE_DEVICES="$card" "$PYTHON" -m junqi.move_train \
  --device cuda --threads 1 --output-dir "$REPRO/pilot-$opponent" \
  --resume "$START" --fork-opponent "$opponent" --updates 10 &
  card=$((card + 1))
done
wait

CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.setup_train --architecture tabular --output "$REPRO/setup.json" \
  --checkpoint "$REPRO/pilot-greedy/checkpoint_0022.pt" --opponent strategic \
  --device cuda --iterations 6 --pairs 128 --batch-size 128 --seed 20261115

export CUDA_VISIBLE_DEVICES=0,1,2,3
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=4 -m junqi.move_train \
  --device cuda --threads 1 --output-dir "$REPRO/ddp-main" \
  --warm-start "$REPRO/pilot-greedy/checkpoint_0022.pt" \
  --opponent "$REPRO/pilot-strategic/checkpoint_0022.pt" --greedy-fraction .50 \
  --setup-policy "$REPRO/setup.json" --updates 28 --envs 96 --minibatch 384 \
  --epochs 2 --seed 2026111304 --lr .00024 --lr-end .00008 --lr-decay-updates 27 \
  --damping .012 --damping-updates 27 --target-kl .05 --max-seconds 510 \
  --checkpoint-every 4
```

每次更新每卡采样 96 局完整对局，各卡从本地样本随机取相同数量参加优化。用 `--resume` 继续时应保留四个 worker 及原来的配置。评测种子与训练不同，换边赛固定双方的阵型分配与先手。胜、和、负记 1、0.5、0 分。

## 验收

四张 TITAN Xp 同步完成 28 次 PPO 更新，累计 10,752 局、3,472,910 步。采样与优化合计 265.7 秒，每次更新的中位吞吐量为 13,066 步/秒。四卡恢复测试从第 1 次更新的检查点继续完成第 2 次更新。Titan 上通过 3 项 CTest 和 28 项 Python 测试。

用种子 `113807` 比较各检查点，每格 256 局，双方使用随机布阵。第 28 次更新在这四组对手上的得分最高。它在种子 `780305` 下与第 20 次更新直接换边对弈 512 局，得分 56.8%，配对 95% 区间为 53.2–60.6%。

| 更新次数 | 热启动模型 | 冻结训练对手 | `railguard` | `strategic` |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 52.3% | 53.9% | 61.7% | 66.0% |
| 12 | 60.5% | 59.0% | 65.4% | 73.0% |
| 20 | 65.6% | 66.4% | 71.5% | 75.0% |
| 28 | 74.6% | 69.9% | 76.8% | 77.5% |

冻结第 28 次更新的行棋策略后，用新种子 `991381` 复测。每行 512 局，包含 256 对换边对局。双方均使用引擎随机布阵，以比较行棋策略。`railguard` 是未参与训练的启发式对手。

| 对手 | 胜 / 和 / 负 | 队伍得分 | 配对 95% 区间 |
| --- | ---: | ---: | ---: |
| 上轮冻结模型 | 361 / 53 / 98 | 75.7% | 72.4–79.1% |
| 热启动模型 | 349 / 53 / 110 | 73.3% | 69.9–76.7% |
| `railguard` | 341 / 107 / 64 | 77.1% | 74.1–80.1% |
| `strategic` | 368 / 43 / 101 | 76.1% | 72.7–79.4% |
| `random` | 457 / 29 / 26 | 92.1% | 90.1–94.0% |

固定双方都使用第 28 次更新的行棋模型，训练后的布阵对随机布阵得分 64.3%（321 / 16 / 175，区间 60.0–68.5%），对训练前的手写先验得分 51.7%（254 / 21 / 237，区间 47.1–56.3%）。当前样本支持使用这套布阵，学习更新在先验基础上的净收益尚待确认。组合策略在另一批 512 局（种子 `650219`）中，对随机布阵的 `railguard` 得分 81.8%（362 / 114 / 36，区间 79.1–84.6%）。这些结果来自一条四卡训练主跑和程序对手，尚无真人对局数据。

```sh
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.evaluate \
  --candidate "$RUN/blueprint/move.pt" --candidate-setup "$RUN/blueprint/setup.json" \
  --opponent railguard --device cuda --pairs 256 --batch-size 256 --seed 650219 \
  --output "$RUN/blueprint/railguard-recheck.json"
```

## 对弈与复盘

冻结模型位于 `runs/titan-four-20261113/blueprint/`，其中 `move.pt` 是行棋检查点，`setup.json` 是布阵策略，`manifest.json` 记录来源和校验值。沿用前面的 Titan 环境，可在 CPU 上生成完整棋谱。示例由北南队的冻结策略对东西队的 `railguard`，北南队在第 394 步获胜。已保存的 `demo.json` 可以逐步重放。用相同种子在不同硬件和 PyTorch 版本上重新采样，棋局可能不同。

```sh
BLUEPRINT="$RUN/blueprint"
"$PYTHON" -m junqi.evaluate play \
  --north-south "$BLUEPRINT/move.pt" --north-south-setup "$BLUEPRINT/setup.json" \
  --east-west railguard --device cpu --layout-seed 113838 --move-seed 770221 \
  --output "$BLUEPRINT/replay.json"
"$PYTHON" -m utils.replay "$BLUEPRINT/replay.json" -o "$BLUEPRINT/replay.html"
```

## 复盘后的推理改进

原谱第 341 至 383 步连续 43 步无交战，含南方团长和司令各一次原路折返。第 260 步南方师长进攻失败后，第 314 步南方军长再攻同一枚未移动的敌子。从南方当时知道的战斗信息推断，守方可能是军长、司令或地雷，南方军长在这三种情况下都无法存活。第 260 步已超出 16 步输入窗口。第 314 步是模型在该局面下评分第一的走法，概率为 52.9%。该局面的棋谱片段已保存为回归测试。

改进版沿用冻结权重和布阵，采用 0.5 采样温度。若同席上次移子和其后的公开事件都无交战、亮旗或淘汰，且原格仍为空，对立即返回原格的走法扣 1 个 logit。若唯一存活敌方的已公开军旗可以合法夺取，则直接完成终局。现有命令默认仍使用原采样配置。

Titan 上用新种子 `247109` 和正式评测入口比较推理设置，每行 512 局换边赛。表中折返指同一席位紧接上一手空走而原路返回，且两手之间无交战或淘汰，占候选方全部行棋的比例。静默和棋指连续 70 步无交战触发判和。

| 对手 | 原版得分 | 改进版得分 | 折返率（原版 → 改进版） | 静默和棋（原版 → 改进版） |
| --- | ---: | ---: | ---: | ---: |
| `railguard` | 80.7% | 86.2% | 3.29% → 1.59% | 112 → 103 |
| `strategic` | 82.7% | 88.5% | 2.79% → 0.98% | 47 → 32 |

改进版在同批阵型直接对原版得分 55.4%（277 / 13 / 222，95% 配对区间 50.7–60.0%），用种子 `73190473` 重跑为 58.7%（297 / 7 / 208，区间 53.9–63.3%）。在 `247109` 上，单独改成每步选最高分后，对 `railguard` 的折返率为 20.5%，512 局有 262 局因静默判和，得分 73.8%。这些是固定模型与程序对手的比较。推理设置尚未解决此前战斗证据的保留和使用问题。

相同阵型的示例对局中，改进版在第 370 步获胜，最长无交战段从 43 步变为 35 步。按表中的条件，折返从 4 次变为 3 次。若同时计入两手之间发生交战或淘汰的折返，原版有 5 次，改进版有 11 次。这类折返是否有战术作用要逐局判断。

```sh
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m junqi.evaluate \
  --candidate "$BLUEPRINT/move.pt" --candidate-setup "$BLUEPRINT/setup.json" \
  --candidate-temperature .5 --candidate-reversal-penalty 1 --candidate-take-last-flag \
  --opponent railguard --opponent strategic --device cuda --pairs 256 --batch-size 256 \
  --seed 247109 --diagnostics --output "$RUN/inference-cli/recheck.json"

"$PYTHON" -m junqi.evaluate play \
  --north-south "$BLUEPRINT/move.pt" --north-south-setup "$BLUEPRINT/setup.json" \
  --north-south-temperature .5 --north-south-reversal-penalty 1 --north-south-take-last-flag \
  --east-west railguard --device cpu --layout-seed 113838 --move-seed 770221 \
  --output "$BLUEPRINT/replay-improved.json"
```
