# Titan 短跑

目标是在完整 `four-dark-v1` 上建立可训练、可恢复、可独立评测的行棋策略。首轮使用引擎的合法随机布阵。训练和评测均按固定预算执行。

## 环境

Titan 使用系统的 GCC 13.3，复用 `~/venvs/atdc-gpu-20261105/bin/python` 的 Python 3.12、NumPy 和 PyTorch 2.5.1+cu121。在 TITAN Xp 上实测通过 CUDA 前向及反向。CMake 和 pybind11 安装在 Junqi 的项目目录。

```sh
cd ~/code/junqi
PYTHON="$HOME/venvs/atdc-gpu-20261105/bin/python"
"$PYTHON" -m pip install --target .junqi-tools cmake==3.31.6 pybind11==3.0.4
export PYTHONPATH="$PWD/src:$PWD:$PWD/build:$PWD/.junqi-tools"
.junqi-tools/cmake/data/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DJUNQI_PYTHON=ON -DPython_EXECUTABLE="$PYTHON"
.junqi-tools/cmake/data/bin/cmake --build build --parallel 6
.junqi-tools/cmake/data/bin/ctest --test-dir build --output-on-failure
```

限制训练卡可以设置 `CUDA_VISIBLE_DEVICES=0`。其他卡可用于独立评测。实验写入各自的 `runs/` 子目录。

## 复现首轮训练

运行前配置上节的 `PYTHON` 和 `PYTHONPATH`。A 组在模仿和 PPO 之间退出并恢复，B 组验证更强教师和不同对手组合。两组采用完整棋局、终局队伍回报及 16 步可见历史。检查点包含模型、优化器和随机数状态。

```sh
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2
A=runs/titan-pilot-reproduction
"$PYTHON" -m junqi.move_train --output-dir "$A" --device cuda --seed 20261113 \
  --envs 192 --width 32 --history-limit 16 --minibatch 256 --epochs 3 \
  --teacher tactical --opponent greedy --greedy-fraction 0.5 \
  --imitation-updates 4 --updates 4 --max-seconds 180
"$PYTHON" -m junqi.move_train --output-dir "$A" --resume "$A/latest.pt" \
  --device cuda --updates 12 --max-seconds 300

B=runs/titan-strategic-reproduction
"$PYTHON" -m junqi.move_train --output-dir "$B" --device cuda --seed 20261114 \
  --envs 128 --width 32 --history-limit 16 --minibatch 256 --epochs 3 \
  --teacher strategic --opponent tactical --greedy-fraction 0.75 \
  --imitation-updates 4 --updates 12 --max-seconds 210
```

评测每对使用相同阵型和先手，交换候选队伍席位。默认按策略概率采样，胜、和、负记 1、0.5、0 分，按配对计算区间。训练和评测只给模型当前席位的可见输入。

```sh
"$PYTHON" -m junqi.evaluate --candidate "$B/latest.pt" \
  --opponent random --opponent greedy --opponent tactical --opponent strategic \
  --opponent "$A/latest.pt" --pairs 128 --batch-size 128 --seed 420142 \
  --device cuda --output "$B/eval-final.json"
"$PYTHON" -m unittest discover -s tests -p 'test_*.py'
```

## 首轮验收

原始检查点、训练日志和评测 JSON 位于 Titan 的 `~/code/junqi/runs/`。原生及 Python CTest 通过，训练、模型和评测在内的 Python unittest 共 16 项通过。恢复测试在 CPU 上验证两次分段运行与连续运行的最终权重逐项一致。A 组另在 Titan GPU 上从第 4 次更新恢复并完成第 16 次更新。

| 运行 | 完整训练对局 | 行棋步数 | 采样与优化合计 | PPO 更新的中位吞吐 |
| --- | ---: | ---: | ---: | ---: |
| `titan-pilot-20261113` | 3,072 | 594,472 | 198.6 秒 | 3,024 步/秒 |
| `titan-strategic-20261113` | 1,536 | 439,631 | 126.5 秒 | 3,672 步/秒 |

### 固定评测种子 420142

每格为队伍得分，256 局，128 对。同一对换边，阵型和先手保持不变。训练阶段和评测阵型均来自引擎合法随机布阵。

| 检查点 | random | greedy | tactical | strategic |
| --- | ---: | ---: | ---: | ---: |
| A 初始 | 57.6% | 49.2% | 43.2% | — |
| A 模仿 4 次 | 54.5% | 56.8% | 46.5% | 33.4% |
| A 模仿 4 次＋PPO 4 次 | 55.9% | 56.4% | 47.5% | 34.8% |
| A 模仿 4 次＋PPO 12 次 | 56.8% | 58.0% | 57.6% | 37.3% |
| B 模仿 4 次 | 76.2% | 71.7% | 60.7% | 45.1% |
| B 模仿 4 次＋PPO 8 次 | 77.9% | 66.8% | 60.4% | 49.4% |

### 固定评测种子 540219

B 最终模型在第二组 512 局配对赛中取得以下结果。区间按配对自助法估计。

| 对手 | 胜 / 和 / 负 | 队伍得分 | 95% 区间 |
| --- | ---: | ---: | ---: |
| tactical | 206 / 231 / 75 | 62.8% | 60.0–65.6% |
| strategic | 115 / 289 / 108 | 50.7% | 48.1–53.4% |
| B 模仿检查点 | 112 / 329 / 71 | 54.0% | 51.5–56.4% |
| A 最终检查点 | 183 / 225 / 104 | 57.7% | 54.8–60.7% |

在第一组种子上，B 最终与 B 模仿直接对弈的得分为 49.6%。两组训练同时更换了教师、对手、种子和批大小，组间结果无法单独归因给其中任一因素。B 使用 `strategic` 做模仿教师，和教师打平只代表这套程序基线上的表现。

## 同起点对手对照

C 从 B 的第 4 次更新分支，保留模型、优化器、随机状态和其余配置，只将 PPO 混入的固定对手由 `tactical` 换成 `strategic`。新增 1,024 局、323,358 步，采样与优化用时 92.2 秒，中位吞吐 3,521 步/秒。最终检查点累计 484,979 步，包含与 B 共用的模仿阶段。

```sh
C=runs/titan-fork-reproduction
"$PYTHON" -m junqi.move_train --output-dir "$C" --resume "$B/checkpoint_0004.pt" \
  --fork-opponent strategic --device cuda --updates 8 --max-seconds 120
```

在评测种子 540219 的 512 局配对赛中，C 对 `tactical` 为 225 / 234 / 53，得分 66.8%。对 `strategic` 为 145 / 268 / 99，得分 54.5%，95% 配对区间 51.8–57.2%。对 B 最终模型为 137 / 278 / 97，得分 53.9%，区间 51.2–56.7%。

用不同阵型种子 731624 再各评 512 局，C 对 `random` 为 340 / 150 / 22，得分 81.1%；对 `greedy` 为 335 / 24 / 153，得分 67.8%；对 `strategic` 为 121 / 305 / 86，得分 53.4%，区间 51.0–56.0%；对共同的模仿检查点为 126 / 325 / 61，得分 56.3%。C 是本轮冻结的基础策略，位于 Titan 的 `runs/titan-fork-20261113/checkpoint_0012.pt`。对最强启发式的优势在两个评测种子下重现，但目前只有一个 C 训练种子，且 `strategic` 同时用于模仿与训练。棋力证据限于这些程序、随机布阵和 `four-dark-v1`。
