# 双人暗棋规则引擎

`junqi.two_dark.Environment` 是独立的双人暗棋裁判。它使用 12×5、60 格
棋盘和 alphazero 中已固定的铁路、山界、行营、大本营、布阵限制与战斗优先级。

环境对象同时提供两类接口。`perfect_state()`、`get_piece()` 和
`load_board_state()` 供可信的裁判、重放和训练标签生成器使用。策略只能读取
`observation(player)`、`piece_support(player)`、`feature_planes(player)` 和合法动作。
对手未公开棋种在 observation 中为 `UNKNOWN`。如果铁路转向证明工兵，候选掩码和
特征平面会保留这一条公开事实。司令死亡后公开军旗位置也会进入观测特征。

终局优先级与四人标准规则一致。夺旗和无合法动作结束对局，重复三次、连续 200
个无战斗半回合和 1000 半回合分别产生 `REPETITION`、`NO_CAPTURE_LIMIT` 和
`MAX_PLY` 和棋。`legal_actions` 返回去重后的 `from * 60 + to` 动作编号。

## GPU 训练路径

`utils/build_cuda_two.sh` 构建 2-seat CUDA state library，
`utils/cuda_two_rollout.py` 提供与四人 `CudaBatch` 相同的 GPU-resident batch 接口。
布局初始化后，合法动作、隐藏身份支持、战斗、无碰撞和棋、重复三次、1000 ply
上限和终局状态都在 GPU 状态机中推进。`AtaraxosTwoMoveNet` 使用相同的 token、
support mask、outcome head 和 replay/cadence 训练约定，区别只在 60 格和 2-seat
观测形状。

Python 入口：

```python
from junqi.two_dark import Environment, RED

env = Environment()
env.reset_random()
observation = env.observation(RED)
actions = env.legal_actions(RED)
```

`_junqi_two` 与原 `_junqi` 分开构建，避免改变四人模型的观测与检查点契约。

## Ataraxos 训练契约

双人训练入口 `junqi.two_dark_train` 复刻的是 Ataraxos 的行棋网络训练部分，
而不是一个只使用 PPO clipping 的普通自博弈脚本。

- 行棋网络使用格点 token、value token、绝对位置编码、Transformer encoder、
  key-query 合法动作头和三分类胜和负价值头。
- rollout 保存每个行动席位的后继关系。价值目标使用同一席位的 categorical
  TD(lambda) return，优势使用 scalar GAE(lambda)。
- 优势按全局绝对值分位数过滤，默认保留最高 25% 的信号。
- 损失同时包含 PPO clipped policy loss、行为策略 reverse-KL、默认对所有合法
  动作均匀的 uniform magnet reverse-KL、categorical value loss 和梯度裁剪。
  可选的 source-uniform prior 保留了四人 JunQi 适配中的棋子来源变体。
- 学习率和 prior 系数使用可审计的退火配置，checkpoint 同时保存当前模型和
  EMA 模型。独立评测可以选择 EMA 模型。
- 固定布局入口可使用布局库和冻结对手。联合训练入口 `tools.run_two_dark_coldstart_v5`
  则使用当前布阵策略填充新开对局，并用已结束的对局结果更新布阵策略。行棋策略在同一批 GPU 环境中更新。

论文中与这些实现直接对应的内容是 λ-return 和 advantage filtering、动态
regularization 与 update-size coupling，以及 move network 的 categorical value
head 和 key-query action head。原始 Stratego 仓库的 `RLConfig` 和
`CircularBuffer` 是代码参考。论文同时明确区分 setup self-play、move self-play、
belief training 和 test-time search。双人训练入口包含行棋和布阵学习。模型建议直接调用行棋策略，隐藏身份的候选集合由游戏规则计算。

构建、联合训练、独立评测和 dashboard 命令见 [双人分支交接](two-dark-release-audit.md)。
