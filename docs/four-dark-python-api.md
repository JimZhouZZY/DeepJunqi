# Python API

`Game(seed=0, first=0)` and `Batch(size, seed=0)` start from valid random deployments. Seeds reproduce starting layouts. Seat IDs 0 through 3 follow the north, east, south, west order. Seats 0 and 2 are one team. Seats 1 and 3 are the other. The batch constructor and full reset cycle the first seat by slot index.

```python
import numpy as np
import junqi

batch = junqi.Batch(32, seed=123)
rng = np.random.default_rng(42)
while True:
  obs = batch.observe(history_limit=16, canonical=True)
  if obs["global"][:, 4].all():
    break
  ids, offsets = batch.legal_actions(canonical=True)
  actions = np.full(len(batch), junqi.NO_ACTION, dtype=np.int32)
  for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
    if start < stop:
      actions[i] = rng.choice(ids[start:stop])
  batch.step(actions, canonical=True)
```

`step` takes one legal move per live environment and `NO_ACTION` per completed one. Passing an illegal move raises before any environment advances. The fast NumPy input is a contiguous one-dimensional `int32` array. `reset(seed)` replaces all games, and `reset_at(index, seed, first=0)` replaces a single slot. `Game` accepts a single action and exposes `turn`, `ply`, `done`, and `winner`.

## Observations

Each output is owned by Python and survives later calls, resets, and destruction of the game. The default viewer is the current player, or the first player once the game ends. A `Batch` prepends the batch axis to each array.

| Key | Dtype | Per-game shape | Columns |
| --- | --- | --- | --- |
| `cells` | `int16` | `(CELLS, 8)` | terrain, owner, own piece kind, public piece kind, has moved, known engineer, x, y |
| `history` | `int16` | `(history_limit, 10)` | actor, source, destination, outcome, four flag disclosures in seat order, eliminated-seat bitmask, winner |
| `piece_support` | `uint16` | `(129,)` | possible kinds by cell, with bit `1 << Kind`, or zero for an empty cell |
| `capture_counts` | `uint8` | `(129,)` | cumulative enemy pieces directly defeated by the piece on each cell, zero for an empty cell |
| `global` | `int32` | `(12,)` | viewer, turn, ply, quiet plies, done, winner, four alive flags in seat order, unpadded event count, first seat |
| `remaining_inventory` | `uint8` | `(4, 12)` | CPU-side upper bounds by seat and kind from the viewer's known casualties |
| `pass_history` | `int8` | `(history_limit,)` | Actor for each pass, or `-1` for a different event or padding. Present with `allow_pass=True`. |
| `pass_remaining` | `uint8` | `(4,)` | Public remaining passes by seat. Present with `allow_pass=True`. |

Unknown piece kinds, absent owners, missing flags, and unavailable turns use `-1`. A winner of `-1` means draw when `done` is true. History is oldest to newest with leading `-1` rows when there are too few events. The observation limit is configurable from 0 to `MAX_HISTORY` (256). The judge's full replay retains all moves.

`piece_support` records the observing seat's inferred kind candidates, independently of `history_limit`. An allied seat's private ranks are unavailable to the observer. Propagation and inventory handling are described in [身份推断与策略输入](#身份推断与策略输入).

`board()` returns public topology as coordinates, terrain IDs, undirected road and rail edge lists, deployment cell IDs and the four cell permutations for clockwise quarter turns. Observations and moves use absolute coordinates by default. `canonical=True` on `observe`, `legal_actions`, `legal_mask`, and `step` puts the viewer at north and rotates seat IDs, including the winner parity and eliminated-seat bitmask. Use the same convention for all of those calls in a policy loop.

`junqi.agent.four_dark_policy_inputs(game, history_length)` returns the acting seat's model observation, the sorted model action IDs, and their corresponding `step(..., canonical=True)` IDs. For a counterclockwise game, it reflects the canonical board left-to-right so a clockwise-trained policy receives the same turn order convention.

策略可通过以下接口取得局面资料与规则查询结果，动作评分与选招由 Python 策略完成：

- `position_info(cells, piece_support=None, history=None, remaining_inventory=None)` 接收当前行棋席位的 canonical 观测。返回 `owners`、`kinds`、`tokens`、`probabilities` 和 `own_positions`。传入 `remaining_inventory` 时，边际概率使用该观察席已知战损扣减后的库存。旧观测可省略该参数。历史位置从连续静默后缀重建。
- `position_moves(owners, seat)`：返回形状为 `(2, CELLS, CELLS)` 的可达矩阵，分别假设普通可动棋子和工兵从每个起点出发，用于局面副本上的规则查询。实际合法动作仍按本席棋种和回合筛选。
- `combat_outcomes()`：返回 `(KINDS, KINDS)` 的原生战果表，行列分别对应进攻方和防守方棋种，取值为 `Outcome`。
- `rail_paths()`：返回原生棋盘的普通铁路射线，形状为 `(CELLS, 射线数上限, 射线长度上限)`，不足部分以 `CELLS` 填充。

## 身份推断与策略输入

原生引擎为每个观察席独立维护身份候选。开局从合法部署位置建立候选。走子排除不可移动的棋种，只有普通子力无法完成的合法走法才证明工兵身份。轮到一席也意味着该席存在合法走法。如果从公开占位、道路、铁路和本观察席的候选只能定位唯一可出发的棋子，就从该棋子的候选中排除地雷和军旗。

战斗利用公开的存亡、夺旗和亮旗结果，以及本观察席知道的棋种收紧候选。确认夺旗时可确定被攻目标是军旗，如果双方同时阵亡，还可确定进攻方是炸弹。攻击未夺旗时，被攻目标可以排除军旗。

司令阵亡亮旗后，同席其他棋子的司令候选消失。战斗中阵亡但未亮旗的棋子也可排除司令，所以两枚暗子同归于尽而仅一方亮旗时，可确定另一枚阵亡棋子是炸弹。

库存传播迭代处理确定棋种与实际出现的两种候选组合。每个观察席按自己能确定的阵亡身份扣减库存。若存活棋子已确定占满一种棋的库存，就从其他棋子候选中移除该棋种。若若干棋子只可能是同样两种棋，且刚好填满这两种棋的剩余容量，也可从其他棋子的候选中移除这两种棋。例如两枚棋子都只能是军长或司令时，它们占尽了各一枚的库存。活跃席仅有一个军旗候选位置时，可确定该位置的军旗候选。公开棋种字段仍按裁判公开事件编码。

候选集跟随存活棋子移动，更新独立于策略的历史窗口。分支复制候选与已知战损，重放按相同事件恢复，重置从新布阵重新建立。身份未定的战损计为未知。跨步回推未决碰子关系和全局联合身份分配超出这套有界传播的范围。

原生 `observation` 层的 `position_info` 将候选集、每席库存上界和军旗数量约束转成边际概率，并整理可见棋子和连续静默历史中的本席位置。`position_moves` 与 `combat_outcomes` 提供共用移动和战斗规则，`rail_paths` 提供原生棋盘的铁路射线。策略使用这些资料，在局面副本上计算期望收益和动作评分。

六种启发式策略的评分与选招集中在 `heuristics.py`，共用拓扑缓存、交换收益和折返判定，各自保留棋子价值、风险模型和惩罚权重。并列最佳动作使用调用方的随机数决定，空行返回 `NO_ACTION`。`agent.py` 负责策略构建、输入适配、权重推理和统一分析，训练、评估与网页通过相同接口调用策略。

`strong` 按进攻方存活、防守方存活、同归于尽及夺旗分支评估动作，结合条件身份后验、回吃、两步保旗应对、五步目标路径与重复局面惩罚。对同一个应对动作，先对可能身份求期望，再选择应对动作。对家私有等级保持未知，同队只剩一席时提高保旗优先级；只有夺取敌队最后一面旗才直接视为必胜。

策略自行声明所需历史长度，`strong` 使用 32 步公开历史。教师、对手和学习网络可以读取各自需要的历史窗口；持续身份候选始终独立保留。

## 走棋网络的历史输入

一次落子计为一步。新 Ataraxos 模型默认读取 64 步。四席都在场时，相当于每席最近约 16 次行动。开局事件不足时从前面补 `-1`，因此最新事件始终右对齐。CPU 观测和 CUDA 环形缓冲均以 256 为上限，裁判的整局棋谱仍可用于复盘。

| 输入 | 编码与使用 |
| --- | --- |
| 当前棋盘 | 每格 51 个通道，依次为 4 种地形、5 种占位归属（含空格）、13 种本席棋种状态、13 种公开棋种状态、2 个移动与工兵标记、2 个坐标和 12 个棋种候选位。两组棋种状态均包含未知。 |
| 近期走法 | 每步贡献两张棋盘平面。位移平面在起点填 `-1`、终点填 `+1`，其余为零。碰子结果平面在终点填公开战果编号除以 3。默认 64 步时每格共 179 个通道，256 步时为 563 个。 |
| 累计击败数 | `capture_counts` 为每格一个公开整数。启用此输入的 Ataraxos 将原始计数单独投影后加到棋盘 token。 |
| 全局状态 | 总步数除以 1024、静默步数除以 70、4 个在场位和 4 维开局席独热编码。将这 10 个标量投影成价值 token。 |
| 合法动作 | 裁判返回 `129 × 起点 + 终点` 的编号。模型用起点和终点表征的点积给合法动作评分，价值头预测本队负、和、胜。 |

无论选择 64 步还是显式选择 256 步，网络都使用 129 个棋盘 token 和 1 个价值 token。每格的输入先投影到 384 维，再通过 8 层、8 个注意力头的 Transformer。原始事件还包含出手席、亮旗、淘汰和胜负字段。其中的起点、终点和战果直接进入上述历史平面，亮旗和退场也会改变当前棋盘、候选和在场位。

早于窗口的走法可继续影响 `piece_support`、已走过、已知工兵和累计击败数。四席都能看到盘上每枚棋子的累计击败数。计数随棋子移动。进攻或防守时每直接击败一枚敌棋且自身存活，计数加一。双方同归于尽时两枚棋子一并移除。存活棋子夺旗时只为军旗计一次，同席随退场清除的棋子不计入。

逐子的完整路线、累计折返次数、局面重复次数及未决战斗关系尚未成为行棋输入。`remaining_inventory` 是 CPU 侧供 `strong` 等概率接口消费的元数据。

训练可通过 `--history-limit 256` 显式使用上限。已有权重保持各自保存的历史长度。长窗口模型与 32 步模型同局时，批量裁判构造足够长的历史，每个策略读取自己的末尾窗口。冻结对手继续按原窗口读取新裁判生成的候选集与棋盘。

从头训练 Ataraxos 默认启用累计击败数。旧 Ataraxos 权重仍读取原有通道。以旧权重启动需要累计击败数的新训练时，使用 `--warm-start PATH --capture-counts`。新投影从零开始，初始评分与旧模型一致，随后参与训练。完整断点恢复沿用检查点保存的网络配置。

## Actions

`action_id(src, dst)` packs a move as `src * CELLS + dst`. `decode_action` returns `(src, dst)`. `transform_action` rotates an ID by an integer number of clockwise quarter turns. Encoding a move supplies an ID for a pair of cells. Query the current game to check legality.

`Game.legal_actions()` returns a sorted `int32` vector. `Batch.legal_actions()` returns sorted IDs per game packed into one `int32` vector plus `int64` offsets of length `len(batch) + 1`. For game `i` the IDs are `ids[offsets[i]:offsets[i+1]]`. `legal_mask()` provides the equivalent dense boolean mask of length `CELLS**2` per game.

`Game`, `Batch`, and the four-dark `judge.CudaBatch` accept `allow_pass=True`. With it, `PASS_ACTION == CELLS**2` is a distinct legal action, invariant under rotation and reflection. CPU legal masks gain one slot and enabled CPU replay records carry `allow_pass: true`. A pass uses `-1` for both coordinates in `history`. Use `pass_history` for its actor. The `Game.pass_remaining` property uses absolute seat order, and canonical observations rotate the quota and history actor alongside other seat data.

A pass uses one of the seat's five passes but does not count toward `QUIET_LIMIT` (71), the number of consecutive quiet moves that draws the game. With passes enabled the judge follows the platform no-move rule described in [淘汰、胜负和和棋](four-dark-rules.md#淘汰胜负和和棋). `game.step(RESIGN_ACTION + seat)` retires any living seat on the CPU judge. It is never listed among the legal actions, rotates with the seat under `transform_action`, and is stored in replay records like any other action. `last_flag_draw` now defaults to false everywhere: capturing the last flag wins.

旧权重直接支持启用跳过的推理。普通走法分数采用原网络输出，只有跳过可走时选跳过。另有普通走法时，跳过相对最佳走法使用固定的保守先验，且次数越少，先验越低。以温度 1 为例，满额时跳过的权重为最佳普通走法的 1/100。贪心推理优先普通走法，采样推理可以主动跳过。权重的层名、形状和训练配置保持原样。

`deployment_mask(seat, prefix)` returns a bit per `Kind` for the next deployment cell. Fill in the order given by `board()["deployment_cells"][seat]`. A full legal prefix returns zero. The simulation driver can combine four layouts and submit them through `judge.game_from_layouts` or `judge.reset_layouts`. Give each deployment policy only its own partial layout.

## 状态与动作诊断

`Game.status()` 返回一个状态字典，`Batch.status()` 按环境顺序返回状态字典列表。原因信息采用绝对席位顺序，与 `canonical` 观测分开；不增加网络输入特征，也不改变胜和负回报。

| 字段 | 含义 |
| --- | --- |
| `done` / `winner` | 是否终局及获胜队伍，与现有属性一致。 |
| `terminal_reason` | `NONE`：未结束；`TEAM_ELIMINATED`：至少一队全部退场；`NO_COLLISION_LIMIT`：连续 70 步无碰撞判和。`REPORTED` 表示手动录入的外部终局。 |
| `elimination_reasons` | 四席各自的原因：`NONE`：仍在场；`FLAG_CAPTURED`：军旗被夺；`NO_LEGAL_MOVE`：该席无棋可走；`PASS_LIMIT`：该席累计跳过五次。无历史的裁判中盘用例可用 `UNKNOWN` 表示此前退场原因未知。 |

一席退场后队友可以继续作战，因此淘汰原因和整局终局原因分别记录。原因随分支复制，由重放恢复，重置后清空。裁判快照、网页状态和导出的回放帧也包含这两个原因字段。

`Game.check_action(action, canonical=False)` 返回 `legal`、`code`、`action`、`src`、`dst`，查询不推进棋局。`src` 和 `dst` 与传入动作使用相同坐标；动作编号超出编码范围时两者均为 `-1`。`Batch.check_actions(actions, canonical=False)` 返回逐环境诊断列表，每项另含 `environment` 索引。

| `code` | 含义 |
| --- | --- |
| `OK` | 合法动作。 |
| `GAME_FINISHED` | 棋局已经结束。 |
| `ACTION_OUT_OF_RANGE` | 动作编号越界，或未结束的环境提交了 `NO_ACTION`。 |
| `SAME_SQUARE` | 起点与终点相同。 |
| `EMPTY_SOURCE` | 起点没有棋子。 |
| `NOT_YOUR_TURN` | 起点棋子不属于当前行棋席位。 |
| `IMMOBILE_PIECE` | 军旗或地雷不能移动。 |
| `HEADQUARTERS_EXIT` | 大本营内棋子不能移出。 |
| `ALLIED_DESTINATION` | 终点被本席或对家占据。 |
| `CAMP_PROTECTED` | 不能攻击行营内棋子。 |
| `UNREACHABLE` | 现有公路、铁路和占位下不可达，包括阻挡和普通子力无法完成的铁路转向。 |

多项条件同时不满足时，按上表优先返回第一个原因。非整数输入、动作超出 `int32` 表示范围、批次长度或维度不符仍作为输入格式错误抛出异常。已结束的批量槽位接受 `NO_ACTION`，诊断返回 `OK`；单局 `step()` 不接受空动作。

```python
from junqi import Game

game = Game(seed=42)
print(game.status())
print(game.check_action(0))  # SAME_SQUARE：动作 0 的起终点都是格点 0。
```

非法 `step()` 保持抛出 `ValueError`，消息包含相同错误码；批量消息还包含环境索引。整批动作全部合法后才推进，诊断失败不会使部分环境提前走子。

## Judge and simulation driver

Keep `Game`, `Batch`, seeds, and full-state data in the trusted driver. A policy receives its own observation and legal action IDs. Code sharing the driver's interpreter should be trusted because the judge API can inspect the driver handles.

- `judge.snapshot(game)` and `judge.snapshot_at(batch, index)` export true position data for debugging and auxiliary training targets. The two `board` columns are seat and piece kind. Bit strings for moved pieces and known engineers use cell 0 at the rightmost position.
- `judge.observe_for(game, seat, history_limit=40, canonical=False)` exports the observation for an explicit seat.
- `judge.record(game)` and `judge.record_at(batch, index)` capture the ruleset version, all four layouts, first seat, absolute move IDs, and the booleans `immediate_no_move_elimination` and `last_flag_draw`. Counterclockwise games also save `direction=-1`. `judge.replay(**record)` reconstructs the game with the saved rule options. A missing rule option defaults to false on replay, and a missing direction defaults to clockwise. These records contain private setups.
- `judge.batch_from_games(games)` copies arbitrary `Game` positions into one `Batch`, keeping each game's first seat and rule options. All games must share the pass rule. Search uses it to simulate sampled mid-game worlds in bulk.
- `judge.fork(batch, indices)` makes independent branches of selected current positions with their histories. Repeated indices give separate copies. The branches contain the referee's true positions.

## 推理时搜索

`junqi.search` 在冻结的行棋权重上实现 Ataraxos 式搜索。隐藏阵型默认按规则相容的近似均匀分布采样，也可由信念网络采样。`SearchPolicy(belief=...)` 接受签名与 `sample_worlds(state, count, rng)` 相同的采样器。

- `information_states(record, seat, history_length, plies=None)` 重放一份棋谱，依次给出该席各决策点的信息状态，信念训练用它取样。
- `information_state(game, history_length)` 由可信驱动调用，返回当前行棋席位的 `InformationState`：本席阵型、公开走法、逐步公开事件，以及本席在每一步之前看到的占位和身份候选。候选已并入公开的工兵标记、亮明棋种和阵亡出手子的工兵判定。真实棋局只在这里读取。
- `build_constraints(state)` 跟踪四席各 25 枚初始棋子。存活子取当前候选，阵亡子取阵亡前的候选，再加上出手子可移动、未亮旗的阵亡子不是司令、所属席位未退场的被吃子不是军旗、无棋可走退场时仍能走动的位置只能是地雷或军旗等一元约束。两枚暗子之间的每次碰子按战果表成为二元约束。
- `sample_layouts(constraints, rng)` 按最少候选优先回溯，取值按该席剩余库存加权，输出四席完整阵型。无约束时这等价于在阵型上均匀抽样，有约束时是近似。
- `replay_world(state, layouts)` 先核对本席的完整初始布阵，包括已阵亡的棋子，再由四暗裁判从开局重放所有走法。每一步的公开事件和最后的本席观测都须一致。丢旗与无棋可走都可能造成退场时，由裁判在候选阵型上实际结算。
- `InformationTrace` 随对局逐步累积同样的观测，实战录入用它从本席的录入记录构建信息状态。
- `SearchPolicy.distribution(state, rng)` 返回全部合法走法上的出手分布和这一步的搜索记录，`choose` 从中取动作。搜索取先验概率不低于 `prior_floor` 的至多 `max_candidates` 个走法，在同一批世界上各强制走一步，其后四席都按行棋网络采样到 `depth` 步，用末端行棋席位的胜负概率差估值并换算到本席队伍，终局取真实结果。只剩一个候选时直接走该步，未抽到相容世界时按原网络分布出手。

对每个候选，把各模拟路径换算到本方视角后取均值 $Q_a$。设 $\pi$ 为行棋网络分布，$\rho$ 为合法走法先验，$k_n$、$k_m$ 分别对应 `--network-kl` 和 `--magnet-kl`。更新后的分布为

$$
p(a) \propto \exp\!\left(\frac{\beta Q_a+k_n\log\pi(a)+k_m\log\rho(a)}{k_n+k_m}\right).
$$

- `--search-beta` 控制搜索分数的影响，默认 1。`--beta-variance-scale s` 启用动态调节：设 $v=\operatorname{Var}_a(Q_a)$，实际乘数是 $\beta_0[0.5+1.5v/(v+2s)]$。当 $v=s$ 时取基础值 $\beta_0$。默认 $s=0$，乘数固定。
- `--exchange-extension N` 允许一条路径在正常深度后再走至多 $N$ 手。若最近四手有至少两次交战且最近一手或两手内仍有交战，或当前席可以立即回吃刚交战的落点，就按原策略续走一次。根据公开历史和当前席的合法走法触发，终局照常按赛果结算。默认 0。
- `--quiet-prior-threshold P` 允许在最近一轮无交战（开局不足一轮时检查已有历史）、网络首选概率达到 $P$ 且前两手均走向空格时，直接按完整网络分布落子。默认 0 关闭。逐手搜索记录提供实际 β、候选评分方差、延长路径数或跳过原因。

`arena.play_game` 对声明 `needs_information_state` 的策略传入信息状态。每组两局固定四席的阵型、先手和行棋方向，搜索队与直接采样队交换席位。下面的命令使用同一行棋权重，输出胜和负、配对得分与标准误、每次搜索耗时、采样求解失败率和重放拒绝率。

```sh
python -m junqi.search --checkpoint PATH --setup LAYOUTS.json --pairs 64 --device cuda \
  --allow-pass --rollouts 256 --depth 16 --worlds 16 --network-kl 0.05 --output runs/search/report.json
```

`--precision bf16` 让两队的行棋网络和信念网络都在 BF16 自动混合精度下前向，A100 上统一使用这一设置，默认仍为 `fp32`。它要求原生支持 BF16 的 CUDA GPU 和 Ataraxos 行棋权重，条件不满足时在载入阶段报错。权重本身保持 FP32，网络输出转回 FP32 后再做采样、归一化与估值换算，报告的 `precision` 字段记录所用精度。代码中对应 `CheckpointPolicy(..., precision="bf16")` 与 `BeliefSampler(..., precision="bf16")`，二者共用 `agent.inference_autocast`。

### 信念网络

军棋的阵亡棋子不亮明身份，碰子只留下胜负关系。`AtaraxosBeliefNet` 因此预测其余三席共 75 枚初始棋子的棋种，阵亡子与活子一并建模，输出可直接交给 `replay_world`。

| 部分 | 内容 |
| --- | --- |
| 编码器 | 与 `AtaraxosMoveNet` 同构，读取行棋席的模型观测。`--warm-start-encoder` 直接载入行棋权重。 |
| 棋子 token | 活子取所在格的编码，阵亡子用共享的阵亡向量；再加阵位嵌入、`build_constraints` 给出的候选位图和最近 4 次碰子的编码。碰子编码记录攻守角色、战果和对方是哪一枚棋子。 |
| 解码器 | 因果自注意力加对局面编码的交叉注意力，默认 4 层。每一枚的输入含上一枚已定的棋种。 |
| 解码顺序 | `belief_frame(seat, direction)` 给出。席位按模型视角从下一席到上一席，席内从大本营一排向前。逆时针对局与观测一起镜像。 |

训练用教师强制的交叉熵。候选位图之外和同席已用尽库存的棋种先屏蔽，只统计仍有多个可选棋种的棋子，并与按剩余库存猜测的基线对照。碰子的二元约束在训练时只作为输入特征。

`BeliefSampler(model, device, mix=0.05)` 按解码顺序并行生成一批世界。每确定一枚就调用与规则采样相同的约束传播，所以库存和碰子关系始终成立。网络概率与按剩余库存加权的分布以 `mix` 混合，任何相容世界都保留非零概率。某一枚的所有取值都走进死路时放弃该世界，计入 `unsolved`。规则采样复用该局面的初始约束补齐缺额，补入的世界计入搜索记录的 `fallback`。信念网络的历史窗口可以比行棋网络长，`SearchPolicy` 按两者中较长的一个向驱动要观测。

信念训练的对局在 CPU 批量裁判上顺时针进行，取样时逐局重放并为每个样本重建约束，采集速度低于行棋训练的 CUDA 采样。检查点格式为 `four-dark-belief-v1`，由 `agent.load_belief_model` 读取。

顺时针与逆时针对局都可搜索，逆时针的模拟输入由 `agent.four_dark_batch_policy_inputs` 按模型约定镜像。当前限制：对局逐盘串行，搜索内部按 `batch_size` 批量推理；信息状态每步从头重放；`--draw-value` 默认 0，未计入训练使用的和棋与长度罚分。随机走子的对局中约 4% 的采样被重放拒绝。
