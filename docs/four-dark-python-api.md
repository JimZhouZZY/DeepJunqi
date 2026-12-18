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

原生引擎为每个观察席独立维护身份候选。开局从合法部署位置建立候选。走子排除不可移动的棋种，普通子力无法完成的合法移动可以证明工兵身份。仅在禁用跳过时，轮到一席才意味着该席存在合法移动。此时若根据公开占位、道路、铁路和本观察席的候选只能定位唯一可出发的棋子，引擎就从该棋子的候选中排除地雷和军旗。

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

四暗 Ataraxos 使用 129 个棋盘 token 和 1 个价值 token。默认行棋模型宽度为 384，包含 8 层 Transformer，每层 8 个注意力头。历史窗口长度决定格点特征的维数。历史事件的起点、终点和战果进入历史平面，亮旗和退场还会改变当前棋盘、候选和在场位。启用 `use_pass_policy` 时，跳过历史和剩余额度通过单独的投影加入价值 token。

早于窗口的走法可继续影响 `piece_support`、已走过、已知工兵和累计击败数。四席都能看到盘上每枚棋子的累计击败数。计数随棋子移动。进攻或防守时每直接击败一枚敌棋且自身存活，计数加一。双方同归于尽时两枚棋子一并移除。存活棋子夺旗时只为军旗计一次，同席随退场清除的棋子不计入。

逐子的完整路线、累计折返次数、局面重复次数及未决战斗关系尚未成为行棋输入。`remaining_inventory` 是 CPU 侧供 `strong` 等概率接口消费的元数据。

训练可通过 `--history-limit 256` 显式使用上限。已有权重保持各自保存的历史长度。长窗口模型与 32 步模型同局时，批量裁判构造足够长的历史，每个策略读取自己的末尾窗口。冻结对手继续按原窗口读取新裁判生成的候选集与棋盘。

从头训练 Ataraxos 默认启用累计击败数。旧 Ataraxos 权重仍读取原有通道。以旧权重启动需要累计击败数的新训练时，使用 `--warm-start PATH --capture-counts`。新投影从零开始，初始评分与旧模型一致，随后参与训练。完整断点恢复沿用检查点保存的网络配置。

## Actions

`action_id(src, dst)` packs a move as `src * CELLS + dst`. `decode_action` returns `(src, dst)`. `transform_action` rotates an ID by an integer number of clockwise quarter turns. Encoding a move supplies an ID for a pair of cells. Query the current game to check legality.

`Game.legal_actions()` returns a sorted `int32` vector. `Batch.legal_actions()` returns sorted IDs per game packed into one `int32` vector plus `int64` offsets of length `len(batch) + 1`. For game `i` the IDs are `ids[offsets[i]:offsets[i+1]]`. `legal_mask()` provides the equivalent dense boolean mask of length `CELLS**2` per game.

`Game`, `Batch`, and the four-dark `judge.CudaBatch` accept `allow_pass=True`. With it, `PASS_ACTION == CELLS**2` is a distinct legal action, invariant under rotation and reflection. CPU legal masks gain one slot and enabled CPU replay records carry `allow_pass: true`. A pass uses `-1` for both coordinates in `history`. Use `pass_history` for its actor. The `Game.pass_remaining` property uses absolute seat order, and canonical observations rotate the quota and history actor alongside other seat data.

`judge.CudaBatch` accepts a single `direction` or one per game. Replaying a counterclockwise game in its original coordinates requires a CUDA judge with `initialize_directed`. Two-dark accepts only the default direction.

四暗 CUDA 训练从真人中盘接管时，`move_train.midgame_openings` 将逆时针棋谱的布阵、首席和行动席视角的走法前缀一次性镜像到顺时针坐标。起点库保留原方向。`CudaBatch.replay_at(indices, prefixes, lengths)` 按各局指定的手数重放，未选中的环境保持不动。接管后，模型输入与 `agent.four_dark_policy_inputs` 在原棋谱上的结果一致，PPO 只记录接管后的决策。

A pass uses one of the seat's five passes but does not count toward `QUIET_LIMIT` (71), the number of consecutive quiet moves that draws the game. With passes enabled the judge follows the platform no-move rule described in [淘汰、胜负和和棋](four-dark-rules.md#淘汰胜负和和棋). `game.step(RESIGN_ACTION + seat)` retires any living seat on the CPU judge. It is never listed among the legal actions, rotates with the seat under `transform_action`, and is stored in replay records like any other action. `last_flag_draw` now defaults to false everywhere: capturing the last flag wins.

允许跳过时，若只有跳过合法则直接跳过。没有跳过策略头的模型按剩余额度计算跳过分数。温度为 1 时，满额跳过的权重为最佳普通走法的 1/100，随额度线性减少。带跳过策略头的 Ataraxos 会在该分数上加学习到的修正值。搜索还会对入选的跳过动作进行推演和重新评分。

`deployment_mask(seat, prefix)` returns a bit per `Kind` for the next deployment cell. Fill in the order given by `board()["deployment_cells"][seat]`. A full legal prefix returns zero. The simulation driver can combine four layouts and submit them through `judge.game_from_layouts` or `judge.reset_layouts`. Give each deployment policy only its own partial layout.

## 状态与动作诊断

`Game.status()` 返回一个状态字典，`Batch.status()` 按环境顺序返回状态字典列表。原因信息采用绝对席位顺序，与 `canonical` 观测分开；不增加网络输入特征，也不改变胜和负回报。

| 字段 | 含义 |
| --- | --- |
| `done` / `winner` | 是否终局及获胜队伍，与现有属性一致。 |
| `terminal_reason` | `NONE`：未结束；`TEAM_ELIMINATED`：至少一队全部退场；`NO_COLLISION_LIMIT`：连续 71 步无碰撞判和，跳过不增加此计数。`REPORTED` 表示手动录入的外部终局。 |
| `elimination_reasons` | 四席各自的原因：`NONE`：仍在场；`FLAG_CAPTURED`：军旗被夺；`NO_LEGAL_MOVE`：该席无棋可走；`PASS_LIMIT`：该席累计跳过五次；`RESIGNED`：该席投降。无历史的裁判中盘用例可用 `UNKNOWN` 表示此前退场原因未知。 |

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
- `SearchPolicy.distribution(state, rng)` 返回按合法动作顺序排列的出手概率和本手搜索记录。先取网络概率最高的至多 `max_candidates` 手。启用 `prior_floor` 时再过滤低于门槛的候选，至少保留首选。只有一个候选时直接返回该动作，未抽到相容世界时返回原网络分布。
- 推演时每个候选在共享世界中强制执行首步。默认各席按自己的观测取网络首选，直到终局或指定深度。终局按赛果计分，截断时取末端行棋席位的价值并换算到根节点队伍视角。三分类价值按 $P(胜)-P(负)+dP(和)$ 计算，$d$ 为 `draw_value`。标量价值直接使用。
- `choose` 默认取最终分布的最大概率动作，返回 `step(..., canonical=True)` 使用的编号。搜索后未进入最终候选集的走法概率为零。

对每个候选，把各模拟路径换算到本方视角后取均值 $Q_a$。设 $\pi$ 为行棋网络分布，$\rho$ 为合法走法先验，$k_n$、$k_m$ 分别对应 `--network-kl` 和 `--magnet-kl`。更新后的分布为

$$
p(a) \propto \exp\!\left(\frac{\beta Q_a+cM_a+k_n\log\pi(a)+k_m\log\rho(a)}{k_n+k_m}\right).
$$

`--crowded-network-kl` 不为零时 $k_n$ 不再是常数，而随场上敌方存子数 $n$ 变化（队友与本席不计，
两席满员共 50 枚）。记满员一端的系数为 $k_n^{+}$、两个平台的边界为 $n^{+}$ 和 $n^{-}$：

$$
k_n(n)=\begin{cases}
k_n^{+}, & n \ge n^{+},\\[2pt]
k_n^{+}\left(\dfrac{k_n}{k_n^{+}}\right)^{\frac{n^{+}-n}{\,n^{+}-n^{-}}}, & n^{-} < n < n^{+},\\[2pt]
k_n, & n \le n^{-}.
\end{cases}
$$

中间区间在对数尺度上线性插值。启用时两端系数均须为正，存子上界须大于下界。搜索记录额外包含 `enemy_pieces` 和当手的 `network_kl`。

$M_a$ 是 `candidate_material_risk` 给出的静态子力评分，取值非正，系数 $c$ 默认为零。计算时假定本席棋子到达目标格并存活，检查两敌席对本席各子的威胁，不模拟行动顺序。按采样世界中的棋种频次计算交换损失，只计对敌方有利的交换，取最大期望损失的负值除以全队开局子力。交换计价使用 `heuristics.exchange_values` 和 `rewards.FOUR_DARK_PIECE_WORTH`。实际碰子结果由推演中的裁判结算。

`SearchPolicy(record_values=True)` 时，搜索记录里另外带上 `candidate_index`、`candidate_value`、`candidate_material` 和 `candidate_posterior`，供逐决策的调参与诊断使用；默认关闭，免得长跑时一路攒在内存里。 [四暗行棋搜索实验](four-dark-search.md) 的逐决策调参就是用它采集的。

### 搜索可配置参数

下表说明各参数做什么。各项取值的实验依据与当前建议见 [四暗行棋搜索实验](four-dark-search.md#当前取值建议)。

`SearchPolicy` 在每次 `distribution` 时读取 `depth`、`worlds`、`max_candidates` 和 `network_kl` 等属性。`greedy` 在 `choose` 时决定实战选招。未显式给定的续走温度在构造时由 `greedy` 推导，之后修改 `greedy` 时需单独设置 `rollout_temperature`。直接行棋队的温度由命令行传给 `CheckpointPolicy`。

**推演预算与候选走法**

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--rollouts` | `256` | 每手由全部候选分用的推演预算，按候选数整除得到每个候选的预算，每个候选至少分到一次。世界数取这个预算与 `--worlds` 的较小者。固定预算下按分布抽样续走时，预算多于世界数就循环使用这批世界；取首选续走时同一世界只推演一次，推演数即候选数乘世界数。 |
| `--depth` | `16` | 每条推演的半回合数，包含强制执行的候选首步。提前终局时按赛果计分。 |
| `--worlds` | `16` | 候选共享的初始世界数上限，实际世界数还受每个候选的推演预算限制，取两者较小。 |
| `--max-candidates` | `16` | 按行棋网络概率选入搜索的走法数上限。 |
| `--prior-floor` | `0`（关闭） | 设为正数时过滤低于此先验概率的走法，网络首选始终保留。要复现 1% 门槛的历史对照，传入 `--prior-floor 0.01`。 |
| `--batch-size` | `1024` | 一批同时推演的路径数上限。 |
| `--world-budget` | `fixed` | `fixed` 给各候选相同预算。`early-stop` 先试最多 4 个世界，首选明显领先时停止。`prune-reallocate` 还会淘汰落后候选，把省下的预算分给接近的候选，最多补到 16 个世界。 |
| `--raptor` | 关闭 | 仅配合 `--world-budget fixed`。首批搜索改变网络首选，且评分前两手的差距不超过一个配对标准误时，追加一批世界并合并评分。 |
| `--stratify` | 关闭 | 候选碰子有多种可能战果且请求多个世界时，尝试生成双倍世界池，按首步战果分层抽回原定数量。 |
| `--exchange-extension` | `0` | 截断时，若最近四手至少两次交战且静默不超过一手，或当前席能回吃最近交战的落点，额外推演指定手数。每条路径最多延长一次。 |
| `--quiet-prior-threshold` | `0`（关闭） | 最近一轮无交战、网络前两手都走空格且首选概率达到此值时，跳过搜索。 |
| `--material-filter` | `0`（关闭） | 候选的子力威胁评分比最安全候选低超过该阈值时淘汰。剩一手直接走；固定预算取首选续走时，幸存者仍使用过滤前已抽取的世界。 |
| `--opponent-oracle` | `0`（关闭） | 按这个比率均匀标出哪些世界里的敌席看穿本席棋子的身份。透露的是本席自己合法知道的身份，队友一律不改。可见范围按世界确定，候选之间仍是同一组世界的成对比较。 |

**Raptor 追加采样**

`SearchPolicy(..., raptor=True)` 保留当前的候选、深度、评分和落子设置。首批按 `rollouts` 和 `worlds` 分配世界，每个候选在每个世界只推演一次，显式设置续走温度时也不循环复用世界。单候选、平静跳搜、未采到世界或只有一个世界时不追加。

按包含当手 KL、动态搜索权重和子力项的评分选出前两手 $a,b$。若 $a$ 与行棋网络首选不同，在首批 $m$ 个共享世界上计算 $D_i=Q_i(a)-Q_i(b)$。使用上式指数分子作为评分时，追加门槛为 $\beta\,\mathrm{sd}(D)/\sqrt{m}$，标准差使用样本标准差。候选过滤只做一次。

触发后再请求 $m$ 个世界，合并两批实际推演结果，重新计算均值、动态权重及启用的子力评分，再生成最终策略分布。最多追加一次，第二批为空时保留首批结论。比如 8 个候选、64 条推演、世界上限 16 时，首批共享 8 个世界，触发并抽满后总计 128 条推演。`raptor_searches` 统计触发次数，触发手的 `raptor_worlds` 记录实际新增世界数。

**评分与落子**

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--search-beta` | `1.0` | 上式中推演均值 $Q_a$ 的乘数 $\beta$。 |
| `--material-weight` | `0`（关闭） | 上式中子力威胁 $M_a$ 的系数 $c$。单位是「一份全队子力折多少胜负概率」，不随 $\beta$ 缩放。 |
| `--beta-variance-scale` | `0.0` | 取零时固定 $\beta$。正值指定参考方差，根据候选之间的估值方差调节 $\beta$。 |
| `--network-kl` | `0.05` | 网络先验在评分中的系数。其余参数相同时，系数越大，对网络低概率走法的惩罚越强。 |
| `--crowded-network-kl` | `0.0`（关闭） | 正值指定敌方存子较多时使用的网络 KL 系数。随敌方存子数减少，按上式过渡到 `--network-kl`。两席开局共 50 枚。 |
| `--crowded-pieces` | `49` | 敌方存子数达到或超过此值时采用 `--crowded-network-kl`。 |
| `--settled-pieces` | `42` | 敌方存子数小于或等于此值时采用 `--network-kl`。 |
| `--magnet-kl` | `0.002` | 普通走法的先验先在可动棋子间均分，再在各自的合法目的地间均分。跳过单独按剩余额度分配权重。 |
| `--draw-value` | `0.0` | 推演中的和棋得分，也用于将价值头的胜和负概率换算为估值。 |
| `--direct-temperature` | 跟随 `--greedy` | 直接行棋队的实战采样温度。取 1 时按网络原概率采样，取 0 时选首选。不给时按 `--greedy` 取 0 或 1。 |
| `--rollout-temperature` | 跟随 `--greedy` | 强制首步之后，模拟续走的采样温度。取 0 时各席都走网络首选。不给时按 `--greedy` 取 0 或 1；显式给出时压过 `--greedy`。 |
| `--greedy` | 开启 | 搜索队取最终分布的最高概率走法，`--no-greedy` 改为按该分布抽样。直接行棋和模拟续走在未指定温度时跟随此开关。暗子世界照常采样。`SearchPolicy` 的构造器也默认开启。 |

**模型、设备与换边评测**

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--checkpoint` | 必填 | 搜索队和直接行棋队共用的行棋权重路径。 |
| `--belief` | 规则采样 | 信念网络权重路径。省略时按规则约束近似均匀采样相容世界。 |
| `--belief-mix` | `0.05` | 暗子身份采样时混入剩余库存分布的比例，取值为 0 到 1。默认 95% 来自信念网络，5% 按相容棋种的剩余枚数分配。 |
| `--device` | `cpu` | 两队共用的推理设备，例如 `cuda:0`。 |
| `--precision` | `fp32` | 行棋和信念网络的推理精度。支持 BF16 的 CUDA 设备搭配 Ataraxos 行棋权重可选 `bf16`。 |
| `--setup` | 随机合法阵型 | 四席共用的布阵策略或阵型池路径。 |
| `--pairs` | `16` | 换边开局数。每组固定四席阵型、先手和行棋方向，两队换边各下一盘，默认共 32 盘。 |
| `--seed` | `420142` | 生成开局和对局随机种子的起始值。 |
| `--allow-pass` | 关闭 | 允许席位按裁判规则主动跳过回合。 |
| `--direction` | `1` | 行棋方向，`1` 为顺时针，`-1` 为逆时针。 |
| `--output` | 仅标准输出 | 指定路径后，额外写入一份 JSON 评测报告。 |

```sh
python -m junqi.search --checkpoint PATH
```

直接调用 Python 采样器时，还可以调整以下参数。

| 接口 | 参数与默认值 | 作用 |
| --- | --- | --- |
| `BeliefSampler` | `temperature=1.0` | 采样暗子身份时调整信念网络的分布，然后混入库存分布。温度须大于零，越低越偏向高概率棋种。 |
| `sample_layouts` | `node_limit=4000` | 单次阵型回溯的节点预算。 |
| `sample_layouts`、`sample_worlds` | `prior=None` | 可按棋子和棋种传入正权重，与剩余库存相乘，表达布阵偏好。 |
| `sample_worlds`、`BeliefSampler.__call__` | `max_attempts=None` | 默认最多尝试目标世界数的 4 倍。信念采样未凑满时，规则采样另按剩余缺额的 4 倍尝试补齐。 |

### 信念网络

`AtaraxosBeliefNet` 按顺序为其余三席共 75 枚初始棋子预测棋种分数，包含阵亡子。`BeliefSampler` 结合约束逐枚采样，补上观察席的初始布阵，再由 `replay_world` 核验完整阵型。

| 部分 | 内容 |
| --- | --- |
| 编码器 | 与 `AtaraxosMoveNet` 同构，读取行棋席的模型观测。`--warm-start-encoder` 复制同构编码器的对应参数。 |
| 棋子 token | 活子取所在格的编码，阵亡子用共享的阵亡向量；再加阵位嵌入、`build_constraints` 给出的候选位图和最近 4 次碰子的编码。碰子编码记录攻守角色、战果和对方是哪一枚棋子。 |
| 解码器 | 因果自注意力加对局面编码的交叉注意力，默认 4 层。每一枚的输入含上一枚已定的棋种。 |
| 解码顺序 | `belief_frame(seat, direction)` 给出。席位按模型视角从下一席到上一席，席内从大本营一排向前。逆时针对局与观测一起镜像。 |

训练用教师强制的交叉熵。候选位图之外和同席已用尽库存的棋种先屏蔽，只统计仍有多个可选棋种的棋子，并与按剩余库存猜测的基线对照。碰子的二元约束在训练时只作为输入特征。

`BeliefSampler(model, device, mix=0.05)` 并行生成多个世界。每一步在可用棋种上混合网络概率和剩余库存比例，按混合权重不放回尝试。若当前取值导致约束冲突，尝试同一枚棋子的下一种取值。全部失败则放弃该世界并计入 `unsolved`。重放不符的世界计入 `rejected`。未凑满时调用规则采样器补齐，成功补入的世界计入 `fallback`。尝试次数受限，实际数量可能小于目标值。`SearchPolicy` 按信念与行棋网络中较长的历史窗口请求观测。

自对弈与真人复盘共用 `belief_train.record_frames`。每盘随机选择一个观察席和一个采样起点，按该席行动次数取帧。自对弈与复盘的间隔分别由 `--selfplay-sample-every` 和 `--replay-sample-every` 指定。训练时按 `--replay-share` 配入复盘帧并打散，取值范围为 $[0,1)$，默认 0。

| 验证来源 | 输入 | 检查点 `validation` 中的指标 |
| --- | --- | --- |
| 自对弈 | `--validation-games` | `nll`、`inventory_nll`、`accuracy`、`ambiguous_labels` |
| 真人复盘 | `--validation-replays`、`--validation-replay-games` | `replay_nll`、`replay_accuracy`、`replay_labels` |

`--select-on selfplay|replays` 指定按哪一组验证 NLL 保存最佳权重。省略时优先使用已有的复盘验证帧，否则使用自对弈验证。指定的 `--best-output` 已存在时，按当前选择的指标读取历史最佳值。

`--replays` 指定复盘目录，同时需要 `--replay-reader 模块:函数`。读取器接收文件路径并返回裁判记录。`--replay-reader jgs` 对应 `utils.import_replays:read_record`。`--replay-suffix` 默认 `.jgs`。使用数据索引时，`--replay-index` 与 `--replay-split` 指定索引和划分。

信念训练的对局在 CPU 批量裁判上顺时针进行，取样时逐局重放并为每个样本重建约束，采集速度低于行棋训练的 CUDA 采样。检查点格式为 `four-dark-belief-v1`，由 `agent.load_belief_model` 读取。

顺时针与逆时针对局都可搜索，逆时针模拟由 `agent.four_dark_batch_policy_inputs` 镜像输入。命令行换边评测逐盘进行，搜索内部按 `batch_size` 分批推理。`information_state` 从头重放，连续跟踪可用 `InformationTrace`。搜索默认把和棋计为 0，训练用的静默与长度罚分单独计算。

#### Alex_JEPA

`belief_train.Alex_JEPA` 为四暗信念模型提供可选的跨视角监督。例如，一枚暗子从后排连续调动到前线，本席可以观察它的路线与交战结果，持子席还知道它的棋种。训练时，学生从本席可见的信息预测冻结行棋网络在持子席视角下为这枚棋子生成的向量，学习其中与身份推断有关的线索。

```mermaid
flowchart LR
  view["本席观测与历史"] --> enc["信念编码器"]
  enc --> piece["75 枚棋子 token"]
  enc --> dec["自回归解码器"]
  piece --> dec
  dec --> ar["棋种交叉熵"]
  piece --> pred["训练用预测头"]
  pred --> dist["余弦距离"]
  enemy["同一时刻的持子席观测"] --> frozen["冻结行棋编码器"]
  frozen -->|同一枚敌子，停止梯度| dist
  ar --> loss["联合损失"]
  dist --> loss
```

**取帧与对齐**　`search.replay_decisions` 在同一次重放中提供当前裁判和本席信息状态。训练器分别读取两名敌席当时各自可见的棋面，将逆时针局面镜像到统一的顺时针坐标，再按当前格点把棋子映射到持子席视角。学生输入保持不变。预测头读取注入真实棋种前缀之前的棋子 token，无法借用解码器已知的身份标签。

**训练目标**　设 $U$ 为存活、属于敌方且根据本席规则候选仍有多种可能的棋子集合。$z_p$ 是学生的棋子表征，$t_p$ 是对应的教师目标。预测头 $P$ 由两个线性层和中间的 GELU 组成。以 v4 和同宽的行棋模型为例，输入和输出均为 384 维。

$$
\mathcal L = \mathcal L_{\mathrm{AR}} +
\frac{\lambda}{\max(1, |U|)}
\sum_{p\in U}\left[1-\cos\left(P(z_p),\operatorname{stopgrad}(t_p)\right)\right].
$$

辅助损失只更新预测头和产生棋子表征的上游参数。自回归损失继续训练编码器和解码器。预测头学习率为主干的 10 倍。验证和最佳权重选择沿用原有 NLL。检查点只保存信念网络的模型参数，重新用 `--initial` 启动会重新初始化预测头。相容世界采样和行棋推演流程保持不变。

| 参数 | 行为 |
| --- | --- |
| `--alex-jepa` | 默认关闭。单独指定时等同于 `--alex-jepa final`，需要 `--checkpoint` 指向四暗 Ataraxos 行棋权重。 |
| `--alex-jepa middle` | 取冻结编码器前半段的输出，做无仿射参数的层归一化。8 层模型取第 4 层。 |
| `--alex-jepa final` | 取冻结编码器最后一层归一化后的格点表征。 |
| `--alex-jepa residual` | 在持子席观测中遮掉己方尚未公开的棋种及其候选位图，以完整观测与遮蔽观测的末层表征之差为目标。 |
| `--jepa-weight` | 辅助损失权重 $\lambda$，默认 0.25。 |
| `--probe-rank` | 独立开启表征诊断，基线与各实验组均可使用。 |

```sh
python -m junqi.belief_train --ruleset four-dark-v1 --checkpoint runs/ataraxos/latest.pt --initial runs/ataraxos/belief.pt --alex-jepa final --probe-rank --device cuda --rounds 8 --output runs/ataraxos/alex-jepa.pt
```

**表征诊断**　验证时按敌席和初始阵位分别减去未知存活敌子的平均表征，消除固定阵位嵌入的直接贡献。以中心化表征的协方差特征值占比 $p_i$ 计算有效秩 $r=\exp(-\sum_i p_i\log p_i)$。自博弈验证记录 `effective_rank` 和 `rank_fraction`，后者为 $r$ 除以表征宽度。真人复盘对应字段带 `replay_` 前缀。

有效秩衡量表征变化分散在多少个方向上。比较时固定验证集和取样方式，同时检查自由采样时未知敌子的身份概率。噪声也能提高有效秩，单凭该指标无法判断棋力或历史推断能力。
