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
| `global` | `int32` | `(12,)` | viewer, turn, ply, quiet plies, done, winner, four alive flags in seat order, unpadded event count, first seat |

Unknown piece kinds, absent owners, missing flags, and unavailable turns use `-1`. A winner of `-1` means draw when `done` is true. History is oldest to newest with leading `-1` rows when there are too few events. The history limit is configurable from 0 to `MAX_HISTORY`.

`piece_support` records the observing seat's inferred kind candidates, independently of `history_limit`. An allied seat's private ranks are unavailable to the observer. Propagation and inventory handling are described in [身份推断与策略输入](#身份推断与策略输入).

`board()` returns public topology as coordinates, terrain IDs, undirected road and rail edge lists, deployment cell IDs and the four cell permutations for clockwise quarter turns. Observations and moves use absolute coordinates by default. `canonical=True` on `observe`, `legal_actions`, `legal_mask`, and `step` puts the viewer at north and rotates seat IDs, including the winner parity and eliminated-seat bitmask. Use the same convention for all of those calls in a policy loop.

策略可通过以下接口取得局面资料与规则查询结果，动作评分与选招由 Python 策略完成：

- `position_info(cells, piece_support=None, history=None)`：接收当前行棋席位的 canonical 观测，返回独立的 `owners`、`kinds`、`tokens`、`probabilities` 和 `own_positions` 数组。概率结合候选身份与库存约束；历史位置仅从连续静默后缀重建。
- `position_moves(owners, seat)`：返回形状为 `(2, CELLS, CELLS)` 的可达矩阵，分别假设普通可动棋子和工兵从每个起点出发，用于局面副本上的规则查询。实际合法动作仍按本席棋种和回合筛选。
- `combat_outcomes()`：返回 `(KINDS, KINDS)` 的原生战果表，行列分别对应进攻方和防守方棋种，取值为 `Outcome`。
- `rail_paths()`：返回原生棋盘的普通铁路射线，形状为 `(CELLS, 射线数上限, 射线长度上限)`，不足部分以 `CELLS` 填充。

## 身份推断与策略输入

原生引擎为每个观察席独立维护身份候选。开局从合法部署位置建立候选；走子排除不可移动的棋种，只有普通子力无法完成的合法路线才证明工兵身份；战斗则依据双方存亡结果及本席已知身份收紧候选。

司令阵亡亮旗后，排除同席其他棋子的司令候选。确定身份的存活棋子与已确定身份的阵亡棋子共同占用库存，满额后从其余暗子中排除该棋种，并迭代传播新的确定身份。每个观察席只扣除自己能确定的阵亡身份，身份不明的战损保留为未知；当前实现不保存不确定阵亡棋子的候选，也不求解所有棋子的联合身份分配。

战斗中没有亮旗也参与确定性推断：阵亡但未亮旗的棋子排除司令身份，因此司令与暗子同归于尽、仅一方亮旗时，可确定另一枚阵亡棋子是炸弹，并扣除相应库存。存活棋子不因本次未亮旗而排除司令。

活跃席的军旗只有一个候选位置时，将该位置的本席候选确定为军旗；这不会产生公开亮旗事件，也不改写公开棋种字段。其他棋种可能已经身份不明地阵亡，不能仅凭存活候选数量反推其确定身份。

候选集跟随存活棋子移动，不依赖策略的历史窗口。分支复制候选与已知战损，重放按相同事件恢复，重置从新布阵重新建立。

原生 `observation` 层的 `position_info` 将候选集、每席库存上界和军旗数量约束转成边际概率，并整理可见棋子和连续静默历史中的本席位置。`position_moves` 与 `combat_outcomes` 提供共用移动和战斗规则，`rail_paths` 提供原生棋盘的铁路射线。策略使用这些资料，在局面副本上计算期望收益和动作评分。

六种启发式策略的评分与选招集中在 `heuristics.py`，共用拓扑缓存、交换收益和折返判定，各自保留棋子价值、风险模型和惩罚权重。并列最佳动作使用调用方的随机数决定，空行返回 `NO_ACTION`。`agent.py` 负责策略构建、输入适配、权重推理和统一分析，训练、评估与网页通过相同接口调用策略。

`strong` 按进攻方存活、防守方存活、同归于尽及夺旗分支评估动作，结合条件身份后验、回吃、两步保旗应对、五步目标路径与重复局面惩罚。对同一个应对动作，先对可能身份求期望，再选择应对动作。对家私有等级保持未知，同队只剩一席时提高保旗优先级；只有夺取敌队最后一面旗才直接视为必胜。

策略自行声明所需历史长度，`strong` 使用 32 步公开历史。教师、对手和学习网络可以读取各自需要的历史窗口；持续身份候选始终独立保留。

## Actions

`action_id(src, dst)` packs a move as `src * CELLS + dst`. `decode_action` returns `(src, dst)`. `transform_action` rotates an ID by an integer number of clockwise quarter turns. Encoding a move supplies an ID for a pair of cells. Query the current game to check legality.

`Game.legal_actions()` returns a sorted `int32` vector. `Batch.legal_actions()` returns sorted IDs per game packed into one `int32` vector plus `int64` offsets of length `len(batch) + 1`. For game `i` the IDs are `ids[offsets[i]:offsets[i+1]]`. `legal_mask()` provides the equivalent dense boolean mask of length `CELLS**2` per game.

`deployment_mask(seat, prefix)` returns a bit per `Kind` for the next deployment cell. Fill in the order given by `board()["deployment_cells"][seat]`. A full legal prefix returns zero. The simulation driver can combine four layouts and submit them through `judge.game_from_layouts` or `judge.reset_layouts`. Give each deployment policy only its own partial layout.

## 状态与动作诊断

`Game.status()` 返回一个状态字典，`Batch.status()` 按环境顺序返回状态字典列表。原因信息采用绝对席位顺序，与 `canonical` 观测分开；不增加网络输入特征，也不改变胜和负回报。

| 字段 | 含义 |
| --- | --- |
| `done` / `winner` | 是否终局及获胜队伍，与现有属性一致。 |
| `terminal_reason` | `NONE`：未结束；`TEAM_ELIMINATED`：至少一队全部退场；`NO_COLLISION_LIMIT`：连续 70 步无碰撞判和。 |
| `elimination_reasons` | 四席各自的原因：`NONE`：仍在场；`FLAG_CAPTURED`：军旗被夺；`NO_LEGAL_MOVE`：轮到该席但无合法走法。无历史的裁判中盘用例可用 `UNKNOWN` 表示此前退场原因未知。 |

一席退场后队友可以继续作战，因此淘汰原因和整局终局原因分别记录。原因随分支复制，由重放恢复，重置后清空。裁判快照、网页状态和导出的回放帧也包含这两个原因字段；棋谱输入格式保持不变。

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
- `judge.record(game)` and `judge.record_at(batch, index)` capture the ruleset version, all four layouts, first seat, and absolute move IDs. `judge.replay(**record)` reconstructs the game. These records contain private setups.
- `judge.fork(batch, indices)` makes independent branches of selected current positions with their histories. Repeated indices give separate copies. The branches contain the referee's true positions.
