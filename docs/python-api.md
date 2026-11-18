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

`piece_support` retains constraints from legal deployment, movement, public combat results and reveals, and the observing seat's own ranks. The mask follows a surviving piece across the board and persists independently of `history_limit`. An allied seat's private ranks are unavailable to the observer. The masks describe individual pieces and may include kinds ruled out only by joint inventory or earlier combat correlations.

`board()` returns public topology as coordinates, terrain IDs, undirected road and rail edge lists, deployment cell IDs and the four cell permutations for clockwise quarter turns. Observations and moves use absolute coordinates by default. `canonical=True` on `observe`, `legal_actions`, `legal_mask`, and `step` puts the viewer at north and rotates seat IDs, including the winner parity and eliminated-seat bitmask. Use the same convention for all of those calls in a policy loop.

策略可通过以下接口取得局面资料与规则查询结果，动作评分与选招由 Python 策略完成：

- `position_info(cells, piece_support=None, history=None)`：接收当前行棋席位的 canonical 观测，返回独立的 `owners`、`kinds`、`tokens`、`probabilities` 和 `own_positions` 数组。概率结合候选身份与库存约束；历史位置仅从连续静默后缀重建。
- `position_moves(owners, seat)`：返回形状为 `(2, CELLS, CELLS)` 的可达矩阵，分别假设普通可动棋子和工兵从每个起点出发，用于局面副本上的规则查询。实际合法动作仍按本席棋种和回合筛选。
- `combat_outcomes()`：返回 `(KINDS, KINDS)` 的原生战果表，行列分别对应进攻方和防守方棋种，取值为 `Outcome`。
- `rail_paths()`：返回原生棋盘的普通铁路射线，形状为 `(CELLS, 射线数上限, 射线长度上限)`，不足部分以 `CELLS` 填充。

## Actions

`action_id(src, dst)` packs a move as `src * CELLS + dst`. `decode_action` returns `(src, dst)`. `transform_action` rotates an ID by an integer number of clockwise quarter turns. Encoding a move supplies an ID for a pair of cells. Query the current game to check legality.

`Game.legal_actions()` returns a sorted `int32` vector. `Batch.legal_actions()` returns sorted IDs per game packed into one `int32` vector plus `int64` offsets of length `len(batch) + 1`. For game `i` the IDs are `ids[offsets[i]:offsets[i+1]]`. `legal_mask()` provides the equivalent dense boolean mask of length `CELLS**2` per game.

`deployment_mask(seat, prefix)` returns a bit per `Kind` for the next deployment cell. Fill in the order given by `board()["deployment_cells"][seat]`. A full legal prefix returns zero. The simulation driver can combine four layouts and submit them through `judge.game_from_layouts` or `judge.reset_layouts`. Give each deployment policy only its own partial layout.

## Judge and simulation driver

Keep `Game`, `Batch`, seeds, and full-state data in the trusted driver. A policy receives its own observation and legal action IDs. Code sharing the driver's interpreter should be trusted because the judge API can inspect the driver handles.

- `judge.snapshot(game)` and `judge.snapshot_at(batch, index)` export true position data for debugging and auxiliary training targets. The two `board` columns are seat and piece kind. Bit strings for moved pieces and known engineers use cell 0 at the rightmost position.
- `judge.observe_for(game, seat, history_limit=40, canonical=False)` exports the observation for an explicit seat.
- `judge.record(game)` and `judge.record_at(batch, index)` capture the ruleset version, all four layouts, first seat, and absolute move IDs. `judge.replay(**record)` reconstructs the game. These records contain private setups.
- `judge.fork(batch, indices)` makes independent branches of selected current positions with their histories. Repeated indices give separate copies. The branches contain the referee's true positions.
