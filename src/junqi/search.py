"""四暗推理时搜索：按本席信息采样隐藏阵型，截断模拟估值，再做一步带正则的策略更新。

隐藏阵型可按规则近似均匀采样，也可由信念网络按条件分布逐枚解码。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from . import (
  CELLS,
  INVENTORY,
  KINDS,
  LAYOUT_SIZE,
  MAX_HISTORY,
  NO_ACTION,
  PASS_ACTION,
  SEATS,
  Kind,
  Outcome,
  Terrain,
  board,
  combat_outcomes,
  judge,
  position_moves,
)
from .agent import (
  fit_history,
  four_dark_batch_policy_inputs,
  four_dark_model_cells,
  four_dark_policy_inputs,
  inference_autocast,
  pad_legal,
  select_rows,
  softmax,
  validate_inference_precision,
)

DEFAULT_NODE_LIMIT = 4000
IMMOBILE = (1 << Kind.MINE) | (1 << Kind.FLAG)
_SAPPER_ONLY = np.eye(KINDS, dtype=bool)[Kind.ENGINEER]
PIECES = SEATS * LAYOUT_SIZE
HIDDEN = PIECES - LAYOUT_SIZE
RULE_OPTIONS = ("immediate_no_move_elimination", "last_flag_draw", "allow_pass")


# 信息状态：可信驱动只把本席阵型、公开棋谱和本席逐步观测交给搜索。
@dataclass(frozen=True)
class InformationState:
  """行棋席位到当前为止能看到的全部信息，坐标与席位均为绝对编号。

  `supports[t]` 和 `owners[t]` 是第 t 步之前本席看到的身份候选与占位，
  `events[t]` 是第 t 步的公开事件。`observation`、`model_actions` 和
  `step_actions` 与 `agent.four_dark_policy_inputs` 的返回值一致。
  """

  seat: int
  layout: np.ndarray
  first: int
  direction: int
  rules: dict
  actions: np.ndarray
  events: np.ndarray
  supports: np.ndarray
  owners: np.ndarray
  final: dict
  observation: dict
  model_actions: np.ndarray
  step_actions: np.ndarray


@lru_cache(maxsize=1)
def _canonical_cells():
  """各席 canonical 格点到绝对格点的映射。"""
  return np.asarray(board()["rotations"], dtype=np.int64)


class _OpponentOracle:
  """按行把本席棋子的真实身份透露给模拟中的对手。

  透露的只是本席自己合法知道的身份，写进对手观测的候选集里；采样世界中对家的
  身份仍由信念给出，裁判的隐藏真值一枚也没有读。本席每走一步真值跟着挪到落点，
  是否走成由下一步的占位核销；轮到本席自己时按它的观测重新对账。

  `truth` 按绝对格点存本席棋子的棋种，-1 表示无从透露；`revealed` 标出哪些行的
  对手看得穿。
  """

  def __init__(self, seat, truth, revealed):
    self.seat = int(seat)
    self.truth = truth
    self.revealed = revealed

  @classmethod
  def at_root(cls, state, forced, revealed):
    """从本席自己的观测起账，再走掉强制首手。"""
    own = np.asarray(state.final["cells"][:, 2], dtype=np.int8)
    truth = np.tile(own, (len(forced), 1))
    oracle = cls(state.seat, truth, np.asarray(revealed, dtype=bool))
    moves = np.asarray(forced, dtype=np.int64)
    oracle.advance(np.arange(len(moves)), moves, np.full(len(moves), state.seat))
    return oracle

  def select(self, rows):
    return _OpponentOracle(self.seat, self.truth[rows], self.revealed[rows])

  def advance(self, rows, moves, actor):
    """本席走完一步后把真值挪到落点；是否走成由下一步的占位核销。"""
    moves = np.asarray(moves, dtype=np.int64)
    mine = (actor == self.seat) & (moves >= 0) & (moves < CELLS * CELLS)
    if not mine.any():
      return
    cells = _canonical_cells()[self.seat]
    where = np.asarray(rows)[mine]
    source = cells[moves[mine] // CELLS]
    target = cells[moves[mine] % CELLS]
    kinds = self.truth[where, source]
    self.truth[where, source] = -1
    self.truth[where, target] = kinds

  def rewrite(self, observation, active, actor):
    """核销过期的真值，并把本席占格的候选集压成真身。

    `actor` 是各行的绝对行棋席位。轮到本席自己时按它的观测重新对账，轮到对手
    且该行开挂时改写候选集；队友一律不改，否则等于替对家开挂。
    """
    cells = _canonical_cells()[actor]
    owners = observation["cells"][..., 1]
    held = (owners >= 0) & ((owners + actor[:, None]) % SEATS == self.seat)
    mine = np.zeros(cells.shape, dtype=bool)
    np.put_along_axis(mine, cells, held, 1)
    truth = np.where(mine, self.truth[active], np.int8(-1))

    own = np.flatnonzero(actor == self.seat)
    if own.size:
      fresh = truth[own]
      np.put_along_axis(fresh, cells[own], observation["cells"][own, :, 2].astype(np.int8), 1)
      truth[own] = fresh
    self.truth[active] = truth

    show = np.flatnonzero(self.revealed[active] & (actor % 2 != self.seat % 2))
    if not show.size:
      return observation
    known = np.take_along_axis(truth[show], cells[show], axis=1)
    hit = np.nonzero(known >= 0)
    if not len(hit[0]):
      return observation
    support = np.asarray(observation["piece_support"]).copy()
    support[show[hit[0]], hit[1]] = np.uint16(1) << known[hit].astype(np.uint16)
    return {**observation, "piece_support": support}


def _oracle_flags(count, rate):
  """按比率均匀标出哪些世界里的对手看穿本席；同一批世界的标记固定。

  比率落在世界上而不是抽在行上，候选之间才仍然是同一组世界的成对比较。
  """
  taken = int(round(rate * count)) if rate else 0
  if taken <= 0:
    return None
  flags = np.zeros(count, dtype=bool)
  flags[(np.arange(taken) * count) // taken] = True
  return flags


def _new_game(layouts, first, direction, rules):
  options = {name: bool(rules.get(name, False)) for name in RULE_OPTIONS}
  return judge.game_from_layouts(layouts, first=int(first), direction=int(direction), **options)


def _visible_support(view):
  """本席候选集并入公开的工兵标记与已亮明棋种。"""
  support = view["piece_support"].copy()
  cells = view["cells"]
  support[cells[:, 5] > 0] &= 1 << Kind.ENGINEER
  public = cells[:, 3] >= 0
  support[public] &= (1 << cells[public, 3]).astype(np.uint16)
  return support


class InformationTrace:
  """随对局推进累积某一席位的逐步观测，供整局重放和实战录入共用。

  每一步先调用 `before`，在棋局推进后调用 `after`，轮到本席时用 `state` 取信息状态。
  """

  def __init__(self, seat, layout, first, direction, rules):
    self.seat = int(seat)
    self.layout = np.array(layout, dtype=np.uint8)
    self.first = int(first)
    self.direction = int(direction)
    self.rules = {name: bool(rules.get(name, False)) for name in RULE_OPTIONS}
    self.actions = []
    self.events = []
    self.supports = []
    self.owners = []

  def before(self, game):
    view = judge.observe_for(game, self.seat, history_limit=0)
    self.supports.append(_visible_support(view))
    self.owners.append(view["cells"][:, 1].astype(np.int8))

  def after(self, game, action):
    event = judge.observe_for(game, self.seat, history_limit=1)["history"][0].copy()
    if action != PASS_ACTION and event[3] in (Outcome.DEFENDER_WINS, Outcome.BOTH_REMOVED):
      # 阵亡的出手棋子不会留下工兵标记，这里按出手前的公开占位补上同一判定。
      source, target = divmod(int(action), CELLS)
      if not position_moves(self.owners[-1], int(event[0]))[0][source, target]:
        self.supports[-1][source] &= 1 << Kind.ENGINEER
    self.actions.append(int(action))
    self.events.append(event)

  def state(self, game, observation, model_actions, step_actions):
    """`game` 停在本席行棋的当前局面，后三项来自 `agent.four_dark_policy_inputs`。"""
    final = judge.observe_for(game, self.seat, history_limit=MAX_HISTORY)
    return InformationState(
      seat=self.seat,
      layout=self.layout,
      first=self.first,
      direction=self.direction,
      rules=self.rules,
      actions=np.asarray(self.actions, dtype=np.int32),
      events=np.asarray(self.events, dtype=np.int16).reshape(-1, 10),
      supports=np.stack(self.supports + [_visible_support(final)]),
      owners=np.stack(self.owners + [final["cells"][:, 1].astype(np.int8)]),
      final=final,
      observation=observation,
      model_actions=model_actions,
      step_actions=step_actions,
    )


def information_states(record, seat, history_length, plies=None):
  """由可信驱动调用：重放棋谱，依次给出 `seat` 在各决策点的信息状态。

  `plies` 限定要取的步数（该步之前的局面），必须轮到 `seat` 行棋；
  缺省时取该席的全部决策点。
  """
  for _, state in replay_decisions(record, seat, history_length, plies):
    yield state


def replay_decisions(record, seat, history_length, plies=None):
  """供可信的取帧流程同步读取不同视角。game 会随迭代推进，不能传入策略。"""
  direction = record.get("direction", 1)
  trace = InformationTrace(seat, record["layouts"][seat], record["first"], direction, record)
  game = _new_game(record["layouts"], record["first"], direction, record)
  wanted = None if plies is None else {int(ply) for ply in plies}
  actions = record["actions"]
  for ply in range(len(actions) + 1):
    acting = not game.done and game.turn == seat
    if wanted is None and acting or wanted is not None and ply in wanted:
      if not acting:
        raise ValueError(f"seat {seat} does not move at ply {ply}")
      yield game, trace.state(game, *four_dark_policy_inputs(game, history_length))
    if ply < len(actions):
      trace.before(game)
      game.step(int(actions[ply]))
      trace.after(game, int(actions[ply]))


def information_state(game, history_length):
  """由可信驱动调用：重放真实棋局，只保留当前行棋席位的观测序列。"""
  record = judge.record(game)
  states = information_states(record, int(game.turn), history_length, [len(record["actions"])])
  return next(states)


# 约束构建：跟踪每枚初始棋子，把候选集与碰子关系整理成一元、二元约束。
@lru_cache(maxsize=1)
def _combat_masks():
  """按战果返回进攻方、防守方的相容棋种位图：`[战果][己方棋种] -> 对方位图`。"""
  table = np.asarray(combat_outcomes())
  defenders = np.zeros((4, KINDS), dtype=np.int64)
  attackers = np.zeros((4, KINDS), dtype=np.int64)
  for attacker in range(KINDS):
    for defender in range(KINDS):
      outcome = int(table[attacker, defender])
      defenders[outcome, attacker] |= 1 << defender
      attackers[outcome, defender] |= 1 << attacker
  return defenders.tolist(), attackers.tolist()


def _union(table_row, domain):
  result = 0
  kind = 0
  while domain:
    if domain & 1:
      result |= table_row[kind]
    domain >>= 1
    kind += 1
  return result


@dataclass
class Constraints:
  """三家暗子的取值约束。变量编号为 `席位 * 25 + 阵型格序`，本席变量已定。"""

  seat: int
  layout: np.ndarray
  domains: list
  battles: list = field(default_factory=list)
  # 当前仍在盘上的初始棋子编号，按格点索引，空位为 -1。
  piece_at: np.ndarray | None = None
  direction: int = 1


def _mobile_if_movable(owners, seat, allow_pass):
  """计算可动棋种有出路的起点，供无棋可走退场反推身份。"""
  if allow_pass:
    # 退场判定中，任何相邻行营都是出路；队友占据的兵站仍然阻挡。
    owners = np.where(board()["terrain"] == Terrain.CAMP, -1, owners)
  return position_moves(owners, seat)[0].any(axis=1)


def build_constraints(state):
  deployment = np.asarray(board()["deployment_cells"])
  defenders, attackers = _combat_masks()
  domains = [0] * (SEATS * LAYOUT_SIZE)
  piece_at = np.full(CELLS, -1, dtype=np.int64)
  for seat in range(SEATS):
    for slot, cell in enumerate(deployment[seat]):
      piece = seat * LAYOUT_SIZE + slot
      piece_at[cell] = piece
      if seat == state.seat:
        domains[piece] = 1 << int(state.layout[slot])
      else:
        domains[piece] = int(state.supports[0, cell])
  battles = []

  def restrict(piece, mask):
    domains[piece] &= mask

  for ply, event in enumerate(state.events):
    source, target, outcome = int(event[1]), int(event[2]), int(event[3])
    eliminated = int(event[8])
    if source >= 0:
      mover = int(piece_at[source])
      defender = int(piece_at[target]) if outcome != Outcome.QUIET else -1
      # 引擎的候选集已含此前的全部推断；阵亡前最后一次读取即该子的最终候选。
      restrict(mover, int(state.supports[ply, source]) & ~IMMOBILE)
      removed = []
      if defender >= 0:
        restrict(defender, int(state.supports[ply, target]))
        restrict(defender, _union(defenders[outcome], domains[mover]))
        restrict(mover, _union(attackers[outcome], domains[defender]))
        battles.append((mover, defender, outcome))
        if outcome != Outcome.DEFENDER_WINS:
          removed.append(defender)
          # 被吃掉而所属席位没有在这一步退场，说明它不是军旗。
          if not eliminated >> (defender // LAYOUT_SIZE) & 1:
            restrict(defender, ~(1 << Kind.FLAG))
        if outcome != Outcome.ATTACKER_WINS:
          removed.append(mover)
      # 亮旗与退场字段只记录这一步新发生的公开结果。
      disclosed = [seat for seat in range(SEATS) if event[4 + seat] >= 0]
      for piece in removed:
        owner = piece // LAYOUT_SIZE
        if owner in disclosed:
          restrict(piece, 1 << Kind.MARSHAL)
        elif not eliminated >> owner & 1:
          restrict(piece, ~(1 << Kind.MARSHAL))
        piece_at[source if piece == mover else target] = -1
      if piece_at[source] == mover:
        piece_at[target] = mover
        piece_at[source] = -1
      for seat in disclosed:
        restrict(int(piece_at[event[4 + seat]]), 1 << Kind.FLAG)

      # 无棋可走退场：结算后的盘面上，凡是普通子力还能走动的位置只能是地雷或军旗。
      # 被吃子所属席位可能是丢旗退场，这种情形留给重放校验区分。
      for seat in range(SEATS):
        lost_piece = defender >= 0 and defender // LAYOUT_SIZE == seat and defender in removed
        if not eliminated >> seat & 1 or lost_piece:
          continue
        occupancy = np.where(piece_at >= 0, piece_at // LAYOUT_SIZE, -1).astype(np.int16)
        mobile = _mobile_if_movable(occupancy, seat, state.rules["allow_pass"])
        for cell in np.flatnonzero((occupancy == seat) & mobile):
          restrict(int(piece_at[cell]), IMMOBILE)

    # 退场清子等其余变化直接以下一步的公开占位为准。
    after = state.owners[ply + 1]
    occupied = piece_at >= 0
    if np.any(occupied != (after >= 0)) or np.any(
      piece_at[occupied] // LAYOUT_SIZE != after[occupied]
    ):
      cleared = occupied & (after < 0)
      piece_at[cleared] = -1
      occupied = piece_at >= 0
      if np.any(occupied != (after >= 0)) or np.any(
        piece_at[occupied] // LAYOUT_SIZE != after[occupied]
      ):
        raise RuntimeError(f"public piece tracking diverged at ply {ply}")

  for cell in np.flatnonzero(piece_at >= 0):
    piece = int(piece_at[cell])
    if piece // LAYOUT_SIZE != state.seat:
      restrict(piece, int(state.supports[-1, cell]))
  return Constraints(state.seat, state.layout, domains, battles, piece_at, state.direction)


# 采样：按最少候选优先回溯，取值按剩余库存加权，近似各席阵型上的均匀分布。
class _DeadEnd(Exception):
  pass


def _propagate(domains, remaining, assigned, neighbors, pending):
  """把已定棋子的库存与碰子关系传播到其余候选，直到没有新的确定项。"""
  defenders, attackers = _combat_masks()
  while pending:
    piece, kind = pending.pop()
    seat = piece // LAYOUT_SIZE
    if assigned[piece] >= 0:
      if assigned[piece] != kind:
        raise _DeadEnd
      continue
    if not domains[piece] >> kind & 1 or remaining[seat][kind] == 0:
      raise _DeadEnd
    assigned[piece] = kind
    domains[piece] = 1 << kind
    remaining[seat][kind] -= 1
    for other, outcome, attacking in neighbors[piece]:
      if assigned[other] >= 0:
        expected = (
          (assigned[piece], assigned[other]) if attacking else (assigned[other], assigned[piece])
        )
        if not defenders[outcome][expected[0]] >> expected[1] & 1:
          raise _DeadEnd
        continue
      domains[other] &= (defenders if attacking else attackers)[outcome][kind]

    begin = seat * LAYOUT_SIZE
    free = [p for p in range(begin, begin + LAYOUT_SIZE) if assigned[p] < 0]
    available = sum(1 << k for k in range(KINDS) if remaining[seat][k])
    for other in free:
      domains[other] &= available
    # 候选变化可能波及邻居所在的其他席位，统一检查所有未定棋子。
    for other in range(len(domains)):
      if assigned[other] >= 0:
        continue
      domain = domains[other]
      if domain == 0:
        raise _DeadEnd
      if domain & (domain - 1) == 0:
        pending.append((other, domain.bit_length() - 1))
    for k in range(KINDS):
      need = remaining[seat][k]
      if not need:
        continue
      holders = [p for p in free if domains[p] >> k & 1]
      if len(holders) < need:
        raise _DeadEnd
      if len(holders) == need:
        pending.extend((p, k) for p in holders)


def _initial_assignment(constraints):
  """每手只传播一次已知身份；各采样分支共用邻接表，只复制可变的分配状态。"""
  neighbors = [[] for _ in range(PIECES)]
  for mover, defender, outcome in constraints.battles:
    neighbors[mover].append((defender, outcome, True))
    neighbors[defender].append((mover, outcome, False))
  domains = list(constraints.domains)
  remaining = [list(INVENTORY) for _ in range(SEATS)]
  assigned = [-1] * PIECES
  own = constraints.seat * LAYOUT_SIZE
  pending = [(own + slot, int(kind)) for slot, kind in enumerate(constraints.layout)]
  pending += [
    (piece, domain.bit_length() - 1)
    for piece, domain in enumerate(domains)
    if domain and domain & (domain - 1) == 0
  ]
  try:
    _propagate(domains, remaining, assigned, neighbors, pending)
  except _DeadEnd:
    return None
  return neighbors, (domains, remaining, assigned)


def _copy_assignment(domains, remaining, assigned):
  return list(domains), [list(row) for row in remaining], list(assigned)


def sample_layouts(constraints, rng, *, node_limit=DEFAULT_NODE_LIMIT, prior=None):
  """抽取一组满足全部约束的四席阵型；预算内无解时返回 None。

  `prior` 是 `[席位 * 25 + 阵型格序, 棋种]` 的正权重，乘在库存权重上，用来表达布阵偏好。
  """
  return _sample_layout(_initial_assignment(constraints), rng, prior, node_limit)


def _sample_layout(initial, rng, prior, node_limit=DEFAULT_NODE_LIMIT):
  if initial is None:
    return None
  neighbors, root = initial
  budget = node_limit

  def search(domains, remaining, assigned):
    nonlocal budget
    free = [piece for piece in range(PIECES) if assigned[piece] < 0]
    if not free:
      return assigned
    # 阵型最多一百枚棋，直接保留最小域的棋子，避免每个回溯节点创建 NumPy 数组。
    smallest = min(domains[piece].bit_count() for piece in free)
    tied = [piece for piece in free if domains[piece].bit_count() == smallest]
    piece = tied[rng.integers(len(tied))]
    seat = piece // LAYOUT_SIZE
    kinds = [kind for kind in range(KINDS) if domains[piece] >> kind & 1]
    weights = np.array([remaining[seat][kind] for kind in kinds], dtype=np.float64)
    if prior is not None:
      weights = weights * prior[piece, kinds]
    # Gumbel 排序等价于按权重不放回抽样，依次作为回溯的尝试顺序。
    order = np.argsort(-(np.log(weights) + rng.gumbel(size=len(kinds))))
    for index in order:
      if budget <= 0:
        return None
      budget -= 1
      trial = _copy_assignment(domains, remaining, assigned)
      try:
        _propagate(*trial, neighbors, [(piece, kinds[index])])
        result = search(*trial)
      except _DeadEnd:
        continue
      if result is not None or budget <= 0:
        return result
    raise _DeadEnd

  try:
    result = search(*root)
  except _DeadEnd:
    return None
  if result is None:
    return None
  return np.asarray(result, dtype=np.uint8).reshape(SEATS, LAYOUT_SIZE)


# 相容性校验：采样世界必须让本席看到与真实对局逐步相同的事件和最终观测。
def replay_world(state, layouts):
  """在采样阵型上重放公开棋谱。与本席观测一致时返回该世界的棋局，否则返回 None。"""
  try:
    game = _new_game(layouts, state.first, state.direction, state.rules)
    # 即使两枚己子都已阵亡，本席仍然知道它们在初始阵型中的身份。
    if not np.array_equal(layouts[state.seat], state.layout):
      return None
    for begin in range(0, len(state.actions), MAX_HISTORY):
      chunk = state.actions[begin : begin + MAX_HISTORY]
      for action in chunk:
        game.step(int(action))
      # 最后一段由下方完整观测一并验收，前面的整段历史仍逐段比对。
      if begin + len(chunk) < len(state.actions):
        view = judge.observe_for(game, state.seat, history_limit=MAX_HISTORY)
        if not np.array_equal(view["history"], state.events[begin : begin + len(chunk)]):
          return None
  except ValueError:
    return None
  view = judge.observe_for(game, state.seat, history_limit=MAX_HISTORY)
  tail = min(len(state.actions), MAX_HISTORY)
  if tail and not np.array_equal(view["history"][-tail:], state.events[-tail:]):
    return None
  if view.keys() != state.final.keys():
    return None
  if any(not np.array_equal(view[key], state.final[key]) for key in view):
    return None
  return game


@dataclass
class WorldSample:
  games: list
  attempts: int
  unsolved: int
  rejected: int
  # 学习信念没能凑满时，由规则采样补上的世界数。
  fallback: int = 0

  def record(self, state, layouts):
    """两种采样使用相同的重放验收和尝试次数口径。"""
    self.attempts += 1
    if layouts is None:
      self.unsolved += 1
      return
    game = replay_world(state, layouts)
    if game is None:
      self.rejected += 1
    else:
      self.games.append(game)


def sample_worlds(state, count, rng, *, max_attempts=None, prior=None):
  """抽取至多 `count` 个与本席信息相容的完整棋局，并统计求解与校验的失败次数。"""
  initial = _initial_assignment(build_constraints(state))
  result = WorldSample([], 0, 0, 0)
  _fill_rule_worlds(state, initial, result, count, rng, max_attempts=max_attempts, prior=prior)
  return result


def _fill_rule_worlds(state, initial, result, count, rng, *, max_attempts=None, prior=None):
  """按剩余缺额分配规则采样预算，原地追加验收结果。"""
  start = len(result.games)
  limit = 4 * (count - start) if max_attempts is None else max_attempts
  stop = result.attempts + limit
  while len(result.games) < count and result.attempts < stop:
    result.record(state, _sample_layout(initial, rng, prior))
  return len(result.games) - start


# 学习信念：把信息状态整理成信念网络的棋子输入，再按网络的条件分布逐枚确定暗子。
@lru_cache(maxsize=2 * SEATS)
def belief_frame(seat, direction):
  """返回 `seat` 视角下的解码顺序和碰子编号。

  第一项按解码顺序列出其余三席的绝对棋子编号：席位按模型视角从下一席到上一席，
  席内从大本营一排向前，先定军旗和地雷所在的后排。第二项给每枚绝对棋子在碰子编码
  中的编号，暗子用解码序号，本席棋子排在其后。
  """
  cells = four_dark_model_cells(seat, direction)
  deployment = np.asarray(board()["deployment_cells"]).astype(np.int64)
  index = np.empty(PIECES, dtype=np.int64)
  for owner in range(SEATS):
    relative = (owner - seat) % SEATS
    if direction != 1:
      relative = -relative % SEATS
    # 模型视角下该席的阵位就是 canonical 第 relative 席的部署格。
    home = cells[deployment[owner]]
    slot = np.searchsorted(deployment[relative], home)
    if not np.array_equal(deployment[relative][slot], home):
      raise RuntimeError("deployment cells do not map onto the model frame")
    pieces = owner * LAYOUT_SIZE + np.arange(LAYOUT_SIZE)
    if relative == 0:
      index[pieces] = HIDDEN + slot
    else:
      index[pieces] = (relative - 1) * LAYOUT_SIZE + LAYOUT_SIZE - 1 - slot
  return np.argsort(index)[:HIDDEN], index


def belief_inputs(state, constraints):
  """整理 `AtaraxosBeliefNet` 的棋子输入，各项按 `belief_frame` 的解码顺序排列。"""
  from .networks import BELIEF_BATTLE_CODES, BELIEF_BATTLES

  order, index = belief_frame(state.seat, state.direction)
  position = np.full(PIECES, -1, dtype=np.int64)
  occupied = np.flatnonzero(constraints.piece_at >= 0)
  position[constraints.piece_at[occupied]] = four_dark_model_cells(state.seat, state.direction)[
    occupied
  ]

  seen = [[] for _ in range(PIECES)]
  for mover, defender, outcome in constraints.battles:
    seen[mover].append((outcome - 1) * PIECES + index[defender])
    seen[defender].append((outcome + 2) * PIECES + index[mover])
  battles = np.full((HIDDEN, BELIEF_BATTLES), BELIEF_BATTLE_CODES, dtype=np.int16)
  for row, piece in enumerate(order):
    recent = seen[piece][-BELIEF_BATTLES:]
    battles[row, : len(recent)] = recent
  return {
    "cells": position[order].astype(np.int16),
    "domains": np.asarray(constraints.domains, dtype=np.uint16)[order],
    "battles": battles,
  }


class BeliefSampler:
  """按信念网络的条件分布逐枚确定暗子，签名与 `sample_worlds` 相同。

  每确定一枚就做一次约束传播，候选之外的棋种不参与归一化。网络概率与按剩余库存加权的
  分布以 `mix` 混合，任何相容世界都保留非零概率。走进死路时在当前棋子上换一个棋种
  重试，仍无解的世界计入 `unsolved`。规则采样复用初始约束补齐缺额，补入的世界计入 `fallback`。
  """

  def __init__(self, model, device="cpu", *, mix=0.05, temperature=1.0, precision="fp32"):
    if not 0 <= mix <= 1 or temperature <= 0:
      raise ValueError("require mix in [0, 1] and a positive temperature")
    validate_inference_precision(device, precision)
    self.model = model
    self.device = device
    self.precision = precision
    self.mix = mix
    self.temperature = temperature
    self.history_length = model.history_length

  @classmethod
  def load(cls, path, device="cpu", **options):
    from .agent import load_belief_model

    return cls(load_belief_model(path, device)[0], device, **options)

  def _encode(self, state, constraints):
    import torch

    from .agent import tensor_observation

    observation = {key: value[None] for key, value in state.observation.items()}
    observation = tensor_observation(
      fit_history(observation, self.model.history_length), self.device
    )
    pieces = {
      key: torch.as_tensor(value[None].astype(np.int64), device=self.device)
      for key, value in belief_inputs(state, constraints).items()
    }
    return self.model.encode(observation, pieces)

  def _decode(self, initial, order, encoded, size, rng):
    """并行解码 `size` 个世界，返回每个世界的四席阵型；无解的位置为 None。"""
    import torch

    if initial is None:
      return [None] * size
    neighbors, root = initial
    worlds = [root] * size  # 每次试填前复制，初始状态始终只读。
    memory, tokens = (value.expand(size, -1, -1) for value in encoded)
    previous = torch.full((size,), KINDS, device=self.device)
    caches = [None] * len(self.model.blocks)
    for step, piece in enumerate(order):
      piece = int(piece)
      seat = piece // LAYOUT_SIZE
      logits = self.model.next_logits(memory, tokens, previous, step, caches)
      logits = logits.double().cpu().numpy() / self.temperature
      chosen = np.zeros(size, dtype=np.int64)
      for row, world in enumerate(worlds):
        if world is None:
          continue
        domains, remaining, assigned = world
        if assigned[piece] >= 0:
          chosen[row] = assigned[piece]
          continue
        kinds = [k for k in range(KINDS) if domains[piece] >> k & 1 and remaining[seat][k]]
        scores = logits[row, kinds]
        learned = np.exp(scores - scores.max())
        stock = np.array([remaining[seat][k] for k in kinds], dtype=np.float64)
        weights = (1 - self.mix) * learned / learned.sum() + self.mix * stock / stock.sum()
        # Gumbel 排序等价于按权重不放回抽样，依次作为死路时的重试顺序。
        with np.errstate(divide="ignore"):
          attempts = np.argsort(-(np.log(weights) + rng.gumbel(size=len(kinds))))
        worlds[row] = None
        for attempt in attempts:
          trial = _copy_assignment(domains, remaining, assigned)
          try:
            _propagate(*trial, neighbors, [(piece, kinds[attempt])])
          except _DeadEnd:
            continue
          worlds[row] = trial
          chosen[row] = kinds[attempt]
          break
      previous = torch.as_tensor(chosen, device=self.device)
    return [
      None if world is None else np.asarray(world[2], dtype=np.uint8).reshape(SEATS, LAYOUT_SIZE)
      for world in worlds
    ]

  def __call__(self, state, count, rng, *, max_attempts=None):
    import torch

    constraints = build_constraints(state)
    initial = _initial_assignment(constraints)
    order, _ = belief_frame(constraints.seat, constraints.direction)
    limit = 4 * count if max_attempts is None else max_attempts
    result = WorldSample([], 0, 0, 0)
    # 编码与逐枚解码都在同一精度下前向，评分取出后按 float64 归一化。
    with torch.inference_mode(), inference_autocast(self.device, self.precision):
      encoded = self._encode(state, constraints)
      while len(result.games) < count and result.attempts < limit:
        size = min(count - len(result.games), limit - result.attempts)
        for layouts in self._decode(initial, order, encoded, size, rng):
          result.record(state, layouts)

    # 网络把概率压在不相容的取值上时会凑不满，余下的世界交给规则采样，搜索不至于空手而回。
    result.fallback = _fill_rule_worlds(state, initial, result, count, rng)
    return result


# 子力威胁：不推演，只看对手下一手能不能吃掉本席的子，按候选集与世界频次取期望。
@lru_cache(maxsize=1)
def _material_exchange():
  """`[进攻方棋种, 防守方棋种] -> 防守方队伍的子力净变化`，连同全队开局子力。

  在函数里导入：`rewards` 会顺带拉起 torch，而只用规则裁判的工具不该为此付代价。
  """
  from .heuristics import exchange_values
  from .rewards import FOUR_DARK_PIECE_WORTH, FOUR_DARK_TEAM_WORTH

  table = -np.asarray(exchange_values(FOUR_DARK_PIECE_WORTH), dtype=np.float64)
  return table, float(FOUR_DARK_TEAM_WORTH)


def _kind_counts(worlds):
  """这批世界上各格的棋种频次，形状 `[格数, 棋种]`。空格在任何世界里都是空的。"""
  counts = np.zeros((CELLS, KINDS), dtype=np.int64)
  for game in worlds:
    pieces = judge.snapshot(game)["board"][:, 1]
    cells = np.flatnonzero(pieces >= 0)
    np.add.at(counts, (cells, pieces[cells]), 1)
  return counts


def _worst_threat(owners, kinds, counts, attackers, seat, table):
  """走完一手之后，本席棋子在对手下一手里最坏的期望子力损失。"""
  mine = np.flatnonzero((owners == seat) & (kinds >= 0))
  worst = 0.0
  if not mine.size:
    return worst
  for enemy in range(SEATS):
    if enemy % 2 == seat % 2:
      continue
    held = np.flatnonzero(owners == enemy)
    if not held.size:
      continue
    plain, sapper = (np.asarray(moves) for moves in position_moves(owners, enemy))
    for target in mine:
      defender = int(kinds[target])
      # 地雷和军旗被吃本来就只能发生在对手主动碰它的时候，不算本席送子。
      if IMMOBILE >> defender & 1:
        continue
      loss = np.minimum(table[:, defender], 0.0)
      for source in held[np.flatnonzero(sapper[held, target])]:
        # 走得通 plain 的格子谁都能来，只走得通 sapper 的那条路只有工兵拐得过去。
        allowed = attackers if plain[source, target] else _SAPPER_ONLY
        total = counts[source].sum()
        if not total:
          continue
        # 不按能动的棋种归一：地雷和军旗压根不会出来吃人，那部分概率就是「没有威胁」。
        worst = min(worst, float((counts[source] * allowed) @ loss / total))
  return worst


def candidate_material_risk(state, actions, worlds):
  """每个候选走完之后，本席最坏的期望子力损失，除以全队开局子力。

  只读本席观测与已验收的假想世界：落点和我方各子的位置来自本席观测，敌子的棋种分布
  取这批世界上的频次——世界本身已经满足候选集与库存，不必再查一次候选位图。对手只会用
  吃得划算的棋种动手，所以亏的那些棋种不计入期望；诈唬于是只按本席押上去的那枚子计价，
  拿排长去唬人最多记 2/228。

  返回值小于等于零，零表示没有敌子够得着本席任何一枚子。吃子走法按吃成了估算，
  落点换成本席的棋子；吃不成的那一支由推演本身去算。
  """
  rotation = np.asarray(board()["rotations"][state.seat], dtype=np.int64)
  table, team_worth = _material_exchange()
  counts = _kind_counts(worlds)
  # 世界已经按候选集与库存解出来了，所以棋种频次本身就是候选集之内的分布。
  attackers = np.ones(KINDS, dtype=bool)
  attackers[[Kind.MINE, Kind.FLAG]] = False
  owners = np.asarray(state.final["cells"][:, 1], dtype=np.int16)
  kinds = np.asarray(state.final["cells"][:, 2], dtype=np.int16)

  risks = np.zeros(len(actions), dtype=np.float64)
  for index, action in enumerate(actions):
    action = int(action)
    if not 0 <= action < CELLS * CELLS:
      continue
    source, target = divmod(action, CELLS)
    source, target = int(rotation[source]), int(rotation[target])
    moved_owners, moved_kinds = owners.copy(), kinds.copy()
    moved_owners[target], moved_kinds[target] = state.seat, kinds[source]
    moved_owners[source], moved_kinds[source] = -1, -1
    risks[index] = _worst_threat(moved_owners, moved_kinds, counts, attackers, state.seat, table)
  return risks / team_worth


def _default_temperature(temperature, greedy):
  """没有显式给温度时跟随 `greedy`：取首选为 0，按分布抽样为 1。"""
  return (0.0 if greedy else 1.0) if temperature is None else float(temperature)


# 搜索：每个候选走法在同一批世界上强制执行，随后四席都按行棋网络模拟。
def _policy_logits(values, log_prior, log_magnet, network_kl, magnet_kl):
  """追加采样的分差与最终选招使用同一份正则化评分。"""
  if network_kl < 0 or magnet_kl < 0 or network_kl + magnet_kl <= 0:
    raise ValueError("KL coefficients must be nonnegative with a positive sum")
  return (values + magnet_kl * log_magnet + network_kl * log_prior) / (network_kl + magnet_kl)


def updated_policy(values, log_prior, log_magnet, *, network_kl, magnet_kl):
  """磁镜像下降的单步闭式解：argmax <q, π> - α KL(π, ρ) - β KL(π, π_θ)。"""
  return softmax(_policy_logits(values, log_prior, log_magnet, network_kl, magnet_kl))


def _outcome_value(value, draw_value):
  """把网络价值输出换成行棋席位所在队伍的期望得分。"""
  value = np.asarray(value, dtype=np.float64)
  if value.ndim == 1:
    return value
  probabilities = np.exp(value - value.max(axis=1, keepdims=True))
  probabilities /= probabilities.sum(axis=1, keepdims=True)
  return probabilities[:, 2] - probabilities[:, 0] + draw_value * probabilities[:, 1]


def enemy_pieces(state):
  """场上两家敌席还剩多少枚棋子。队友与本席不计。

  `owners` 是绝对席位编号，空格为 -1；四席按奇偶分队，所以异奇偶的就是敌方。
  """
  owners = np.asarray(state.final["cells"][:, 1])
  return int(((owners >= 0) & (owners % 2 != state.seat % 2)).sum())


def staged_network_kl(pieces, network_kl, crowded_kl, crowded_pieces, settled_pieces):
  """按敌方存子数调整网络 KL 系数。

  两端使用固定值，区间内按对数插值。`crowded_kl` 为零时全程使用 `network_kl`。
  """
  if not crowded_kl:
    return network_kl
  if pieces >= crowded_pieces:
    return crowded_kl
  if pieces <= settled_pieces:
    return network_kl
  share = (crowded_pieces - pieces) / (crowded_pieces - settled_pieces)
  return crowded_kl * (network_kl / crowded_kl) ** share


def _search_weight(values, beta, variance_scale):
  """按候选跨世界均值之间的方差调节搜索权重。scale 是权重回到 beta 时的方差。"""
  if variance_scale == 0:
    return beta
  variance = float(np.var(values))
  return beta * (0.5 + 1.5 * variance / (variance + 2 * variance_scale))


WORLD_BUDGETS = ("fixed", "early-stop", "prune-reallocate")


def _raptor_needs_more(logits, values, scale, candidates, prior_choice):
  """首批推翻网络首选，且前两手的分差不超过一个配对标准误时追加一次。"""
  count = values.shape[1]
  if count < 2 or scale == 0:
    return False
  first, second = np.argsort(-logits, kind="stable")[:2]
  if candidates[first] == prior_choice:
    return False

  # 先验和静态子力项在各世界间固定，只有同一世界内两手的推演差贡献方差。
  paired = values[first] - values[second]
  return logits[first] - logits[second] <= scale * paired.std(ddof=1) / np.sqrt(count)


def _competitive_candidates(values, prior_bonus, beta, variance_scale):
  """用同一世界下的分差估计标准误，保留与首选得分接近的候选。"""
  means = values.mean(axis=1)
  weight = _search_weight(means, beta, variance_scale)
  scores = weight * means + prior_bonus
  leader = scores.argmax()
  paired_sd = (values[leader] - values).std(axis=1, ddof=1)
  margin = 2 * weight * np.maximum(paired_sd, 0.02) / np.sqrt(values.shape[1])
  return scores[leader] - scores <= margin


def _ongoing_exchanges(rows, ids, offsets):
  """近四手连续交战，或当前席能回吃刚交战的落点；只查询本席可见信息。"""
  history = rows["history"][:, -4:]
  quiet = rows["global"][:, 3]
  if not history.shape[1]:
    return np.zeros(len(quiet), dtype=bool)
  frequent = (history[:, :, 3] > 0).sum(axis=1) >= 2
  targets = history[:, -1, 2].clip(0, CELLS - 1)
  owners = rows["cells"][np.arange(len(targets)), targets, 1]
  # canonical 下本席为 0，两家敌席为 1、3。特殊动作不能算作吃子。
  can_capture = (ids >= 0) & (ids < CELLS * CELLS)
  same_target = ids % CELLS == np.repeat(targets, np.diff(offsets))
  recapture = np.logical_or.reduceat(can_capture & same_target, offsets[:-1])
  return ((quiet <= 1) & frequent) | ((quiet == 0) & (owners >= 0) & (owners % 2 == 1) & recapture)


def _combat_strata(state, actions):
  """按先验从高到低找出战果不确定的候选，返回绝对目标格与棋种对应的战果。"""
  rotation = board()["rotations"][state.seat]
  table = combat_outcomes()
  strata = []
  for action in actions:
    if not 0 <= action < CELLS * CELLS:
      continue
    source, target = divmod(int(action), CELLS)
    source, target = rotation[source], rotation[target]
    domain = int(state.supports[-1, target])
    if domain.bit_count() < 2:
      continue
    kind = state.final["cells"][source, 2]
    results = table[kind].copy()
    # 夺旗与普通吃子可能有相同的战斗结果，但夺旗会让整席退场。
    results[Kind.FLAG] = 0
    if len({results[k] for k in range(KINDS) if domain >> k & 1}) > 1:
      strata.append((target, results))
  return strata


def _select_worlds(games, count, strata, rng):
  """只读取重放验收后的假想世界。按候选战果排序后，随机起点等距选取。"""
  size = len(games)
  if size <= count:
    return games

  # 先打乱相同战果的世界，避免规则补样总排在组尾。每个世界的入选概率均为 count / size。
  def key(game):
    pieces = judge.snapshot(game)["board"][:, 1]
    return tuple(results[pieces[target]] for target, results in strata)

  ordered = sorted((games[i] for i in rng.permutation(size)), key=key)
  indices = (np.arange(count) * size + rng.integers(size)) // count
  return [ordered[i] for i in indices]


class SearchPolicy:
  """在冻结的行棋网络上做一步搜索更新。

  `belief` 的签名与 `sample_worlds(state, count, rng)` 相同。默认用规则相容的近似均匀
  采样，对应论文消融中的均匀信念基线；传入 `BeliefSampler` 则改用学习的信念网络。
  """

  needs_information_state = True

  def __init__(
    self,
    policy,
    *,
    rollouts=256,
    depth=16,
    worlds=16,
    network_kl=0.05,
    crowded_network_kl=0.0,
    crowded_pieces=49,
    settled_pieces=42,
    magnet_kl=0.002,
    prior_floor=0.0,
    max_candidates=16,
    rollout_temperature=None,
    draw_value=0.0,
    search_beta=1.0,
    beta_variance_scale=0.0,
    exchange_extension=0,
    quiet_prior_threshold=0.0,
    batch_size=1024,
    greedy=True,
    belief=None,
    stratify=False,
    world_budget="fixed",
    raptor=False,
    opponent_oracle=0.0,
    material_weight=0.0,
    material_filter=0.0,
    record_values=False,
  ):
    if rollouts < 1 or depth < 1 or worlds < 1 or max_candidates < 1 or batch_size < 1:
      raise ValueError("search budgets must be positive")
    if not 0 <= opponent_oracle <= 1:
      raise ValueError("opponent oracle rate must be between zero and one")
    if not all(np.isfinite(x) and x >= 0 for x in (search_beta, beta_variance_scale)):
      raise ValueError("search beta and variance scale must be finite and nonnegative")
    if not all(np.isfinite(x) and x >= 0 for x in (material_weight, material_filter)):
      raise ValueError("material weight and filter must be finite and nonnegative")
    if not np.isfinite(crowded_network_kl) or crowded_network_kl < 0:
      raise ValueError("crowded network KL must be finite and nonnegative")
    if crowded_network_kl and network_kl <= 0:
      # 两端都要取对数，残局那一端是零就没法插值了。
      raise ValueError("staged network KL needs a positive network_kl at the settled end")
    if crowded_network_kl and not crowded_pieces > settled_pieces >= 0:
      raise ValueError("crowded_pieces must exceed settled_pieces, which must be nonnegative")
    if exchange_extension < 0:
      raise ValueError("exchange extension must be nonnegative")
    if not 0 <= quiet_prior_threshold <= 1:
      raise ValueError("quiet prior threshold must be between zero and one")
    if world_budget not in WORLD_BUDGETS:
      raise ValueError(f"unknown world budget: {world_budget}")
    if raptor and world_budget != "fixed":
      raise ValueError("--raptor requires --world-budget fixed")
    self.world_budget = world_budget
    self.raptor = raptor
    # 诊断用：把每个候选的搜索估值一并记进 statistics。默认关着，免得长跑时把它们一路攒在内存里。
    self.record_values = bool(record_values)
    self.stratify = stratify
    self.search_beta = search_beta
    self.beta_variance_scale = beta_variance_scale
    self.exchange_extension = exchange_extension
    self.quiet_prior_threshold = quiet_prior_threshold
    self.policy = policy
    self.name = f"search({policy.name})"
    # 信念网络的历史窗口可以比行棋网络长，驱动按两者中较长的一个整理观测。
    self.history_length = max(policy.history_length, getattr(belief, "history_length", 0))
    self.rollouts = rollouts
    self.depth = depth
    self.worlds = worlds
    self.network_kl = network_kl
    self.crowded_network_kl = float(crowded_network_kl)
    self.crowded_pieces = int(crowded_pieces)
    self.settled_pieces = int(settled_pieces)
    self.magnet_kl = magnet_kl
    self.prior_floor = prior_floor
    self.max_candidates = max_candidates
    # 默认跟随 `greedy`：实战取首选时续走也取首选；显式给了温度就按给的来。
    self.rollout_temperature = _default_temperature(rollout_temperature, greedy)
    self.draw_value = draw_value
    self.batch_size = batch_size
    self.greedy = greedy
    self.belief = belief or sample_worlds
    self.opponent_oracle = float(opponent_oracle)
    # 子力威胁：`material_weight` 把它按自己的单位加进评分，`material_filter` 拿它淘汰候选。
    self.material_weight = float(material_weight)
    self.material_filter = float(material_filter)
    self.statistics = []

  def _root(self, state, logits):
    """返回根局面各合法走法的网络对数概率与磁铁先验。"""
    import torch

    from .move_train import source_uniform_log_prior

    count = len(state.model_actions)
    if logits is None:
      offsets = np.array([0, count])
      batched = {key: value[None] for key, value in state.observation.items()}
      _, padded, _ = self.policy.predict(batched, state.model_actions, offsets)
      logits = padded[0, :count]
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (count,):
      raise ValueError("expected one root logit per legal action")
    log_prior = logits - logits.max()
    log_prior -= np.log(np.exp(log_prior).sum())
    legal = torch.as_tensor(state.model_actions[None].astype(np.int64))
    remaining = state.observation.get("pass_remaining")
    log_magnet = source_uniform_log_prior(
      legal,
      torch.float64,
      pass_remaining=None if remaining is None else torch.as_tensor(remaining[None]),
    )[0].numpy()
    return log_prior, log_magnet

  def _rollout(self, state, games, forced, rng, *, revealed=None):
    """强制首步后模拟到指定深度，返回每局对本席队伍的估值。"""
    batch = judge.batch_from_games(games)
    forced = np.asarray(forced, dtype=np.int32)
    batch.step(forced, canonical=True)
    oracle = None if revealed is None else _OpponentOracle.at_root(state, forced, revealed)
    return self._simulate(
      state, batch, len(games), rng, self.depth, self.exchange_extension, oracle
    )

  def _simulate(self, state, batch, size, rng, depth, extension, oracle=None):
    """从已走过首手的批量局面续走。仅在首次截断时为未结束的交换延长一次。"""
    team = state.seat % 2
    leaf = np.zeros(size)
    for step in range(depth):
      observation = batch.observe(history_limit=self.policy.history_length, canonical=True)
      active = np.flatnonzero(observation["global"][:, 4] == 0)
      if not active.size:
        break
      ids, offsets = batch.legal_actions(canonical=True)
      rows, row_ids, row_offsets = select_rows(observation, ids, offsets, active)
      # canonical 首席编号是绝对首席减去行棋席位，据此认出各行轮到谁。
      actor = (state.first - observation["global"][active, 11]) % SEATS
      if oracle is not None:
        rows = oracle.rewrite(rows, active, actor)
      # 逆时针对局按模型约定镜像输入，落子仍用裁判的原动作编号。
      model_rows, model_ids = four_dark_batch_policy_inputs(rows, row_ids, state.direction)
      _, logits, value = self.policy.predict(model_rows, model_ids, row_offsets)
      padded = pad_legal(row_ids, row_offsets)
      at_leaf = step == depth - 1
      if at_leaf:
        sign = np.where(actor % 2 == team, 1.0, -1.0)
        leaf[active] = sign * _outcome_value(value, self.draw_value)
        if not extension:
          break
        if self.policy.history_length < SEATS:
          # 延长条件固定看最近一轮，不改变短历史权重收到的模型输入。
          history = batch.observe(history_limit=SEATS, canonical=True)["history"]
          rows = {**rows, "history": history[active]}
        selected = np.flatnonzero(_ongoing_exchanges(rows, row_ids, row_offsets))
        if not len(selected):
          break
        # 只复制需要续走的路径；每个世界最后仍只计入一次根节点估值。
        extended = active[selected]
        branch = judge.fork(batch, extended)
        logits, padded = logits[selected], padded[selected]
        oracle = None if oracle is None else oracle.select(extended)
      logits = logits.astype(np.float64)
      if self.rollout_temperature > 0:
        logits = logits / self.rollout_temperature + rng.gumbel(size=logits.shape)
      moves = padded[np.arange(len(logits)), logits.argmax(axis=1)]
      if at_leaf:
        if oracle is not None:
          oracle.advance(np.arange(len(extended)), moves, actor[selected])
        branch.step(moves.astype(np.int32), canonical=True)
        leaf[extended] = self._simulate(state, branch, len(extended), rng, extension, 0, oracle)
        if self.statistics:
          record = self.statistics[-1]
          record["extended"] = record.get("extended", 0) + len(extended)
        break
      if oracle is not None:
        oracle.advance(active, moves, actor)
      actions = np.full(size, NO_ACTION, dtype=np.int32)
      actions[active] = moves
      batch.step(actions, canonical=True)

    result = batch.observe(history_limit=0)["global"]
    winner = result[:, 5]
    terminal = np.where(winner < 0, self.draw_value, np.where(winner == team, 1.0, -1.0))
    return np.where(result[:, 4] != 0, terminal, leaf)

  def distribution(self, state, rng, *, root_logits=None):
    """返回全部合法走法上的出手分布，以及这一步的搜索记录。

    可复用同一观测上按 `state.model_actions` 排列的原始 logits。只剩一个候选时全部概率落在该走法上，
    没有抽到相容世界时退回网络先验；未进入候选的走法概率为零。
    """
    started = perf_counter()
    log_prior, log_magnet = self._root(state, root_logits)
    prior = np.exp(log_prior)
    order = np.argsort(-prior)[: self.max_candidates]
    ranked = order[prior[order] >= min(self.prior_floor, prior[order[0]])]
    candidates = np.sort(ranked)
    prior_choice = candidates[prior[candidates].argmax()]
    network_kl = self.network_kl
    record = {"ply": len(state.actions), "legal": len(prior), "candidates": len(candidates)}
    if self.crowded_network_kl:
      pieces = enemy_pieces(state)
      network_kl = staged_network_kl(
        pieces, self.network_kl, self.crowded_network_kl, self.crowded_pieces, self.settled_pieces
      )
      record.update(enemy_pieces=pieces, network_kl=float(network_kl))
    self.statistics.append(record)

    def finish(probabilities, searched):
      record.update(seconds=perf_counter() - started, searched=searched)
      return probabilities, record

    if len(candidates) == 1:
      return finish(np.eye(len(prior))[candidates[0]], False)
    if self.quiet_prior_threshold and prior[order[0]] >= self.quiet_prior_threshold:
      # 开局未交战或最近一轮没有碰子，且网络最看好的两步都走向空格。
      info = state.observation
      moves = state.model_actions[order[:2]]
      quiet = info["global"][3] >= min(SEATS, len(state.actions))
      if quiet and np.all((moves >= 0) & (moves < CELLS * CELLS)):
        if np.all(info["cells"][moves % CELLS, 1] < 0):
          record["quiet_skip"] = True
          return finish(prior, False)
    per_action = max(1, self.rollouts // len(candidates))
    count = min(self.worlds, per_action)
    strata = (
      _combat_strata(state, state.step_actions[ranked]) if self.stratify and count > 1 else []
    )
    record.update(
      worlds=0,
      pool_size=0,
      attempts=0,
      unsolved=0,
      rejected=0,
      fallback=0,
      rollouts=0,
      uncertain_attacks=len(strata),
      stratified=False,
    )

    def draw(size):
      sample = self.belief(state, 2 * size if strata else size, rng)
      record["pool_size"] += len(sample.games)
      for key in ("attempts", "unsolved", "rejected", "fallback"):
        record[key] += getattr(sample, key)
      record["stratified"] |= bool(strata and len(sample.games) > size)
      return _select_worlds(sample.games, size, strata, rng) if strata else sample.games

    worlds = draw(count)
    if not worlds:
      return finish(prior, False)

    def evaluate(active, batch):
      # 每个候选用相同的世界、相同的排列，允许跨推理批次比较成对分差。
      games = batch * len(active)
      forced = np.repeat(state.step_actions[active], len(batch))
      # 开挂与否按世界定，不按行抽，候选之间仍然是同一组世界的成对比较。
      flags = _oracle_flags(len(batch), self.opponent_oracle)
      revealed = None if flags is None else np.tile(flags, len(active))
      values = np.concatenate(
        [
          self._rollout(
            state,
            games[i : i + self.batch_size],
            forced[i : i + self.batch_size],
            rng,
            **({} if revealed is None else {"revealed": revealed[i : i + self.batch_size]}),
          )
          for i in range(0, len(games), self.batch_size)
        ]
      )
      record["rollouts"] += len(games)
      return values.reshape(len(active), len(batch))

    def assess_material(active, batch):
      risks = candidate_material_risk(state, state.step_actions[active], batch)
      record["material_spread"] = float(np.ptp(risks))
      return risks

    record["worlds"] = len(worlds)
    material = np.zeros(len(prior))
    if self.material_weight or self.material_filter or self.record_values:
      material[candidates] = assess_material(candidates, worlds)
    if self.material_filter:
      # 只淘汰比最安全的候选还差一个门槛的走法，最安全的那一手永远留着。
      risks = material[candidates]
      keep = risks >= risks.max() - self.material_filter
      record["material_dropped"] = int(len(candidates) - keep.sum())
      candidates = candidates[keep]
      record["candidates"] = len(candidates)
      if len(candidates) == 1:
        return finish(np.eye(len(prior))[candidates[0]], False)
      # 候选少了，省下的推演分给留下来的。
      per_action = max(1, self.rollouts // len(candidates))

    if self.raptor or (self.world_budget == "fixed" and self.rollout_temperature == 0):
      # Raptor 的统计单位是世界，同一世界的重复续走不能当作独立样本。
      values = evaluate(candidates, worlds)
    elif self.world_budget == "fixed":
      if strata and per_action % len(worlds):
        rng.shuffle(worlds)
      batch = [worlds[i % len(worlds)] for i in range(per_action)]
      values = evaluate(candidates, batch)
    else:
      if strata and len(worlds) > 4:
        # 分层输出按战果排序，先打乱，避免前四个世界只代表一端。
        rng.shuffle(worlds)
      bonus = network_kl * log_prior + self.magnet_kl * log_magnet
      candidates, values = self._allocate_worlds(
        candidates, worlds, count, bonus, draw, evaluate, record
      )

    def estimate(samples):
      q = samples.mean(axis=1)
      beta = _search_weight(q, self.search_beta, self.beta_variance_scale)
      # 子力项的单位是全队子力，不随推演权重缩放。
      logits = _policy_logits(
        beta * q + self.material_weight * material[candidates],
        log_prior[candidates],
        log_magnet[candidates],
        network_kl,
        self.magnet_kl,
      )
      return q, beta, logits

    q, beta, logits = estimate(values)
    if self.raptor and _raptor_needs_more(
      logits, values, beta / (network_kl + self.magnet_kl), candidates, prior_choice
    ):
      extra = draw(len(worlds))
      record["raptor_worlds"] = len(extra)
      if extra:
        # 只评估新增世界。保留首批候选，按实际采到的世界数合并两批。
        values = np.hstack((values, evaluate(candidates, extra)))
        record["worlds"] += len(extra)
        if self.material_weight or self.record_values:
          material[candidates] = assess_material(candidates, worlds + extra)
        q, beta, logits = estimate(values)

    posterior = softmax(logits)
    record.update(
      search_beta=float(beta),
      score_variance=float(np.var(q)),
      value_spread=float(q.max() - q.min()),
      changed=bool(candidates[posterior.argmax()] != prior_choice),
    )
    if self.record_values:
      record["candidate_index"] = np.asarray(candidates, dtype=np.int64)
      record["candidate_value"] = np.asarray(q, dtype=np.float64)
      record["candidate_material"] = np.asarray(material[candidates], dtype=np.float64)
      record["candidate_posterior"] = np.asarray(posterior, dtype=np.float64)
    probabilities = np.zeros(len(prior))
    probabilities[candidates] = posterior
    return finish(probabilities, True)

  def _allocate_worlds(self, candidates, worlds, count, bonus, draw, evaluate, record):
    """先试四个世界。淘汰模式将节省的推演条数分给仍难分高低的候选。"""
    values = evaluate(candidates, worlds[:4])
    if len(worlds) <= 4:
      return candidates, values

    def competitive():
      return _competitive_candidates(
        values, bonus[candidates], self.search_beta, self.beta_variance_scale
      )

    keep = competitive()
    if keep.sum() == 1:
      record.update(early=True, worlds=4)
      return candidates, values

    budget = len(candidates) * count
    if self.world_budget == "prune-reallocate":
      candidates, values = candidates[keep], values[keep]
    values = np.hstack((values, evaluate(candidates, worlds[4:])))

    if self.world_budget == "prune-reallocate" and len(worlds) == count:
      keep = competitive()
      survivors = int(keep.sum())
      extra = min(16 - count, (budget - record["rollouts"]) // survivors)
      if survivors > 1 and extra > 0:
        more = draw(extra)
        if more:
          candidates, values = candidates[keep], values[keep]
          values = np.hstack((values, evaluate(candidates, more)))
          record["worlds"] += len(more)
    return candidates, values

  def choose(self, state, rng):
    """返回 `step(..., canonical=True)` 使用的动作编号。"""
    probabilities, _ = self.distribution(state, rng)
    if self.greedy:
      index = int(probabilities.argmax())
    else:
      index = int(rng.choice(len(probabilities), p=probabilities))
    return int(state.step_actions[index])

  def summary(self):
    """汇总本策略至今的搜索开销与采样通过率。"""
    searched = [row for row in self.statistics if row.get("searched")]
    sampled = [row for row in self.statistics if "attempts" in row]
    attempts = sum(row["attempts"] for row in sampled)
    return {
      "decisions": len(self.statistics),
      "searched": len(searched),
      "no_world": sum(row["worlds"] == 0 for row in sampled),
      "seconds_per_search": float(np.mean([row["seconds"] for row in searched])) if searched else 0,
      "rollouts_per_search": float(np.mean([row["rollouts"] for row in searched]))
      if searched
      else 0,
      "world_attempts": attempts,
      "world_unsolved": sum(row["unsolved"] for row in sampled) / max(1, attempts),
      "world_rejected": sum(row["rejected"] for row in sampled) / max(1, attempts),
      "world_fallback": sum(row["fallback"] for row in sampled),
      "stratified_searches": sum(row["stratified"] for row in sampled),
      "raptor_searches": sum("raptor_worlds" in row for row in searched),
      "changed_top_move": float(np.mean([row["changed"] for row in searched])) if searched else 0,
      "extended_paths": sum(row.get("extended", 0) for row in searched),
      "quiet_skips": sum(row.get("quiet_skip", False) for row in self.statistics),
      "material_dropped": sum(row.get("material_dropped", 0) for row in self.statistics),
    }


# 对照评测：同一冻结权重，一队搜索、一队直接出手，每组阵型换边各下一局。
def evaluate_search(
  search, direct, *, pairs, seed, setup=None, allow_pass=False, direction=1, progress=None
):
  from .arena import play_game

  rng = np.random.default_rng(seed)
  scores = []
  results = {"win": 0, "draw": 0, "loss": 0}
  plies = []
  for pair in range(pairs):
    layout_seed, move_seed = (int(value) for value in rng.integers(2**31, size=2))
    layouts = (
      judge.random_layouts(layout_seed)
      if setup is None
      else np.asarray(setup.sample(rng, SEATS), dtype=np.uint8)
    )
    first = pair % SEATS
    pair_score = 0.0
    for leg in range(2):
      # 两局固定绝对席位上的阵型和先手，只交换双方策略。
      teams = (search, direct) if leg == 0 else (direct, search)
      winner, record = play_game(
        *teams,
        layout_seed=layout_seed,
        move_seed=move_seed + leg,
        first=first,
        allow_pass=allow_pass,
        direction=direction,
        layouts=layouts,
      )
      outcome = "draw" if winner < 0 else "win" if winner == leg else "loss"
      results[outcome] += 1
      pair_score += {"win": 1.0, "draw": 0.5, "loss": 0.0}[outcome]
      plies.append(len(record["actions"]))
    scores.append(pair_score / 2)
    if progress is not None:
      progress(pair + 1, results)

  scores = np.asarray(scores)
  error = float(scores.std(ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else float("nan")
  return {
    "pairs": pairs,
    "games": 2 * pairs,
    **results,
    "score": float(scores.mean()),
    "score_standard_error": error,
    "mean_plies": float(np.mean(plies)),
    "search": search.summary(),
  }


def main(argv=None):
  from .agent import CheckpointPolicy, load_setup_policy

  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument("--checkpoint", required=True, help="两队共用的行棋权重")
  parser.add_argument("--belief", type=Path, help="信念网络权重，默认按规则相容约束近似均匀采样")
  parser.add_argument(
    "--world-budget", choices=WORLD_BUDGETS, default="fixed", help="候选的世界推演预算分配"
  )
  parser.add_argument(
    "--raptor",
    action="store_true",
    help="固定预算下，搜索改招且前两手分差不超过一个标准误时追加一批世界",
  )
  parser.add_argument("--stratify", action="store_true", help="按候选碰子战果分层选择相容世界")
  parser.add_argument("--belief-mix", type=float, default=0.05, help="混入库存均匀分布的比例")
  parser.add_argument("--setup", type=Path, help="四席共用的布阵策略或阵型池，默认随机合法阵型")
  parser.add_argument("--pairs", type=int, default=16)
  parser.add_argument("--seed", type=int, default=420142)
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--precision",
    choices=("fp32", "bf16"),
    default="fp32",
    help="两队的行棋网络与信念网络共用的推理精度",
  )
  parser.add_argument("--allow-pass", action="store_true")
  parser.add_argument("--direction", type=int, choices=(1, -1), default=1, help="行棋方向")
  parser.add_argument(
    "--direct-temperature", type=float, help="直接行棋队的实战温度，默认跟随 --greedy"
  )
  parser.add_argument("--rollouts", type=int, default=256)
  parser.add_argument("--depth", type=int, default=16)
  parser.add_argument("--worlds", type=int, default=16)
  parser.add_argument("--network-kl", type=float, default=0.05)
  parser.add_argument(
    "--crowded-network-kl",
    type=float,
    default=0.0,
    help="敌方满员时的信赖域系数，零为全程固定；按存子数插值回 --network-kl",
  )
  parser.add_argument(
    "--crowded-pieces", type=int, default=49, help="敌方存子不少于此数时一直用满员系数"
  )
  parser.add_argument(
    "--settled-pieces", type=int, default=42, help="敌方存子不多于此数时回到 --network-kl"
  )
  parser.add_argument("--magnet-kl", type=float, default=0.002)
  parser.add_argument("--search-beta", type=float, default=1.0, help="搜索均值分数的乘数")
  parser.add_argument(
    "--beta-variance-scale", type=float, default=0.0, help="动态权重的参考方差，零为固定权重"
  )
  parser.add_argument(
    "--exchange-extension", type=int, default=0, help="未平息的交战在截断处最多额外走几手"
  )
  parser.add_argument(
    "--quiet-prior-threshold",
    type=float,
    default=0.0,
    help="平静局面直接用先验的概率门槛，零为关闭",
  )
  parser.add_argument(
    "--opponent-oracle",
    type=float,
    default=0.0,
    help="模拟中按这个比率让对手看穿本席棋子的身份，零为关闭",
  )
  parser.add_argument(
    "--material-weight",
    type=float,
    default=0.0,
    help="子力威胁在评分里的系数，单位是一份全队子力折多少胜负概率，零为关闭",
  )
  parser.add_argument(
    "--material-filter",
    type=float,
    default=0.0,
    help="比最安全的候选差这么多全队子力就淘汰，零为关闭",
  )
  parser.add_argument(
    "--prior-floor", type=float, default=0.0, help="候选走法的最低先验概率，零表示只限制候选数"
  )
  parser.add_argument("--max-candidates", type=int, default=16)
  parser.add_argument("--rollout-temperature", type=float, help="模拟续走的温度，默认跟随 --greedy")
  parser.add_argument("--draw-value", type=float, default=0.0)
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument(
    "--greedy",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="实战和模拟续走均选最终策略概率最高的合法走法；--no-greedy 两处都按分布抽样",
  )
  parser.add_argument("--output", type=Path)
  args = parser.parse_args(argv)
  args.direct_temperature = _default_temperature(args.direct_temperature, args.greedy)
  args.rollout_temperature = _default_temperature(args.rollout_temperature, args.greedy)

  options = {
    name: getattr(args, name)
    for name in (
      "rollouts",
      "depth",
      "worlds",
      "network_kl",
      "crowded_network_kl",
      "crowded_pieces",
      "settled_pieces",
      "magnet_kl",
      "search_beta",
      "beta_variance_scale",
      "exchange_extension",
      "quiet_prior_threshold",
      "opponent_oracle",
      "material_weight",
      "material_filter",
      "prior_floor",
      "max_candidates",
      "rollout_temperature",
      "draw_value",
      "batch_size",
      "greedy",
      "stratify",
      "world_budget",
      "raptor",
    )
  }
  try:
    direct = CheckpointPolicy(
      args.checkpoint,
      args.device,
      temperature=args.direct_temperature,
      precision=args.precision,
    )
    belief = None
    if args.belief is not None:
      belief = BeliefSampler.load(
        args.belief, args.device, mix=args.belief_mix, precision=args.precision
      )
    search = SearchPolicy(direct, belief=belief, **options)
    setup = None if args.setup is None else load_setup_policy(args.setup, args.device)
    report = evaluate_search(
      search,
      direct,
      pairs=args.pairs,
      seed=args.seed,
      setup=setup,
      allow_pass=args.allow_pass,
      direction=args.direction,
      progress=lambda done, results: print(json.dumps({"pairs": done, **results}), flush=True),
    )
  except (ValueError, OSError) as error:
    parser.error(str(error))
  report["config"] = {
    "checkpoint": args.checkpoint,
    "belief": None if args.belief is None else str(args.belief),
    "belief_mix": args.belief_mix,
    "setup": None if args.setup is None else str(args.setup),
    "seed": args.seed,
    "precision": args.precision,
    "allow_pass": args.allow_pass,
    "direction": args.direction,
    "direct_temperature": args.direct_temperature,
    **options,
  }
  if args.output is not None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
  print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
  main()
