"""使用本席局面信息的启发式策略与双人教师。"""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import (
  CELLS,
  INVENTORY,
  KINDS,
  NO_ACTION,
  PASS_ACTION,
  Kind,
  Outcome,
  Terrain,
  board,
  board_adjacency,
  combat_outcomes,
  position_info,
  position_moves,
  rail_paths,
)

HEURISTICS = ("random", "greedy", "tactical", "strategic", "railguard", "strong")


@dataclass(frozen=True)
class HeuristicPolicy:
  """内置策略声明自己的历史需求，调用方无需识别具体算法。"""

  name: str
  history_length: int | None = None

  def __post_init__(self):
    if self.name not in HEURISTICS:
      raise ValueError(f"unknown heuristic {self.name!r}")
    if self.history_length is None:
      object.__setattr__(self, "history_length", 32 if self.name == "strong" else 8)

  def _view(self, observation):
    if observation["cells"].ndim == 2:
      observation = {key: value[None] for key, value in observation.items()}
    start = observation["history"].shape[1] - self.history_length
    if start <= 0:
      return observation

    # 同批对手可能需要更长的历史，只裁剪本策略的视图。
    view = dict(observation)
    view["history"] = observation["history"][:, start:]
    if "pass_history" in view:
      view["pass_history"] = observation["pass_history"][:, start:]
    view["global"] = observation["global"].copy()
    view["global"][:, 10] = np.minimum(view["global"][:, 10], self.history_length)
    return view

  def score_actions(self, observation, ids, offsets):
    if self.name == "random":
      return np.zeros(len(ids), dtype=np.float64)
    return heuristic_scores(self.name, self._view(observation), ids, offsets)

  def __call__(self, observation, ids, offsets, rng):
    if self.name != "random" and len(ids):
      observation = self._view(observation)
    return choose_heuristic(self.name, observation, ids, offsets, rng)


# Approximate value of each piece to a team. The flag is valued separately
# from a trading piece because its loss immediately eliminates its seat.
_PIECE_VALUE = np.array([2.5, 1.0, 1.4, 2.0, 2.6, 3.2, 4.0, 5.0, 6.5, 1.0, 4.0, 20.0])
_OWN_KIND = 2
_PUBLIC_KIND = 3
_HAS_MOVED = 4


@lru_cache(maxsize=1)
def _geometry():
  """共享拓扑特征，铁路射线直接使用原生棋盘定义。"""
  topology = board()
  adjacency = board_adjacency()
  neighbors = [np.flatnonzero(row) for row in adjacency]
  neighbor_ids = np.full((CELLS, max(map(len, neighbors))), CELLS, dtype=np.int16)
  for cell, adjacent in enumerate(neighbors):
    neighbor_ids[cell, : len(adjacent)] = adjacent
  targets = np.flatnonzero(topology["terrain"] == Terrain.HEADQUARTERS)
  targets = targets[(targets // 30) % 2 == 1]
  distances = np.full((len(targets), CELLS), 100, dtype=np.int16)
  for target, distance in zip(targets, distances):
    distance[target] = 0
    queue = deque([target])
    while queue:
      cell = queue.popleft()
      for adjacent in neighbors[cell]:
        if distance[adjacent] > distance[cell] + 1:
          distance[adjacent] = distance[cell] + 1
          queue.append(adjacent)
  return dict(
    neighbors=neighbor_ids,
    headquarters=targets,
    distances=distances,
    adjacency=adjacency,
    terrain=topology["terrain"],
    rail_paths=rail_paths(),
  )


@lru_cache(maxsize=1)
def _combat_results():
  return combat_outcomes()


def exchange_values(values):
  """按给定的棋种价值表给出 `[进攻方棋种, 防守方棋种] -> 进攻方的子力净收益`。

  各算法的价值表可以不同，这张换算表是共用的：攻方胜得防守方的价值，同归各减一次，
  守方胜则攻方白丢自己。防守方的净变化取相反数。
  """
  outcomes = _combat_results()
  return np.where(
    outcomes == Outcome.ATTACKER_WINS,
    values[None, :],
    np.where(outcomes == Outcome.BOTH_REMOVED, values[None, :] - values[:, None], -values[:, None]),
  )


@lru_cache(maxsize=1)
def _capture_payoff():
  return exchange_values(_PIECE_VALUE)


@lru_cache(maxsize=1)
def _kind_priors():
  # Categories for unknown targets are mobile, possible mine, headquarters,
  # and front-rank stationary. Inventory provides the prior mass.
  priors = np.tile(np.asarray(INVENTORY, dtype=np.float64), (4, 1))
  priors[0, [Kind.MINE, Kind.FLAG]] = 0
  priors[1, Kind.FLAG] = 0
  priors[3, [Kind.MINE, Kind.FLAG, Kind.BOMB]] = 0
  # Headquarters always began occupied, so either the flag or the starting
  # nonflag piece may still be there. A known flag overrides this prior.
  priors[2, Kind.FLAG] = priors[2].sum() - priors[2, Kind.FLAG]
  return priors / priors.sum(axis=1, keepdims=True)


def _capture_values(cells, row, src_kind, dst):
  target = cells[row, dst]
  known = target[:, _PUBLIC_KIND]
  stationary = target[:, _HAS_MOVED] == 0
  in_sector = dst < 120
  local_row = (dst % 30) // 5
  prior = np.zeros(len(dst), dtype=np.int8)
  prior[stationary & in_sector & (local_row >= 4)] = 1
  prior[stationary & in_sector & (local_row == 0)] = 3
  prior[stationary & (target[:, 0] == Terrain.HEADQUARTERS)] = 2
  table = _capture_payoff()
  unknown_payoff = table @ _kind_priors().T
  return np.where(
    known >= 0, table[src_kind, np.maximum(0, known)], unknown_payoff[src_kind, prior]
  )


def _penalize_reversals(scores, observations, row, src, dst, weight):
  for event in observations["history"][:, -8:].transpose(1, 0, 2):
    reversed_move = (event[row, 0] == 0) & (event[row, 1] == dst) & (event[row, 2] == src)
    scores -= weight * reversed_move


def quiet_reversal_mask(observation, legal):
  history = observation["history"]
  indices = np.arange(history.shape[1])
  if not len(indices):
    return np.zeros(legal.shape, dtype=bool)
  last_own = np.where(history[:, :, 0] == 0, indices, -1).max(axis=1)
  rows = np.arange(len(legal))
  previous = history[rows, last_own]
  quiet = (history[:, :, 3] == Outcome.QUIET) & (history[:, :, 8] == 0)
  quiet &= (history[:, :, 4:8] == -1).all(axis=2)
  uninterrupted = ((indices < last_own[:, None]) | quiet).all(axis=1)
  reverse = previous[:, 2].astype(np.int32) * CELLS + previous[:, 1]
  empty = observation["cells"][rows, previous[:, 1], 1] == -1
  return (
    (legal == reverse[:, None]) & (legal >= 0) & ((last_own >= 0) & uninterrupted & empty)[:, None]
  )


def last_flag_mask(observation, legal):
  cells = observation["cells"][np.arange(len(legal))[:, None], legal % CELLS]
  one_enemy_left = observation["global"][:, 7:10:2].sum(axis=1) == 1
  enemy = (cells[:, :, 1] == 1) | (cells[:, :, 1] == 3)
  return (
    (legal >= 0)
    & (legal < PASS_ACTION)
    & enemy
    & (cells[:, :, 3] == Kind.FLAG)
    & one_enemy_left[:, None]
  )


def _strategic_scores(observations, row, src, dst, kind, attack):
  cells = observations["cells"]
  occupied_by = cells[:, :, 1]
  geometry = _geometry()
  adjacent = geometry["neighbors"]
  targets, distance = geometry["headquarters"], geometry["distances"]
  target_owner = occupied_by[:, targets]
  matching_owner = target_owner == (targets // 30)
  public_flag = cells[:, targets, _PUBLIC_KIND] == Kind.FLAG
  revealed_owners = np.repeat(public_flag.reshape(len(cells), 2, 2).any(axis=2), 2, axis=1)
  targets_available = matching_owner & (public_flag | ~revealed_owners)
  distances = np.where(targets_available[:, :, None], distance[None], 100).min(axis=1)
  progress = distances[row, src] - distances[row, dst]
  score = 0.26 * progress
  if attack.any():
    trades = _capture_values(cells, row[attack], kind[attack], dst[attack])
    score[attack] += 0.18 + 0.90 * trades

  # Reward support and do not move expensive pieces into an adjacent
  # attack unless the position is protected or the material exchange pays.
  owners = np.pad(occupied_by, ((0, 0), (0, 1)), constant_values=-1)
  near = owners[row[:, None], adjacent[dst]]
  previous_near = owners[row[:, None], adjacent[src]]
  current_enemies = ((near == 1) | (near == 3)).sum(axis=1)
  previous_enemies = ((previous_near == 1) | (previous_near == 3)).sum(axis=1)
  vulnerable = cells[row, dst, 0] != Terrain.CAMP
  previously_vulnerable = cells[row, src, 0] != Terrain.CAMP
  pressure = current_enemies * vulnerable - previous_enemies * previously_vulnerable
  score -= 0.22 * _PIECE_VALUE[kind] * pressure
  score += 0.12 * (near == 2).sum(axis=1) - 0.12 * (previous_near == 2).sum(axis=1)
  _penalize_reversals(score, observations, row, src, dst, 0.80)
  return score


# 按公开铁路与占位估计回击风险，不读取裁判真值。
def _rail_danger(cells, row, src, dst, kind):
  """Estimate retaliation from the first visible blocker on each rail ray."""
  owners = np.pad(cells[:, :, 1], ((0, 0), (0, 1)), constant_values=-1)
  paths = _geometry()["rail_paths"][dst]
  blocked = (owners[row[:, None, None], paths] >= 0) & (paths != src[:, None, None])
  nearest = np.take_along_axis(paths, blocked.argmax(axis=2)[..., None], axis=2)[..., 0]
  nearest = np.where(blocked.any(axis=2), nearest, CELLS)
  enemy = owners[row[:, None], nearest] % 2 == 1
  enemy &= nearest < CELLS
  origin = cells[row[:, None], nearest.clip(max=CELLS - 1)]
  possible_mobile = origin[:, :, 3] != Kind.MINE
  possible_mobile &= origin[:, :, 3] != Kind.FLAG
  edge_hq = origin[:, :, 0] == Terrain.HEADQUARTERS
  enemy &= possible_mobile & ~edge_hq
  # Beyond immediate movement legality, a stationary piece can also be a
  # mine. Downweight these threats, plus opponents that have already revealed
  # an engineer weaker than our destination piece.
  stationary_rear = (origin[:, :, 4] == 0) & ((nearest % 30) // 5 >= 4)
  weights = np.where(stationary_rear, 0.5, 1.0)
  harmless = (origin[:, :, 3] == Kind.ENGINEER) & (kind[:, None] > Kind.ENGINEER)
  harmless &= kind[:, None] != Kind.BOMB
  weighted = np.where(enemy & ~harmless, weights, 0.0)
  return weighted.max(axis=1) * (cells[row, dst, 0] != Terrain.CAMP)


def _railguard_scores(observations, row, src, dst, kind, attack):
  score = _strategic_scores(observations, row, src, dst, kind, attack)
  cells = observations["cells"]
  danger = _rail_danger(cells, row, src, dst, kind)
  # The moving piece replaces the target. Its source is empty in this
  # approximation, which captures the long rail opened by moving away.
  score -= 0.19 * _PIECE_VALUE[kind] * danger
  return score


@lru_cache(maxsize=1)
def _strong_rules():
  return (
    _combat_results(),
    position_moves(np.full(CELLS, -1, dtype=np.int16), 1),
    _geometry()["adjacency"],
  )


class _TacticalPosition:
  """候选动作的工作副本，只缓存其占位对应的规则查询结果。"""

  def __init__(self, owners, tokens):
    self.owners = owners
    self.tokens = tokens
    self._moves = {}

  def moves(self, team):
    if team not in self._moves:
      self._moves[team] = position_moves(self.owners, team)
    return self._moves[team]

  def after(self, source, target, result=Outcome.ATTACKER_WINS, eliminated=None):
    owners, tokens = self.owners.copy(), self.tokens.copy()
    if result == Outcome.ATTACKER_WINS:
      owners[target], tokens[target] = owners[source], tokens[source]
    elif result == Outcome.BOTH_REMOVED:
      owners[target] = tokens[target] = -1
    owners[source] = tokens[source] = -1
    if eliminated is not None:
      mask = owners == eliminated
      owners[mask] = tokens[mask] = -1
    return _TacticalPosition(owners, tokens)


class _StrongEvaluator:
  """在公开局面副本上评估交换、回吃、逼旗、路径与重复风险。"""

  def __init__(self, info, history):
    self.initial = _TacticalPosition(info["owners"], info["tokens"])
    self.kinds = info["kinds"]
    self.probabilities = info["probabilities"].copy()
    self.history = history
    self.own_positions = info["own_positions"]
    self.outcomes, self.open_moves, self.direct = _strong_rules()
    self.mobile = np.ones(KINDS, dtype=bool)
    self.mobile[[Kind.MINE, Kind.FLAG]] = False
    present = {int(owner) for owner in info["owners"] if owner >= 0}
    self.flag_weight = 800.0 if {0, 2} <= present else 2000.0
    self.enemy_seats = len({1, 3} & present)
    self.values = np.array([4.5, 2.0, 3.0, 4.0, 5.5, 8.0, 11.0, 17.0, 25.0, 4.0, 10.0, 1000.0])
    enemies = (info["owners"] >= 0) & (info["owners"] % 2 == 1)
    for kind in range(Kind.REGIMENT, Kind.MARSHAL + 1):
      stronger = self.probabilities[enemies, kind : Kind.MARSHAL + 1].sum()
      self.values[kind] += 7.0 / (1.0 + stronger)
    self.exchange = exchange_values(self.values)
    self.positive_exchange = np.maximum(self.exchange, 0)
    self.positive_exchange[:, Kind.FLAG] = 0
    self.survives = (self.outcomes == Outcome.ATTACKER_WINS).astype(np.float64)
    self.survives[:, Kind.FLAG] = 0
    self.old_routes = {}

  def distributions(self, position):
    result = np.zeros((CELLS, KINDS))
    occupied = position.tokens >= 0
    result[occupied] = self.probabilities[position.tokens[occupied]]
    return result

  def kind_reach(self, normal, engineer):
    reachable = np.broadcast_to(normal[..., None], (*normal.shape, KINDS)).copy()
    reachable[..., Kind.ENGINEER] = engineer
    reachable[..., [Kind.MINE, Kind.FLAG]] = False
    return reachable

  def route(self, position, source, kind):
    # 出发点先清空，按实际铁路步长作广度优先遍历，敌子只作目标、不能穿越。
    if _geometry()["terrain"][source] == Terrain.HEADQUARTERS:
      return 0.0
    empty = _TacticalPosition(position.owners.copy(), position.tokens.copy())
    empty.owners[source] = empty.tokens[source] = -1
    reachable = empty.moves(0)[int(kind == Kind.ENGINEER)]
    probabilities = self.distributions(empty)
    payoff = self.exchange[kind].copy()
    payoff[Kind.FLAG] -= self.values[Kind.FLAG] - 32.0
    if kind == Kind.ENGINEER:
      payoff[Kind.MINE] += 4.0
    goal_values = probabilities @ payoff
    visited = np.zeros(CELLS, dtype=bool)
    visited[source] = True
    frontier = np.array([source])
    goals = []
    for depth in range(1, 6):
      if not len(frontier):
        break
      targets = reachable[frontier].any(axis=0) & ~visited
      visited |= targets
      occupied = targets & (empty.tokens >= 0)
      goals.extend((goal_values[occupied] * 0.62**depth).tolist())
      frontier = np.flatnonzero(targets & (empty.tokens < 0))
    best = sorted([0.0, 0.0, 0.0, *goals], reverse=True)[:3]
    return best[0] + 0.25 * best[1] + 0.0625 * best[2]

  def recapture(self, position, source, target, surviving):
    after = position.after(source, target)
    guards = np.flatnonzero((after.owners >= 0) & (after.owners % 2 == 0))
    if not len(guards):
      return 0.0
    moves = after.moves(0)
    reachable = self.kind_reach(moves[0, guards, target], moves[1, guards, target])
    weights = self.probabilities[after.tokens[guards]] * reachable
    # 先对同一守子的候选身份求期望，再选一手回吃。
    return max(0.0, float((weights @ (self.exchange @ surviving)).max()))

  def save_flag(self, position, intruder, flag, danger):
    guards = np.flatnonzero((position.owners >= 0) & (position.owners % 2 == 0))
    if not len(guards):
      return 0.0
    moves = position.moves(0)
    guard_probabilities = self.probabilities[position.tokens[guards]]
    capture = self.kind_reach(moves[0, guards, intruder], moves[1, guards, intruder])
    removal = self.outcomes != Outcome.DEFENDER_WINS
    best = float(((guard_probabilities * capture) @ (removal @ danger)).max())
    # 直接相邻的旗口无法用另一格占位阻断，只有吃掉入侵者能解除威胁。
    if self.direct[intruder, flag]:
      return best
    for index, guard in enumerate(guards):
      for target in np.flatnonzero(moves[:, guard].any(axis=0) & (position.tokens < 0)):
        after = position.after(guard, target)
        enemy_moves = after.moves(1)
        safe = ~self.kind_reach(enemy_moves[0, intruder, flag], enemy_moves[1, intruder, flag])
        mobility = self.kind_reach(moves[0, guard, target], moves[1, guard, target])
        saved = float(guard_probabilities[index] @ mobility) * float(danger @ safe)
        best = max(best, saved)
    return best

  def approach(self, position, sources, distributions):
    moves = position.moves(1)
    flags = np.flatnonzero(
      (position.owners >= 0) & (position.owners % 2 == 0) & (distributions[:, Kind.FLAG] > 1e-10)
    )
    worst = 0.0
    for flag in flags:
      # 空盘可达性用于删去不可能的逼旗落点，实际判断仍使用落子后的占位。
      for target in np.flatnonzero(self.open_moves[1, :, flag]):
        for source in sources[moves[:, sources, target].any(axis=0)]:
          if target == flag:
            continue
          after = position.after(source, target)
          enemy_moves = after.moves(1)
          first = self.kind_reach(moves[0, source, target], moves[1, source, target])
          second = self.kind_reach(enemy_moves[0, target, flag], enemy_moves[1, target, flag])
          win = (
            (self.outcomes == Outcome.ATTACKER_WINS) @ distributions[target]
            if position.tokens[target] >= 0
            else 1.0
          )
          danger = distributions[source] * first * second * win
          mass = float(danger.sum())
          if mass > 0.001:
            saved = self.save_flag(after, target, flag, danger)
            worst = max(
              worst,
              0.65 * self.flag_weight * distributions[flag, Kind.FLAG] * max(0.0, mass - saved),
            )
    return worst

  def threat(self, position):
    sources = np.flatnonzero((position.owners >= 0) & (position.owners % 2 == 1))
    targets = np.flatnonzero((position.owners >= 0) & (position.owners % 2 == 0))
    if not len(sources) or not len(targets):
      return 0.0, 0.0, 0.0
    distributions = self.distributions(position)
    moves = position.moves(1)
    normal = moves[0][np.ix_(sources, targets)]
    engineer = moves[1][np.ix_(sources, targets)]
    attacker = distributions[sources, None, :] * self.kind_reach(normal, engineer)
    defender = distributions[targets]
    gains = ((attacker @ self.positive_exchange) * defender[None]).sum(axis=2)
    surviving = attacker * (defender @ self.survives.T)[None]
    for row, column in zip(*np.nonzero(gains > 1e-10)):
      gains[row, column] -= 0.9 * self.recapture(
        position, sources[row], targets[column], surviving[row, column]
      )
    flag_risk = attacker.sum(axis=2) * defender[None, :, Kind.FLAG]
    return (
      max(0.0, float(gains.max())),
      self.flag_weight * float(flag_risk.max()),
      self.approach(position, sources, distributions),
    )

  def repetition(self, position, source, target):
    visits = int(np.all(self.own_positions == position.tokens, axis=1).sum())
    history = self.history
    quiet = (history[:, 0] == 0) & (history[:, 3] == Outcome.QUIET)
    reverse = quiet & (history[:, 1] == target) & (history[:, 2] == source)
    return (
      1.5 * visits
      + (150.0 if visits >= 2 else 0.0)
      + 1.5 * reverse.sum()
      + 0.06 * (quiet & (history[:, 2] == target)).sum()
    )

  def score(self, action):
    source, target = divmod(int(action), CELLS)
    if not (0 <= source < CELLS and 0 <= target < CELLS) or source == target:
      raise ValueError("invalid action ID")
    kind = self.kinds[source]
    if (
      self.initial.owners[source] != 0
      or kind < 0
      or not self.mobile[kind]
      or not self.initial.moves(0)[int(kind == Kind.ENGINEER), source, target]
    ):
      raise ValueError("strong policy requires legal canonical acting-seat actions")
    defender = self.initial.tokens[target]
    if (
      defender >= 0
      and self.enemy_seats == 1
      and self.probabilities[defender, Kind.FLAG] > 1 - 1e-10
    ):
      return 100000.0
    if source not in self.old_routes:
      self.old_routes[source] = self.route(self.initial, source, kind)
    original = self.probabilities[defender].copy() if defender >= 0 else None
    score = entropy = 0.0
    for branch in range(4):
      if original is None:
        mass, material, posterior = (1.0 if branch == 0 else 0.0), 0.0, None
      else:
        selected = self.outcomes[kind] == branch + 1
        selected[Kind.FLAG] = branch == 3
        posterior = original * selected
        mass = float(posterior.sum())
        material = float(posterior @ self.exchange[kind])
      if mass < 1e-10:
        continue
      survives = branch == 0 or (branch == 3 and kind != Kind.BOMB)
      outcome = (
        Outcome.ATTACKER_WINS
        if survives
        else Outcome.DEFENDER_WINS
        if branch == 1
        else Outcome.BOTH_REMOVED
      )
      eliminated = int(self.initial.owners[target]) if branch == 3 else None
      after = self.initial.after(source, target, outcome, eliminated)
      if branch == 1:
        self.probabilities[defender] = posterior / mass
      try:
        material_risk, flag_risk, approach_risk = self.threat(after)
        positional = (self.route(after, target, kind) if survives else 0.0) - self.old_routes[
          source
        ]
        if survives:
          terrain = _geometry()["terrain"]
          positional += 0.25 * (
            int(terrain[target] == Terrain.CAMP) - int(terrain[source] == Terrain.CAMP)
          )
          if terrain[target] == Terrain.HEADQUARTERS and branch != 3:
            positional -= 0.6 * self.values[kind]
        score += material + mass * (
          positional
          - 0.8 * material_risk
          - flag_risk
          - approach_risk
          - self.repetition(after, source, target)
        )
        entropy -= mass * np.log(mass)
      finally:
        if original is not None:
          self.probabilities[defender] = original
    return score + (0.12 * entropy if original is not None else 0.0)


def _strong_scores(observations, ids, offsets):
  scores = np.empty(len(ids), dtype=np.float64)
  supports = observations.get("piece_support")
  inventories = observations.get("remaining_inventory")
  for row, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
    if begin == end:
      continue
    history = observations["history"][row]
    info = position_info(
      observations["cells"][row],
      None if supports is None else supports[row],
      history,
      None if inventories is None else inventories[row],
    )
    evaluator = _StrongEvaluator(info, history)
    scores[begin:end] = [evaluator.score(action) for action in ids[begin:end]]
  return scores


def _board_move_scores(name, observations, ids, offsets):
  if name == "strong":
    return _strong_scores(observations, ids, offsets)
  if name not in ("greedy", "tactical", "strategic", "railguard"):
    raise ValueError(f"no deterministic scores for policy {name!r}")
  cells = observations["cells"]
  row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
  src, dst = np.divmod(ids, CELLS)
  kind = cells[row, src, _OWN_KIND]
  owners = cells[row, dst, 1]
  attack = owners >= 0  # Legal moves cannot capture a friendly piece.
  if name == "strategic":
    return _strategic_scores(observations, row, src, dst, kind, attack)
  if name == "railguard":
    return _railguard_scores(observations, row, src, dst, kind, attack)
  geometry = _geometry()
  adjacent = geometry["neighbors"]
  distance = geometry["distances"].min(axis=0)
  progress = distance[src] - distance[dst]
  score = 0.16 * progress + 0.08 * (cells[row, dst, 0] == Terrain.CAMP)
  if np.any(attack):
    trades = _capture_values(cells, row[attack], kind[attack], dst[attack])
    score[attack] += 0.9 + 0.35 * trades if name == "greedy" else 0.45 + 0.65 * trades
  if name == "tactical":
    padded = np.pad(cells[:, :, 1], ((0, 0), (0, 1)), constant_values=-1)
    neighbor_owners = padded[row[:, None], adjacent[dst]]
    threatened = (neighbor_owners == 1) | (neighbor_owners == 3)
    protected = cells[row, dst, 0] == Terrain.CAMP
    score -= 0.12 * _PIECE_VALUE[kind] * threatened.sum(axis=1) * ~protected
    score += 0.10 * (neighbor_owners == 2).sum(axis=1)

  # Penalize repeating a recently reversed move, without assuming every
  # previous own move was made by the piece currently at the source.
  _penalize_reversals(score, observations, row, src, dst, (0.32 if name == "greedy" else 0.65))
  return score


def heuristic_scores(name, observations, ids, offsets):
  """Return packed action scores for canonical, acting-seat observations."""
  if "pass_remaining" not in observations:
    return _board_move_scores(name, observations, ids, offsets)

  moves = ids != PASS_ACTION
  scores = np.zeros(len(ids), dtype=np.float64)
  if not moves.any():
    return scores
  skipped = np.concatenate(([0], np.cumsum(~moves)))
  scores[moves] = _board_move_scores(name, observations, ids[moves], offsets - skipped[offsets])
  # 启发式只分析有起终点的动作，无普通走法时由跳过延续棋局。
  for begin, end in zip(offsets[:-1], offsets[1:]):
    row_moves = moves[begin:end]
    if row_moves.any():
      row_scores = scores[begin:end]
      row_scores[~row_moves] = row_scores[row_moves].max() - 1.0
  return scores


def choose_heuristic(name, observations, ids, offsets, rng):
  """Choose one action per row. Empty rows receive NO_ACTION."""
  if name not in HEURISTICS:
    raise ValueError(f"unknown heuristic {name!r}")
  counts = np.diff(offsets)
  active = np.flatnonzero(counts)
  actions = np.full(len(counts), NO_ACTION, dtype=np.int32)
  if not active.size:
    return actions
  if name == "random":
    actions[active] = ids[offsets[active] + rng.integers(counts[active])]
    return actions

  scores = heuristic_scores(name, observations, ids, offsets)
  # Compare secondary random keys only among exact score ties.
  ties = rng.random(len(ids))
  best_scores = np.maximum.reduceat(scores, offsets[active])
  repeated_scores = np.repeat(best_scores, counts[active])
  best_ties = np.where(scores == repeated_scores, ties, -1.0)
  for row in active:
    begin, end = offsets[row : row + 2]
    actions[row] = ids[begin + np.argmax(best_ties[begin:end])]
  return actions


class HiddenMacV7Teacher:
  """按双暗行动席的可见信息为一批合法走法评分。"""

  name = "hiddenmac-heuristic-v7-adapter"

  def __init__(self, *, temperature: float = 0.35):
    if temperature <= 0:
      raise ValueError("temperature must be positive")
    import torch

    from .judge import two_dark

    self.temperature = float(temperature)
    self.combat = torch.tensor(two_dark.COMBAT_TABLE, dtype=torch.float32)
    self.values = torch.tensor(
      (5.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 7.0, 9.0, 1000.0), dtype=torch.float32
    )
    self.counts = torch.tensor(two_dark.INVENTORY, dtype=torch.float32)

  def _scores(self, observation, legal):
    import torch

    cells = observation["cells"]
    support = observation["piece_support"].long()
    actions = legal.clamp_min(0).long()
    source = actions // 60
    target = actions % 60
    rows = torch.arange(len(actions), device=actions.device)[:, None]
    source_cell = cells[rows, source]
    target_cell = cells[rows, target]
    attacker = source_cell[..., 2].long().clamp(0, 11)
    target_support = support[rows, target]
    bits = ((target_support[..., None] >> torch.arange(12, device=legal.device)) & 1).float()
    posterior = bits * self.counts.to(legal.device)
    posterior = posterior / posterior.sum(-1, keepdim=True).clamp_min(1.0)

    combat = self.combat.to(legal.device)[attacker]
    target_value = self.values.to(legal.device)
    attacker_value = target_value[attacker]
    expected = (posterior * combat * target_value).sum(-1)
    expected -= (posterior * (combat < 0).float() * attacker_value[..., None] * 1.15).sum(-1)
    expected -= (posterior * (combat == 0).float() * attacker_value[..., None] * 0.12).sum(-1)

    # 相对阵营 0 表示己方，空格才记为 −1。
    target_empty = target_cell[..., 1] < 0
    target_public = target_cell[..., 3]
    only_flag = target_support == (1 << 11)
    capture_flag = (target_public == 11) | only_flag
    expected = torch.where(capture_flag, torch.full_like(expected, 2000.0), expected)
    expected = torch.where(target_empty, torch.zeros_like(expected), expected)

    # 坐标已经转到行动席视角，行营与敌方大本营分别提供保护和进攻奖励。
    terrain = target_cell[..., 0]
    y = target_cell[..., 7].float()
    source_y = source_cell[..., 7].float()
    progress = (y - source_y) * 0.08
    progress = torch.where(target_empty, progress, torch.zeros_like(progress))
    progress += torch.where(
      terrain == 2, torch.full_like(progress, 0.12), torch.zeros_like(progress)
    )
    progress += torch.where(
      terrain == 3, torch.full_like(progress, 1.5), torch.zeros_like(progress)
    )

    # 结合旗位与公开走子历史，对护旗和立即折返分别评分。
    flag_risk = torch.where((target_support & (1 << 11)) != 0, torch.full_like(expected, 0.8), 0.0)
    risk = torch.where(source_cell[..., 4] > 0, torch.full_like(expected, 0.08), 0.0)
    risk += torch.where(attacker >= 9, torch.full_like(expected, 0.2), torch.zeros_like(expected))
    scores = expected + progress - flag_risk * attacker_value * 0.04 - risk

    # Repeating the exact reverse move is discouraged using the visible history.
    history = observation["history"]
    if history.shape[1]:
      previous_source = history[..., 1][:, -1]
      previous_target = history[..., 2][:, -1]
      reversal = (source == previous_target[:, None]) & (target == previous_source[:, None])
      scores = scores - reversal.float() * 0.8

    return scores

  def choose(self, observation, legal, counts, *, sample: bool = False):
    import torch

    scores = self._scores(observation, legal)
    valid = torch.arange(legal.shape[1], device=legal.device)[None, :] < counts[:, None]
    scores = scores.masked_fill(~valid, -torch.inf)
    best = scores.argmax(dim=1)
    if sample:
      # Gumbel 采样增加教师标签的多样性；温度越低，选招越接近最高分。
      noise = -torch.empty_like(scores).exponential_().log()
      scores = scores / self.temperature + noise
      scores = scores.masked_fill(~valid, -torch.inf)
      best = scores.argmax(dim=1)
    return best, scores
