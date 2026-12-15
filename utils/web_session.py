"""双暗与四暗的工作台会话、实战录入和局面分析。"""

import copy
import json
import os
import re
import threading
from base64 import b64decode
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from pathlib import Path
from secrets import token_hex
from sys import float_info
from threading import Lock
from typing import Any

import numpy as np

from junqi import (
  CELLS,
  FOUR_DARK_LENGTH_LIMIT,
  INVENTORY,
  LAYOUT_SIZE,
  PASS_ACTION,
  PASS_LIMIT,
  QUIET_LIMIT,
  RESIGN_ACTION,
  RULESET,
  SEATS,
  Game,
  board,
  judge,
  transform_action,
)
from junqi.agent import (
  CheckpointPolicy,
  analyze_policy,
  four_dark_policy_inputs,
  softmax,
)
from junqi.judge import PIECE_TO_KIND, two_dark
from junqi.search import InformationTrace, SearchPolicy, information_state
from utils import PROJECT_ROOT
from utils.replay import annotations

# 阵型与复盘的解析绑定具体的对局平台文件格式，留在本机而不进版本库。缺了只停掉这两个
# 导入入口，工作台的其余部分照常工作。
try:
  from utils.import_layouts import decode_jql
  from utils.import_replays import decode_jgs, scenario_record
except ImportError:
  decode_jql = decode_jgs = scenario_record = None

_NO_IMPORTER = "这份构建不带阵型与复盘的解析，无法导入。"

_BOARD_FIELDS = ("coordinates", "terrain", "road_edges", "rail_edges")
_MAX_SESSIONS = 64
SCENARIO_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*"
MODEL_RULESETS = (RULESET, "two-dark-v1")
_TOP_MOVES = 10
_ORANGE_SEAT = 0
_EXTERNAL_PLAY = callable(judge.reported_move_options)


class RequestError(Exception):
  def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
    super().__init__(message)
    self.status = status


def _read_players(data, seat_count, model_ids):
  players = data.get("players")
  if not isinstance(players, list) or len(players) != seat_count:
    raise RequestError("请配置全部席位。")
  seats = []
  for player in players:
    if not isinstance(player, dict) or type(player.get("human")) is not bool:
      raise RequestError("请选择执棋方。")
    human = player["human"]
    model = None if human else player.get("model")
    if not human and (not isinstance(model, str) or model not in model_ids):
      raise RequestError("找不到选定的策略。")
    seats.append({"human": human, "model": model})
  return seats


def _read_quiet_urgency_alpha(data):
  alpha = data.get("quiet_urgency_alpha")
  if type(alpha) not in (int, float) or not 1 <= alpha <= 5:
    raise RequestError("静默和棋观测指数 α 必须在 1 到 5 之间。")
  return float(alpha)


def _observed_quiet(quiet, alpha):
  if alpha == 1 or quiet >= QUIET_LIMIT:
    return float(quiet)
  return QUIET_LIMIT * (1.0 - (1.0 - quiet / QUIET_LIMIT) ** alpha)


@dataclass(frozen=True)
class Decision:
  actions: np.ndarray
  probabilities: np.ndarray
  sampling_probabilities: np.ndarray
  order: np.ndarray
  value: list | None
  expected_value: float | None
  search: dict | None = None


# 采样世界按四国军棋的规则重放，与本项目新局的默认规则一致。
_EXTERNAL_RULES = {
  "immediate_no_move_elimination": True,
  "last_flag_draw": False,
  "allow_pass": True,
}


@dataclass(frozen=True)
class MoveReport:
  action: int
  outcome: int
  flag_cells: tuple[int, ...]
  flag_captured: bool
  no_move_eliminated: int
  winner: int | None

  @classmethod
  def from_data(cls, action, data):
    outcome = data.get("outcome")
    if type(outcome) is not int or not 0 <= outcome <= 3:
      raise RequestError("请录入线上显示的走子结果。")
    flags = data.get("flag_cells", [-1] * SEATS)
    if (
      not isinstance(flags, list)
      or len(flags) != SEATS
      or any(type(cell) is not int or not -1 <= cell < CELLS for cell in flags)
    ):
      raise RequestError("亮旗位置无效。")
    flag_captured = data.get("flag_captured", False)
    if type(flag_captured) is not bool:
      raise RequestError("夺旗标记无效。")
    eliminated = data.get("no_move_eliminated", 0)
    if type(eliminated) is not int or not 0 <= eliminated < (1 << SEATS):
      raise RequestError("退场席位无效。")
    winner = data.get("winner")
    if winner is not None and (type(winner) is not int or winner not in (-1, 0, 1)):
      raise RequestError("终局结果无效。")
    return cls(action, outcome, tuple(flags), flag_captured, eliminated, winner)

  def apply(self, game, *, details=False):
    return judge.report_step(
      game,
      self.action,
      self.outcome,
      self.flag_cells,
      self.flag_captured,
      self.no_move_eliminated,
      self.winner,
      include_no_move=details,
    )


@dataclass(frozen=True)
class PassReport:
  no_move_eliminated: int = 0
  winner: int | None = None

  def apply(self, game, *, details=False):
    return judge.report_pass(game, self.no_move_eliminated, self.winner, include_no_move=details)


@dataclass(frozen=True)
class ResignReport:
  seat: int
  no_move_eliminated: int = 0
  winner: int | None = None

  def apply(self, game, *, details=False):
    return judge.report_resign(
      game, self.seat, self.no_move_eliminated, self.winner, include_no_move=details
    )


@dataclass(frozen=True)
class ReportedOpening:
  layout: list[int]
  seat: int
  first: int
  direction: int

  def start(self):
    return judge.reported_game(self.layout, self.seat, self.first, self.direction, allow_pass=True)


@dataclass(frozen=True)
class Scenario:
  metadata: dict
  layouts: list
  first: int
  actions: list
  immediate_no_move_elimination: bool = False
  direction: int = 1
  last_flag_draw: bool = False
  allow_pass: bool = False

  @classmethod
  def from_record(cls, record):
    if not isinstance(record, dict) or record.get("ruleset", RULESET) != RULESET:
      raise ValueError(f"scenario must use the {RULESET} ruleset")
    immediate = record.get("immediate_no_move_elimination", False)
    if type(immediate) is not bool:
      raise ValueError("immediate_no_move_elimination must be a boolean")
    last_flag_draw = record.get("last_flag_draw", False)
    if type(last_flag_draw) is not bool:
      raise ValueError("last_flag_draw must be a boolean")
    allow_pass = record.get("allow_pass", False)
    if type(allow_pass) is not bool:
      raise ValueError("allow_pass must be a boolean")
    metadata = record.get("metadata")
    actions = record.get("actions")
    first = record.get("first")
    direction = record.get("direction", 1)
    if not isinstance(metadata, dict) or not isinstance(actions, list) or "layouts" not in record:
      raise ValueError("scenario needs layouts, actions and metadata")
    if type(first) is not int or not 0 <= first < SEATS:
      raise ValueError("scenario first must be a seat ID from 0 to 3")
    if type(direction) is not int or direction not in (-1, 1):
      raise ValueError("scenario direction must be 1 or -1")
    scenario_id, title = metadata.get("id"), metadata.get("title")
    if not isinstance(scenario_id, str) or not re.fullmatch(SCENARIO_ID, scenario_id):
      raise ValueError("scenario metadata.id must be a URL-safe name")
    if not isinstance(title, str) or not title.strip():
      raise ValueError(f"scenario {scenario_id} needs a title")
    target_ply = metadata.get("target_ply")
    if type(target_ply) is not int or not 0 <= target_ply <= len(actions):
      raise ValueError(f"scenario {scenario_id} target_ply is outside the replay")
    details = {"id": scenario_id, "title": title, "target_ply": target_ply}
    for key in ("description", "category", "review_question", "answer"):
      value = metadata.get(key, "")
      if not isinstance(value, str):
        raise ValueError(f"scenario {scenario_id} metadata.{key} must be text")
      details[key] = value
    details["highlights"] = annotations(metadata, len(actions))

    scenario = cls(
      details,
      record["layouts"],
      first,
      actions,
      immediate_no_move_elimination=immediate,
      direction=direction,
      last_flag_draw=last_flag_draw,
      allow_pass=allow_pass,
    )
    expected = metadata.get("expected_actions", [])
    action_limit = PASS_ACTION + int(allow_pass)
    # 棋谱可以记录投降；参考走法只能是轮到该席时的合法动作。
    for name, moves, limit in (
      ("actions", actions, RESIGN_ACTION + SEATS),
      ("expected_actions", expected, action_limit),
    ):
      if not isinstance(moves, list) or any(
        type(action) is not int
        or not (0 <= action < action_limit or RESIGN_ACTION <= action < limit)
        for action in moves
      ):
        raise ValueError(f"scenario {scenario_id} {name} must contain absolute move IDs")
    details["expected_actions"] = expected
    game = scenario.game_at(0)
    for ply in range(len(actions) + 1):
      if ply == target_ply and expected:
        legal = set(game.legal_actions())
        if any(action not in legal for action in expected):
          raise ValueError(f"scenario {scenario_id} has an illegal expected action at ply {ply}")
      if ply < len(actions):
        try:
          game.step(actions[ply])
        except (TypeError, ValueError, OverflowError) as error:
          raise ValueError(
            f"scenario {scenario_id} cannot replay ply {ply + 1}: {error}"
          ) from error
    return scenario

  def game_at(self, ply):
    return judge.replay(
      layouts=self.layouts,
      first=self.first,
      actions=self.actions[:ply],
      immediate_no_move_elimination=self.immediate_no_move_elimination,
      direction=self.direction,
      last_flag_draw=self.last_flag_draw,
      allow_pass=self.allow_pass,
    )


def load_scenarios(paths):
  """读取裁判棋谱 JSON，或直接读取外部对局的复盘文件。"""
  scenarios = []
  for path in paths:
    try:
      if path.suffix.lower() == ".jgs":
        if decode_jgs is None:
          raise ValueError(_NO_IMPORTER)
        records = [scenario_record(decode_jgs(path.read_bytes()), path.stem)]
      else:
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data if isinstance(data, list) else [data]
      scenarios.extend(Scenario.from_record(record) for record in records)
    except (TypeError, ValueError, OverflowError) as error:
      raise ValueError(f"{path}: {error}") from error
  return scenarios


@dataclass
class FourDarkSession:
  """按当前席位维护四暗对局、实战录入与候选分析。"""

  id: str
  game: Game
  mode: str
  seat: int
  teams: tuple[str | None, ...]
  temperature: float
  rng: np.random.Generator
  quiet_urgency_alpha: float = 1.0
  decision: Decision | None = None
  reported_opening: ReportedOpening | None = None
  reports: list[MoveReport | PassReport | ResignReport] = field(default_factory=list)
  report_preview: tuple[int, list] | None = None
  last_flag_options: list = field(default_factory=list)
  last_no_move_seats: list = field(default_factory=list)
  max_plies: int = 0
  human_seats: tuple[int, ...] = ()

  @property
  def length_cutoff(self):
    return 0 < self.max_plies <= self.game.ply

  @property
  def done(self):
    return self.length_cutoff or self.game.done

  def human_turn(self):
    manual = self.game.turn in self.human_seats or (
      self.mode == "human" and self.game.turn == self.seat
    )
    return manual and not self.done

  # 本地实战可切换观察席位；外部棋谱只有录入席的真实信息。
  def state(self):
    multi_view = self.mode in ("live", "watch")
    external = self.mode == "external"
    view = judge.observe_for(
      self.game, 0 if multi_view else self.seat, history_limit=min(1, self.game.ply)
    )
    cells = view["cells"]
    empty_support = [0] * CELLS
    support = None if multi_view else view.get("piece_support")
    status = view["global"]
    quiet = int(status[3])
    legal = []
    if external and not self.done:
      legal = judge.reported_actions(self.game).tolist()
    elif self.human_turn():
      legal = self.game.legal_actions().tolist()
    state = {
      "id": self.id,
      "mode": self.mode,
      "seat": self.seat,
      "turn": self.game.turn,
      "ply": self.game.ply,
      **self.game.status(),
      "direction": self.game.direction,
      "quiet": quiet,
      "first": int(status[11]),
      "quiet_urgency": self.quiet_urgency_alpha > 1,
      "quiet_urgency_alpha": self.quiet_urgency_alpha,
      "quiet_observed": _observed_quiet(quiet, self.quiet_urgency_alpha),
      "alive": status[6:10].astype(bool).tolist(),
      "support": support.tolist() if support is not None else empty_support,
      "legal": legal,
      "history": view["history"].tolist(),
      "north_south": self.teams[0],
      "east_west": self.teams[1],
    }
    if self.max_plies:
      state["max_plies"] = self.max_plies
    if self.mode == "live":
      state["players"] = [
        {"model": model, "human": seat in self.human_seats} for seat, model in enumerate(self.teams)
      ]
    if self.length_cutoff:
      # 训练中的截断优先于该手本来会触发的胜负或和棋。
      state.update(done=True, winner=-1, terminal_reason="LENGTH_LIMIT")
      state["history"][-1][9] = -1
    if multi_view:
      perspectives = []
      for seat in range(SEATS):
        seat_view = view if seat == 0 else judge.observe_for(self.game, seat, history_limit=0)
        seat_support = seat_view.get("piece_support")
        perspectives.append(
          {
            "kinds": seat_view["cells"][:, 2].tolist(),
            "support": seat_support.tolist() if seat_support is not None else empty_support,
          }
        )
      state["perspectives"] = perspectives
      cells[:, 2] = -1
    if external:
      state["report_flags"] = self.last_flag_options
      state["report_retire"] = self.last_no_move_seats
    if self.game.allow_pass:
      state["pass_remaining"] = self.game.pass_remaining
    state["cells"] = cells.tolist()
    return state

  def step(self, action, *, canonical=False):
    self.game.step(action, canonical=canonical)
    self.decision = None

  def move_options(self, action):
    if self.report_preview is None or self.report_preview[0] != action:
      self.report_preview = (action, judge.reported_move_options(self.game, action))
    return self.report_preview[1]

  def _commit_report(self, game, move):
    options = []
    if isinstance(move, MoveReport) and move.outcome:
      options = (
        self.move_options(move.action)
        if game is self.game
        else judge.reported_move_options(game, move.action)
      )
    no_move_seats = move.apply(game, details=True)
    self.game = game
    self.last_no_move_seats = no_move_seats if move.winner is None else []
    self.last_flag_options = [
      option["flag_cells"]
      for option in options
      if option["outcome"] == move.outcome
      and option["flag_captured"] == move.flag_captured
      and tuple(option["flag_cells"]) != move.flag_cells
      and all(
        recorded < 0 or recorded == proposed
        for recorded, proposed in zip(move.flag_cells, option["flag_cells"])
      )
    ]
    self.report_preview = None
    self.decision = None

  def report(self, move):
    self._commit_report(self.game, move)
    self.reports.append(move)

  def _replay_reports(self, reports):
    game = self.reported_opening.start()
    for move in reports:
      move.apply(game)
    return game

  def amend(self, move):
    game = self._replay_reports(self.reports[:-1])
    self._commit_report(game, move)
    self.reports[-1] = move

  def undo(self):
    # 只在撤回时重放，走子时无需为每步另外存一份裁判状态。
    if len(self.reports) == 1:
      self.game = self.reported_opening.start()
      self.last_flag_options = []
      self.last_no_move_seats = []
    else:
      game = self._replay_reports(self.reports[:-2])
      self._commit_report(game, self.reports[-2])
    self.reports.pop()
    self.report_preview = None
    self.decision = None

  # 分析与出招共用该局面缓存；观测指数只影响模型输入中的静默步数。
  def predict(self, policy):
    if self.decision is not None:
      return self.decision
    value = expected_value = None
    # 搜索策略先由其行棋网络给出分布与价值，再在同一局面上做搜索更新。
    searcher = policy if isinstance(policy, SearchPolicy) else None
    view, model_actions, actions = four_dark_policy_inputs(
      self.game, getattr(policy, "history_length", 0)
    )
    if searcher is not None:
      policy = searcher.policy
    if self.quiet_urgency_alpha != 1:
      phase = view["global"].astype(np.float32)
      phase[3] = _observed_quiet(int(phase[3]), self.quiet_urgency_alpha)
      view["global"] = phase
    logits, probabilities, outcome = analyze_policy(
      policy, view, model_actions, np.array([0, len(model_actions)])
    )
    # 低温只改变实际抽样；分析面板始终展示模型在全部合法动作上的原始策略分布。
    sampling_probabilities = probabilities
    if self.temperature not in (0, 1) and hasattr(policy, "predict"):
      sampling_probabilities = softmax(logits, self.temperature)
    if outcome is not None:
      if outcome.ndim == 2:
        value = softmax(outcome[0])[::-1].tolist()
        expected_value = value[0] - value[2]
      else:
        expected_value = float(outcome[0])
    order = np.argsort(-logits, kind="stable")
    self.decision = Decision(
      actions, probabilities, sampling_probabilities, order, value, expected_value
    )
    if searcher is not None:
      self.decision = self._searched(searcher, self.decision, view, model_actions, logits)
    return self.decision

  def _information_state(self, view, model_actions, actions):
    """整理当前行棋席位的信息状态；实战录入只能给出录入席自己的。"""
    if self.reported_opening is None:
      trace_state = information_state(self.game, 0)
      return replace(
        trace_state, observation=view, model_actions=model_actions, step_actions=actions
      )
    opening = self.reported_opening
    if self.game.turn != opening.seat:
      raise ValueError("搜索只能分析录入席自己的回合")
    trace = InformationTrace(
      opening.seat, opening.layout, opening.first, opening.direction, _EXTERNAL_RULES
    )
    game = opening.start()
    for move in self.reports:
      if isinstance(move, ResignReport):
        raise ValueError("投降无法在采样世界中重放")
      trace.before(game)
      move.apply(game)
      trace.after(game, PASS_ACTION if isinstance(move, PassReport) else move.action)
    return trace.state(game, view, model_actions, actions)

  def _searched(self, searcher, decision, view, model_actions, logits):
    """在网络分布上叠加一次搜索更新；无法搜索时保留网络分布并说明原因。"""
    try:
      state = self._information_state(view, model_actions, decision.actions)
      probabilities, record = searcher.distribution(state, self.rng, root_logits=logits)
    except (ValueError, RuntimeError) as error:
      return replace(decision, search={"searched": False, "reason": str(error)})
    summary = {
      key: record[key]
      for key in ("searched", "candidates", "worlds", "rollouts", "seconds", "changed")
      if key in record
    }
    if record.get("worlds") == 0:
      summary["reason"] = "没有抽到与已知信息相容的局面"
    # 概率相同的走法沿用网络的先后次序。
    order = np.lexsort((np.arange(len(probabilities)), -decision.probabilities, -probabilities))
    return replace(
      decision,
      probabilities=probabilities,
      sampling_probabilities=probabilities,
      order=order,
      search=summary,
    )

  def analysis(self, policy, *, recorded_action=None, expected_actions=()):
    decision = self.predict(policy)
    game = self.game
    displayed = decision.order[:_TOP_MOVES].tolist()
    pass_index = np.flatnonzero(decision.actions == PASS_ACTION)
    if pass_index.size and int(pass_index[0]) not in displayed:
      displayed.append(int(pass_index[0]))
    result = {
      "ply": game.ply,
      "seat": game.turn,
      "quiet_urgency_alpha": self.quiet_urgency_alpha,
      "value": decision.value,
      "expected_value": decision.expected_value,
      "search": decision.search,
      "moves": [
        {
          "action": transform_action(int(decision.actions[index]), game.turn),
          "probability": float(decision.probabilities[index]),
        }
        for index in displayed
      ],
    }

    def action_details(action):
      canonical = transform_action(action, -game.turn)
      index = int(np.flatnonzero(decision.actions == canonical)[0])
      return {
        "action": action,
        "probability": float(decision.probabilities[index]),
        "rank": int(np.flatnonzero(decision.order == index)[0]) + 1,
      }

    if recorded_action is not None:
      result["recorded_move"] = action_details(recorded_action)
    if expected_actions:
      result["expected_moves"] = [action_details(action) for action in expected_actions]
    return result


PIECE_NAMES = {
  1: "雷",
  2: "炸",
  3: "旗",
  10: "工",
  20: "排",
  30: "连",
  40: "营",
  50: "团",
  60: "旅",
  70: "师",
  80: "军",
  90: "司",
}
_SELECT_MODEL_HINT = "选择模型后可查看局面分析。"
RESULT_NAMES = {0: "移动", 1: "攻击方胜", 2: "防守方胜", 3: "同归于尽"}

TERRAIN_NAMES = {0: "路", 1: "铁", 2: "营", 3: "本"}


def terrain_at(position: int) -> int:
  return two_dark.TERRAIN[position]


def setup_positions(side: int) -> list[int]:
  start = 0 if side == two_dark.RED else 6
  return [row * 5 + col for row in range(start, start + 6) for col in range(5)]


def parse_setup(value: Any, side: int) -> list[int]:
  """接收 25 枚棋子的紧凑阵型，或含五个空行营的 30 格阵型。"""
  if value is None:
    raise ValueError("布阵不能为空")
  if isinstance(value, str):
    tokens = value.replace(",", " ").split()
  else:
    tokens = list(value)
  values = []
  for token in tokens:
    if isinstance(token, str) and token.strip() in {"?", "暗"}:
      raise ValueError("布阵中不能使用未知棋子")
    try:
      number = int(token)
    except (TypeError, ValueError) as error:
      raise ValueError(f"无法解析棋子编码 {token!r}") from error
    if number not in {0, *PIECE_NAMES}:
      raise ValueError(f"未知棋子编码 {number}")
    values.append(number)
  if len(values) == 25:
    red_standard = []
    cursor = 0
    for position in setup_positions(two_dark.RED):
      if terrain_at(position) != 2:
        red_standard.append(values[cursor])
        cursor += 1
      else:
        red_standard.append(0)
    return side_setup_from_canonical(red_standard, side)
  if len(values) == 30:
    return side_setup_from_canonical(values, side)
  raise ValueError("布阵需要 25 个棋子编码，或按六行输入 30 个槽位")


def setup_text(values: list[int]) -> str:
  return " ".join(str(value) for value in values)


def canonical_setup(values: list[int], side: int) -> list[int]:
  """转成红方标准视角的部署顺序。"""
  return list(values) if side == two_dark.RED else list(reversed(values))


def side_setup_from_canonical(values: list[int], side: int) -> list[int]:
  """把标准视角的部署格映射到指定席位。"""
  return list(values) if side == two_dark.RED else list(reversed(values))


def default_setups(seed: int) -> tuple[list[int], list[int]]:
  environment = two_dark.Environment()
  environment.seed(int(seed))
  return list(environment.generate_red_setup()), list(environment.generate_black_setup())


@dataclass
class TwoDarkPolicy:
  model: Any
  config: dict

  @classmethod
  def load(cls, source, coordinate_format=None):
    """读取双暗旧快照的历史窗口和权重，供手动棋谱推理使用。"""
    import torch

    from junqi.agent import load_move_weights

    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    model, _ = load_move_weights(
      checkpoint, "cpu", ruleset=two_dark.RULESET, coordinate_format=coordinate_format
    )
    return cls(
      model.float().eval(),
      {
        "update": int(checkpoint.get("update", -1)),
        "env_steps_total": int(checkpoint.get("env_steps_total", 0)),
        "history_limit": int(checkpoint["config"]["history_limit"]),
      },
    )


def side_index(side: int) -> int:
  return 0 if side == two_dark.RED else 1


def _event_history(history, viewer, limit):
  rows = np.full((limit, 10), -1, dtype=np.int16)
  recent = history[-limit:]
  viewer_index = side_index(viewer)
  start = limit - len(recent)
  for offset, event in enumerate(recent):
    row = rows[start + offset]
    actor_index = side_index(int(event["actor"]))
    row[0] = (actor_index - viewer_index) % 2
    row[1] = relative_cell(int(event["from"]), viewer)
    row[2] = relative_cell(int(event["to"]), viewer)
    row[3] = int(event["result"])
    row[8] = 0
    for owner_index, position in enumerate(event.get("revealed_flags", [-1, -1])):
      if position is not None and int(position) >= 0:
        row[4 + ((owner_index - viewer_index) % 2)] = relative_cell(int(position), viewer)
    eliminated = int(event.get("eliminated", 0))
    for owner_index in range(2):
      if eliminated & (1 << owner_index):
        row[8] |= 1 << ((owner_index - viewer_index) % 2)
    winner = event.get("winner")
    row[9] = -1 if winner is None else (side_index(int(winner)) - viewer_index) % 2
  return rows


def relative_cell(position: int, viewer: int) -> int:
  return position if viewer == two_dark.RED else two_dark.CELLS - 1 - position


def recorded_observation(
  viewer,
  *,
  board,
  history,
  history_limit,
  moved,
  known_engineer,
  revealed_flags,
  winner,
  done,
  quiet_plies,
  first_side,
):
  """把手动录入的公开战果编码为旧双人模型使用的本席输入。"""
  import torch

  viewer_index = side_index(viewer)
  cells = np.full((two_dark.CELLS, 8), -1, dtype=np.int16)
  support = np.zeros(two_dark.CELLS, dtype=np.int32)
  for relative in range(two_dark.CELLS):
    absolute = relative if viewer == two_dark.RED else two_dark.CELLS - 1 - relative
    value = board[absolute]
    owner = 0 if value > 0 else 1 if value < 0 else None
    cells[relative, 0] = two_dark.TERRAIN[absolute]
    cells[relative, 1] = -1 if owner is None else (owner - viewer_index) % 2
    if owner is not None:
      kind = PIECE_TO_KIND[abs(value)] if owner == viewer_index else -1
      cells[relative, 2] = kind
      if revealed_flags[owner] == absolute:
        cells[relative, 3] = 11
        support[relative] = 1 << 11
      elif known_engineer[absolute]:
        cells[relative, 3] = 0
        support[relative] = 1
      elif owner == viewer_index:
        support[relative] = 1 << kind
      else:
        support[relative] = (1 << two_dark.PIECE_KINDS) - 1
      cells[relative, 4] = int(moved[absolute])
      cells[relative, 5] = int(known_engineer[absolute])
    else:
      cells[relative, 2:6] = -1
      support[relative] = 0
    cells[relative, 6:8] = 0
  alive = [any(value > 0 for value in board), any(value < 0 for value in board)]
  winner = -1 if winner is None else (side_index(winner) - viewer_index) % 2
  global_state = np.array(
    [
      0,
      0,
      len(history),
      quiet_plies,
      int(done),
      winner,
      int(alive[viewer_index]),
      int(alive[(viewer_index + 1) % 2]),
      0,
      0,
      len(history),
      (side_index(first_side) - viewer_index) % 2,
    ],
    dtype=np.int32,
  )
  return {
    "cells": torch.from_numpy(cells[None]),
    "history": torch.from_numpy(_event_history(history, viewer, history_limit)[None]),
    "global": torch.from_numpy(global_state[None]),
    "piece_support": torch.from_numpy(support[None]),
  }


class TwoDarkSession:
  """按录入战果推进双暗实战，只用本席可见信息生成模型建议。"""

  def __init__(self, policy: TwoDarkPolicy | None = None, session_dir: Path | None = None):
    self.policy = policy
    self.session_dir = session_dir or PROJECT_ROOT / "artifacts" / "human_sessions"
    self.lock = threading.RLock()
    self.seed = 20261122
    self.my_side = two_dark.RED
    self.first_side = two_dark.RED
    self.environment = two_dark.Environment()
    self.board: list[int] = [0] * two_dark.CELLS
    self.moved: list[bool] = [False] * two_dark.CELLS
    self.known_engineer: list[bool] = [False] * two_dark.CELLS
    self.revealed_flags: list[int | None] = [None, None]
    self.current_player = two_dark.RED
    self.done = False
    self.winner: int | None = None
    self.quiet_plies = 0
    self.history: list[dict[str, Any]] = []
    self.snapshots: list[dict[str, Any]] = []
    self.red_setup: list[int] = []
    self.black_setup: list[int] = []
    self.reset()

  def reset(
    self,
    *,
    seed: int | None = None,
    my_side: int | None = None,
    red_setup: Any = None,
    black_setup: Any = None,
  ):
    with self.lock:
      if seed is not None:
        self.seed = int(seed)
      if my_side in (two_dark.RED, two_dark.BLACK):
        self.my_side = int(my_side)
      generated_red, generated_black = default_setups(self.seed)
      self.red_setup = (
        parse_setup(red_setup, two_dark.RED) if red_setup is not None else generated_red
      )
      self.black_setup = (
        parse_setup(black_setup, two_dark.BLACK) if black_setup is not None else generated_black
      )
      self.environment = two_dark.Environment()
      self.environment.seed(self.seed)
      self.environment.reset(self.red_setup, self.black_setup)
      self.board = list(self.environment.perfect_state())
      self.moved = [False] * two_dark.CELLS
      self.known_engineer = [False] * two_dark.CELLS
      self.revealed_flags = [None, None]
      self.current_player = two_dark.RED
      self.done = False
      self.winner = None
      self.quiet_plies = 0
      self.history = []
      self.snapshots = []
      self._save_session()

  def set_side(self, side: int) -> dict[str, Any]:
    """保留盘面，切换显示和操作席位。"""
    with self.lock:
      side = int(side)
      if side not in (two_dark.RED, two_dark.BLACK):
        raise ValueError("我方必须是红方或黑方")
      self.my_side = side
      self._save_session()
      return self.state()

  def _snapshot(self) -> dict[str, Any]:
    return {
      "board": self.board[:],
      "moved": self.moved[:],
      "known_engineer": self.known_engineer[:],
      "revealed_flags": self.revealed_flags[:],
      "current_player": self.current_player,
      "done": self.done,
      "winner": self.winner,
      "quiet_plies": self.quiet_plies,
      "history": copy.deepcopy(self.history),
    }

  def _restore(self, snapshot: dict[str, Any]):
    self.board = list(snapshot["board"])
    self.moved = list(snapshot["moved"])
    self.known_engineer = list(snapshot["known_engineer"])
    self.revealed_flags = list(snapshot["revealed_flags"])
    self.current_player = int(snapshot["current_player"])
    self.done = bool(snapshot["done"])
    self.winner = snapshot["winner"]
    self.quiet_plies = int(snapshot["quiet_plies"])
    self.history = copy.deepcopy(snapshot["history"])
    self._sync_engine()

  def _sync_engine(self):
    if self.done:
      return
    self.environment.load_board_state(self.board, self.current_player)

  def _public_value(self, position: int) -> dict[str, Any]:
    value = self.board[position]
    owner = 0 if value > 0 else 1 if value < 0 else None
    piece_type = abs(value) if value else 0
    public_type = piece_type if owner is not None and owner == side_index(self.my_side) else None
    if owner is not None and self.revealed_flags[owner] == position:
      public_type = 3
    elif owner is not None and self.known_engineer[position]:
      public_type = 10
    return {
      "position": position,
      "row": position // 5,
      "col": position % 5,
      "terrain": terrain_at(position),
      "terrain_name": TERRAIN_NAMES.get(terrain_at(position), "路"),
      "owner": owner,
      "owner_name": "红" if owner == 0 else "黑" if owner == 1 else "",
      "type": public_type,
      "label": PIECE_NAMES.get(public_type, "暗" if owner is not None else ""),
      "hidden": owner is not None and public_type is None,
      "moved": bool(self.moved[position]) if owner is not None else False,
    }

  def _legal_actions(self) -> list[int]:
    if self.done:
      return []
    self._sync_engine()
    return [int(action) for action in self.environment.legal_actions(self.current_player)]

  def _check_move(self, source: int, destination: int):
    """己方使用已知棋种验步；对方暗子枚举可移动棋种，检验这一步是否可能。"""
    direct = self.environment.check_move(source, destination)
    if bool(direct["legal"]):
      return direct
    value = int(self.board[source])
    owner_index = 0 if value > 0 else 1 if value < 0 else None
    if owner_index is None or owner_index == side_index(self.my_side):
      return direct
    original = value
    sign = 1 if value > 0 else -1
    for piece_type in (10, 20, 30, 40, 50, 60, 70, 80, 90, 2):
      self.board[source] = sign * piece_type
      try:
        self._sync_engine()
        candidate = self.environment.check_move(source, destination)
        if bool(candidate["legal"]):
          return candidate
      finally:
        self.board[source] = original
        self._sync_engine()
    return direct

  def _model_observation(self, viewer):
    return recorded_observation(
      viewer,
      board=self.board,
      history=self.history,
      history_limit=int(self.policy.config["history_limit"]) if self.policy else 32,
      moved=self.moved,
      known_engineer=self.known_engineer,
      revealed_flags=self.revealed_flags,
      winner=self.winner,
      done=self.done,
      quiet_plies=self.quiet_plies,
      first_side=self.first_side,
    )

  def suggest(self, count: int = 8) -> dict[str, Any]:
    with self.lock:
      if self.current_player != self.my_side:
        return {"available": False, "reason": "当前是对手行动，请先在第三方 App 中记录对手走法。"}
      legal = self._legal_actions()
      if not legal:
        return {"available": False, "reason": "当前没有合法动作"}
      if self.policy is None:
        return {"available": False, "reason": _SELECT_MODEL_HINT}
      import torch

      viewer = self.current_player
      legal_tensor = self._relative_actions(legal, viewer)
      with torch.inference_mode():
        logits, outcome_logits = self.policy.model(
          self._model_observation(viewer), legal_tensor, return_outcome_logits=True
        )
        probabilities = logits.softmax(-1)[0]
        outcome = outcome_logits.softmax(-1)[0]
      return {
        "available": True,
        "model": self.policy.config if self.policy else None,
        "current_player": self.current_player,
        "value": {
          "loss": float(outcome[0]),
          "draw": float(outcome[1]),
          "win": float(outcome[2]),
          "score": float(outcome[2] - outcome[0]),
        },
        "suggestions": self._rank_moves(legal, probabilities, count),
      }

  @staticmethod
  def _relative_actions(legal, viewer):
    import torch

    return torch.tensor(
      [
        [
          relative_cell(action // two_dark.CELLS, viewer) * two_dark.CELLS
          + relative_cell(action % two_dark.CELLS, viewer)
          for action in legal
        ]
      ],
      dtype=torch.int64,
    )

  def _rank_moves(self, legal, probabilities, count):
    order = probabilities.argsort(descending=True, stable=True)[: max(1, int(count))].tolist()
    suggestions = []
    for index in order:
      source, destination = divmod(legal[index], two_dark.CELLS)
      suggestions.append(
        {
          "from": source,
          "to": destination,
          "probability": float(probabilities[index]),
          "move": self._move_text(source, destination),
        }
      )
    return suggestions

  @staticmethod
  def _move_text(source: int, destination: int) -> str:
    sr, sc = divmod(source, 5)
    dr, dc = divmod(destination, 5)
    return f"{sr + 1},{sc + 1} → {dr + 1},{dc + 1}"

  def commit(
    self,
    source: int,
    destination: int,
    result: int,
    reveal_type: int | None = None,
    engineer_revealed: bool = False,
    attacker_marshal: bool = False,
    defender_marshal: bool = False,
    flag_positions: dict[str, Any] | None = None,
    terminal: bool = False,
    winner: int | None = None,
  ) -> dict[str, Any]:
    with self.lock:
      if self.done:
        raise ValueError("对局已经结束")
      source = int(source)
      destination = int(destination)
      result = int(result)
      if source < 0 or destination < 0 or source >= two_dark.CELLS or destination >= two_dark.CELLS:
        raise ValueError("格子编号越界")
      if result not in RESULT_NAMES:
        raise ValueError("战斗结果必须是 0、1、2、3")
      self._sync_engine()
      legality = self._check_move(source, destination)
      if not bool(legality["legal"]):
        raise ValueError(f"非法动作：{legality['code']}")
      actor = self.current_player
      actor_index = side_index(actor)
      defender_index = 1 - actor_index
      source_value = int(self.board[source])
      target_value = int(self.board[destination])
      source_known_engineer = bool(self.known_engineer[source])
      viewer_index = side_index(self.my_side)
      attacker_is_marshal = (abs(source_value) == 90 and actor_index == viewer_index) or bool(
        attacker_marshal
      )
      defender_is_marshal = target_value != 0 and (
        (abs(target_value) == 90 and defender_index == viewer_index)
        or reveal_type == 90
        or bool(defender_marshal)
      )
      selected_flags = self._parse_flag_positions(flag_positions)
      marshal_owners = set()
      if attacker_is_marshal and result in (2, 3):
        marshal_owners.add(actor_index)
      if defender_is_marshal and result in (1, 3):
        marshal_owners.add(defender_index)
      for owner_index in marshal_owners:
        if self.revealed_flags[owner_index] is not None:
          continue
        if selected_flags[owner_index] is None and owner_index != side_index(self.my_side):
          side_name = "红方" if owner_index == 0 else "黑方"
          raise ValueError(f"{side_name}司令阵亡，请选择该方军旗所在的大本营")
      shadow_flag_captured = (
        target_value != 0
        and abs(target_value) == 3
        and (0 if target_value > 0 else 1) == defender_index
        and not terminal
        and reveal_type != 3
      )
      if shadow_flag_captured:
        # 未录入夺旗时保留对方旗位，避免辅助验步用的假设身份直接判终局。
        target_value = (1 if defender_index == 0 else -1) * 20
      if target_value == 0 and result != 0:
        raise ValueError("目标为空时只能标记为移动")
      if target_value != 0 and result == 0:
        raise ValueError("目标有棋子时必须标记战斗结果")
      if reveal_type is not None and int(reveal_type) not in PIECE_NAMES:
        raise ValueError("揭示棋子编码无效")
      revealed_flags: list[int | None] = [-1, -1]
      self.snapshots.append(self._snapshot())
      if shadow_flag_captured:
        self.board[destination] = target_value
      if attacker_is_marshal and result in (2, 3):
        flag_position = self._reveal_flag(actor_index, selected_flags[actor_index])
        if flag_position is not None:
          revealed_flags[actor_index] = flag_position
      if defender_is_marshal and result in (1, 3):
        flag_position = self._reveal_flag(defender_index, selected_flags[defender_index])
        if flag_position is not None:
          revealed_flags[defender_index] = flag_position
      self.board[source] = 0
      self.moved[source] = False
      self.known_engineer[source] = False
      eliminated = 0
      if result in (0, 1):
        self.board[destination] = source_value
        self.moved[destination] = True
        self.known_engineer[destination] = bool(source_known_engineer or engineer_revealed)
      elif result == 2:
        # 防守方留在原格，沿用该棋子此前的移动标记。
        pass
      else:
        self.board[destination] = 0
        self.moved[destination] = False
        self.known_engineer[destination] = False
      if result in (2, 3) and reveal_type is not None and self.board[destination] != 0:
        self.board[destination] = (1 if defender_index == 0 else -1) * int(reveal_type)
        self.known_engineer[destination] = int(reveal_type) == 10
        self.revealed_flags[defender_index] = (
          destination if int(reveal_type) == 3 else self.revealed_flags[defender_index]
        )
        if int(reveal_type) == 3:
          revealed_flags[defender_index] = destination
      if result == 1 and reveal_type == 3:
        revealed_flags[defender_index] = destination
        self.revealed_flags[defender_index] = destination
      if shadow_flag_captured:
        flag_value = 1 if defender_index == 0 else -1
        if not any(value == flag_value * 3 for value in self.board):
          headquarters = [1, 3] if defender_index == 0 else [56, 58]
          replacement = next(
            (position for position in headquarters if position != destination), headquarters[0]
          )
          self.board[replacement] = flag_value * 3
      if terminal:
        self.done = True
        self.winner = int(winner) if winner in (two_dark.RED, two_dark.BLACK) else actor
        eliminated |= 1 << defender_index if self.winner == actor else 1 << actor_index
      self.quiet_plies = self.quiet_plies + 1 if result == 0 else 0
      event = {
        "ply": len(self.history) + 1,
        "from": source,
        "to": destination,
        "actor": actor,
        "result": result,
        "result_name": RESULT_NAMES[result],
        "revealed_flags": revealed_flags,
        "eliminated": eliminated,
        "winner": self.winner,
      }
      self.history.append(event)
      if not self.done:
        self.current_player = -actor
        try:
          self._sync_engine()
        except Exception:
          snapshot = self.snapshots.pop()
          self._restore(snapshot)
          raise
        if self.environment.game_over:
          self.done = True
          native_winner = int(self.environment.winner)
          self.winner = native_winner if native_winner in (two_dark.RED, two_dark.BLACK) else None
      self._save_session()
      return self.state()

  @staticmethod
  def _parse_flag_positions(flag_positions: dict[str, Any] | None) -> list[int | None]:
    values = [None, None]
    if not flag_positions:
      return values
    for owner_index, key, allowed in (
      (0, "red", {1, 3}),
      (1, "black", {56, 58}),
    ):
      value = flag_positions.get(key)
      if value in (None, "", 0):
        continue
      position = int(value)
      if position not in allowed:
        raise ValueError("军旗位置必须选择对应方的大本营")
      values[owner_index] = position
    return values

  def _reveal_flag(self, owner_index: int, selected_position: int | None = None) -> int | None:
    flag_value = 3 if owner_index == 0 else -3
    existing = next(
      (position for position, value in enumerate(self.board) if value == flag_value), None
    )
    if existing is None:
      return None
    if selected_position is not None and selected_position != existing:
      target_value = self.board[selected_position]
      self.board[existing] = target_value
      self.board[selected_position] = flag_value
      existing = selected_position
    self.revealed_flags[owner_index] = existing
    return existing

  def undo(self) -> dict[str, Any]:
    with self.lock:
      if not self.snapshots:
        raise ValueError("没有可撤销的动作")
      self._restore(self.snapshots.pop())
      self._save_session()
      return self.state()

  def swap_setup(self, source: int, destination: int) -> dict[str, Any]:
    """交换所选一方初始阵型中的两枚棋子。"""
    with self.lock:
      if self.history or self.done:
        raise ValueError("布阵只能在开局前编辑")
      source = int(source)
      destination = int(destination)
      if source == destination or not (
        0 <= source < two_dark.CELLS and 0 <= destination < two_dark.CELLS
      ):
        raise ValueError("请选择两个不同的棋子")
      source_value = int(self.board[source])
      destination_value = int(self.board[destination])
      my_owner = side_index(self.my_side)
      if source_value == 0 or destination_value == 0:
        raise ValueError("只能交换两个棋子，行营和空位不能作为交换对象")
      source_owner = 0 if source_value > 0 else 1
      destination_owner = 0 if destination_value > 0 else 1
      if source_owner != my_owner or destination_owner != my_owner:
        raise ValueError("布阵编辑只能交换己方棋子")
      positions = setup_positions(self.my_side)
      try:
        source_slot = positions.index(source)
        destination_slot = positions.index(destination)
      except ValueError as error:
        raise ValueError("所选格子不在己方布阵区") from error
      setup = self.red_setup if self.my_side == two_dark.RED else self.black_setup
      updated = list(setup)
      updated[source_slot], updated[destination_slot] = (
        updated[destination_slot],
        updated[source_slot],
      )
      mine_rows = (0, 1) if self.my_side == two_dark.RED else (10, 11)
      for position, value in ((source, destination_value), (destination, source_value)):
        if abs(int(value)) == 1 and position // 5 not in mine_rows:
          raise ValueError(f"雷只能布置在己方最后两排，当前目标是第 {position // 5 + 1} 排")
      red, black = (
        (updated, self.black_setup) if self.my_side == two_dark.RED else (self.red_setup, updated)
      )
      # 裁判认可后才换掉阵型；被拒的交换不留下半改的布阵，页面收到的是可读的提示。
      try:
        self.environment.reset(red, black)
      except RuntimeError as error:
        self.environment.reset(self.red_setup, self.black_setup)
        raise ValueError("交换后的阵型不合布阵规则") from error
      self.red_setup, self.black_setup = red, black
      self.board = list(self.environment.perfect_state())
      self.moved = [False] * two_dark.CELLS
      self.known_engineer = [False] * two_dark.CELLS
      self.revealed_flags = [None, None]
      self.current_player = two_dark.RED
      self.done = False
      self.winner = None
      self.quiet_plies = 0
      self.snapshots = []
      self._save_session()
      return self.state()

  def _save_session(self):
    self.session_dir.mkdir(parents=True, exist_ok=True)
    target = self.session_dir / "current.json"
    temporary = target.with_name(".current.json.tmp")
    temporary.write_text(json.dumps(self.export(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, target)

  def export(self) -> dict[str, Any]:
    public_history = copy.deepcopy(self.history)
    public_board = []
    for position, value in enumerate(self.board):
      item = self._public_value(position)
      item["value"] = (
        value
        if item["owner"] == side_index(self.my_side)
        else (1 if value > 0 else -1 if value < 0 else 0)
      )
      public_board.append(item)
    return {
      "format": "deepjunqi-human-session-v1",
      "ruleset": "two-dark-v1",
      "seed": self.seed,
      "my_side": self.my_side,
      "first_side": self.first_side,
      "current_player": self.current_player,
      "done": self.done,
      "winner": self.winner,
      "ply": len(self.history),
      "my_setup": setup_text(
        canonical_setup(
          self.red_setup if self.my_side == two_dark.RED else self.black_setup,
          self.my_side,
        )
      ),
      "board": public_board,
      "history": public_history,
      "model": self.policy.config if self.policy else None,
    }

  def at_ply(self, ply: int):
    """历史查询使用独立裁判，避免回看修改当前局面或把未来战果带入观测。"""
    if type(ply) is not int or not 0 <= ply <= len(self.history):
      raise ValueError("历史步数超出当前棋谱")
    if ply == len(self.history):
      return self
    position = copy.copy(self)
    position.environment = two_dark.Environment()
    position._restore(self.snapshots[ply])
    return position

  def _display_history(self):
    # 从落子前的快照取棋名；同步外部棋谱时，只展示本席棋子或当时已公开的工兵。
    moves = []
    for event, before in zip(self.history, self.snapshots):
      src = event["from"]
      piece = abs(before["board"][src]) if event["actor"] == self.my_side else None
      if before["known_engineer"][src]:
        piece = 10
      moves.append({**event, "piece": PIECE_NAMES.get(piece)})
    return moves

  def state(self) -> dict[str, Any]:
    # 对手回合只录入公开走法，页面不能借合法落点识别内部影子棋种。
    legal = (
      set(self._legal_actions()) if not self.done and self.current_player == self.my_side else set()
    )
    sources = {action // two_dark.CELLS for action in legal}
    destinations = {action % two_dark.CELLS for action in legal}
    cells = []
    for position in range(two_dark.CELLS):
      cell = self._public_value(position)
      cell["legal_source"] = position in sources
      cell["legal_dest"] = position in destinations
      cells.append(cell)
    return {
      "ruleset": "two-dark-v1",
      "seed": self.seed,
      "my_side": self.my_side,
      "current_player": self.current_player,
      "done": self.done,
      "winner": self.winner,
      "ply": len(self.history),
      "quiet_plies": self.quiet_plies,
      "cells": cells,
      "legal_actions": sorted(legal),
      "history": self._display_history(),
      "my_setup": setup_text(
        canonical_setup(
          self.red_setup if self.my_side == two_dark.RED else self.black_setup,
          self.my_side,
        )
      ),
      "model": self.policy.config if self.policy else None,
      "model_error": _SELECT_MODEL_HINT if self.policy is None else None,
      "setup_editable": not self.history and not self.done,
    }

  def request(self, operation, data):
    if operation in ("position", "suggest"):
      position = self.at_ply(data.get("ply", len(self.history)))
      if operation == "position":
        return position.state()
      return position.suggest(data.get("count", 4))
    if operation == "restart":
      # 第一步落子前的快照包含双方手动编辑过的布阵。
      with self.lock:
        if self.snapshots:
          self._restore(self.snapshots[0])
          self.snapshots.clear()
          self._save_session()
        return self.state()
    if operation == "new":
      self.reset(
        seed=data.get("seed"),
        my_side=int(data.get("my_side", two_dark.RED)),
        red_setup=data.get("red_setup"),
        black_setup=data.get("black_setup"),
      )
      return self.state()
    if operation == "set-side":
      return self.set_side(data["my_side"])
    if operation == "commit":
      if data.get("ply", len(self.history)) != len(self.history):
        raise ValueError("棋局已更新。")
      return self.commit(
        data["from"],
        data["to"],
        data["result"],
        data.get("reveal_type"),
        bool(data.get("engineer_revealed")),
        bool(data.get("attacker_marshal")),
        bool(data.get("defender_marshal")),
        data.get("flag_positions"),
        bool(data.get("terminal")),
        data.get("winner"),
      )
    if operation == "undo":
      return self.undo()
    if operation == "swap":
      return self.swap_setup(data["from"], data["to"])
    if operation == "export":
      return self.export()
    raise ValueError("未知的双暗操作")


class TwoDarkLiveSession(TwoDarkSession):
  """本地完整对局由原生裁判结算；回看时从原布阵重放到指定步。"""

  def __init__(
    self, seed, players, policies, *, temperature=0, setups=None, repetition_rule="threefold"
  ):
    self.lock = threading.RLock()
    self.seed = seed
    self.players = players
    self.temperature = temperature
    self.repetition_rule = repetition_rule
    self.teacher = None
    self.policies = policies
    self.red_setup, self.black_setup = default_setups(seed) if setups is None else setups
    self.environment = two_dark.Environment()
    self.environment.seed(seed)
    if repetition_rule != "threefold":
      self.environment.configure_rules(judge.TWO_DARK_REPETITION_MODES[repetition_rule])
    self.environment.reset(self.red_setup, self.black_setup)
    self.first_side = two_dark.RED
    self.history = []
    self.moved = [False] * two_dark.CELLS
    self._read_position()

  def _read_position(self):
    env = self.environment
    self.done = env.game_over
    self.current_player = self.my_side = env.current_player or self.first_side
    self.winner = env.winner or None
    self.policy = self.policies.get(self.players[side_index(self.current_player)]["model"])
    self.quiet_plies = env.no_capture_ply
    self.board = env.perfect_state()
    self.revealed_flags = [
      next((i for i, value in enumerate(self.board) if value == 3 * side), None)
      if env.is_field_marshal_dead(side)
      else None
      for side in (two_dark.RED, two_dark.BLACK)
    ]
    red, black = env.piece_support(two_dark.RED), env.piece_support(two_dark.BLACK)
    self.known_engineer = [(black[i] if v > 0 else red[i]) == 1 for i, v in enumerate(self.board)]

  def _legal_actions(self):
    return [] if self.done else self.environment.legal_actions(self.current_player)

  def _model_observation(self, viewer):
    view = super()._model_observation(viewer)
    support = self.environment.piece_support(viewer)
    view["piece_support"][0].numpy()[:] = support if viewer == two_dark.RED else support[::-1]
    return view

  def play(self, action):
    if type(action) is not int or action not in self._legal_actions():
      raise ValueError("当前局面不能这样走。")
    src, dst = divmod(action, two_dark.CELLS)
    actor, flags = self.current_player, self.revealed_flags
    piece, revealed = PIECE_NAMES[abs(self.board[src])], self.known_engineer[src]
    result = self.environment.step(src, dst)
    self.moved[src] = False
    self._read_position()
    self.moved[dst] = bool(self.board[dst]) and (result in (0, 1) or self.moved[dst])
    self.history.append(
      {
        "from": src,
        "to": dst,
        "actor": actor,
        "piece": piece,
        "revealed": revealed,
        "result": result,
        "result_name": RESULT_NAMES.get(result, "夺旗"),
        "revealed_flags": [b if a != b else None for a, b in zip(flags, self.revealed_flags)],
        "winner": self.winner,
      }
    )

  def reopen(self, players, temperature, repetition_rule=None):
    """重开与回看共用本局实际布阵，生成器只用于抽取新阵。"""
    return TwoDarkLiveSession(
      self.seed,
      players,
      self.policies,
      temperature=temperature,
      setups=(self.red_setup.copy(), self.black_setup.copy()),
      repetition_rule=repetition_rule or self.repetition_rule,
    )

  def at_ply(self, ply):
    if type(ply) is not int or not 0 <= ply <= len(self.history):
      raise ValueError("历史步数超出当前棋谱。")
    if ply == len(self.history):
      return self
    position = self.reopen(self.players, self.temperature)
    for event in self.history[:ply]:
      position.play(event["from"] * two_dark.CELLS + event["to"])
    return position

  def _display_history(self):
    return self.history.copy()

  def state(self):
    state = super().state()
    state.update(
      players=self.players,
      setup_editable=False,
      model_error=None,
      repetition_rule=self.repetition_rule,
    )
    for i, cell in enumerate(state["cells"]):
      cell["face"] = PIECE_NAMES.get(abs(self.board[i]), "")
      cell["revealed"] = self.known_engineer[i] or i in self.revealed_flags
    return state

  def suggest(self, count=10):
    if self.policy or self.done:
      return super().suggest(count)
    player = self.players[side_index(self.current_player)]
    if player["human"]:
      return {"available": False, "reason": "真人执棋"}
    legal = self._legal_actions()
    if player["model"] == "strong" and legal:
      import torch

      from junqi.heuristics import HiddenMacV7Teacher

      if self.teacher is None:
        self.teacher = HiddenMacV7Teacher()
      actions = self._relative_actions(legal, self.current_player)
      _, scores = self.teacher.choose(
        self._model_observation(self.current_player), actions, torch.tensor([len(legal)])
      )
      probabilities = (scores[0] / self.teacher.temperature).softmax(-1)
      return {
        "available": True,
        "value": None,
        "suggestions": self._rank_moves(legal, probabilities, count),
      }
    return {
      "available": bool(legal),
      "value": None,
      "suggestions": [
        {"from": a // two_dark.CELLS, "to": a % two_dark.CELLS, "probability": 1 / len(legal)}
        for a in legal[:count]
      ],
    }

  def live_request(self, operation, data):
    ply = data.get("ply", len(self.history))
    if operation in ("position", "suggest"):
      frame = self.at_ply(ply)
      if operation == "position":
        return frame.state()
      observer = data.get("model")
      if observer is not None and frame.players[side_index(frame.current_player)]["human"]:
        if not isinstance(observer, str) or observer not in self.policies:
          raise ValueError("找不到分析模型。")
        # 分析只读取当前行动席的观测，真人仍保留全部执棋权。
        frame = copy.copy(frame)
        frame.policy = self.policies[observer]
      return frame.suggest(data.get("count", 10))
    if ply != len(self.history) or self.done:
      raise ValueError("棋局已更新。")
    human = self.players[side_index(self.current_player)]["human"]
    if operation == "move" and human:
      self.play(data["action"])
    elif operation == "advance" and not human:
      legal = self._legal_actions()
      if self.players[side_index(self.current_player)]["model"] == "random":
        action = int(np.random.default_rng().choice(legal))
      else:
        moves = self.suggest(len(legal) if self.temperature else 1)["suggestions"]
        move = moves[0]
        if self.temperature:
          # 用全部合法走法采样，界面的候选显示条数仅影响展示。
          weights = np.array([item["probability"] for item in moves])
          if self.temperature == 0.5:
            weights **= 2
          move = moves[np.random.default_rng().choice(len(moves), p=weights / weights.sum())]
        action = move["from"] * two_dark.CELLS + move["to"]
      self.play(action)
    else:
      raise ValueError("当前席位不能执行此操作。")
    return self.state()


class Workbench:
  def __init__(
    self,
    models,
    setup=None,
    layout_label="随机合法布阵",
    scenarios=(),
    *,
    device="cpu",
    threads=4,
    precision="fp32",
  ):
    self.device = device
    self.precision = precision
    self.threads = threads
    self.two_policies = {}
    self.manual_game = None
    self.two_games = {}
    self.policies = {model_id: policy for model_id, _, policy in models}
    self.setup = setup
    self.sessions = {}
    self.lock = Lock()
    self.scenarios = {}
    for scenario in scenarios:
      scenario_id = scenario.metadata["id"]
      if scenario_id in self.scenarios:
        raise ValueError(f"duplicate scenario id: {scenario_id}")
      self.scenarios[scenario_id] = scenario
    topology = board()
    self.config = {
      "board": {key: topology[key].tolist() for key in _BOARD_FIELDS},
      "models": [{"id": model_id, "label": label} for model_id, label, _ in models],
      "two_models": [],
      "two_model": None,
      "layouts": layout_label,
      "deployment_cells": topology["deployment_cells"].tolist(),
      "kind_counts": list(INVENTORY),
      "external_play": _EXTERNAL_PLAY,
      "pass_action": PASS_ACTION,
      "pass_limit": PASS_LIMIT,
      "max_plies": FOUR_DARK_LENGTH_LIMIT,
      "resign_supported": callable(judge.report_resign),
      "scenarios": [
        {key: item.metadata[key] for key in ("id", "title", "category", "target_ply")}
        for item in self.scenarios.values()
      ],
    }

  def add_model(self, ruleset, name, source, coordinate_format=None, *, search=None):
    """命令行与文件选择器共用加载入口；完整校验通过后才发布模型。

    `search` 给出 `SearchPolicy` 的参数时，四暗权重以带搜索的策略发布。
    """
    if ruleset not in MODEL_RULESETS or not name.strip():
      raise RequestError("请选择玩法和模型文件。")
    try:
      import torch

      torch.set_num_threads(self.threads)
      if ruleset == RULESET:
        policy = CheckpointPolicy(source, self.device, precision=self.precision)
        required = [
          key
          for key in ("piece_support", "capture_counts")
          if getattr(policy, f"requires_{key}", False)
        ]
        if required and set(required).difference(Game().observe(history_limit=0)):
          raise ValueError("当前裁判缺少模型所需的观测字段，请重新构建。")
        if search is not None:
          policy = SearchPolicy(policy, **search)
      else:
        policy = TwoDarkPolicy.load(source, coordinate_format)
    except Exception as error:
      raise RequestError(f"无法将 {name} 载入当前玩法，请确认权重文件与玩法匹配。") from error

    with self.lock:
      four = ruleset == RULESET
      models = self.config["models" if four else "two_models"]
      labels = {item["label"] for item in models}
      label = name
      suffix = 1
      while label in labels:
        suffix += 1
        label = f"{name} ({suffix})"
      model = {"id": token_hex(16), "label": label}
      models.append(model)
      policies = self.policies if four else self.two_policies
      policies[model["id"]] = policy
      if not four:
        self.select_two_model(model["id"])
      return model

  def select_two_model(self, model_id):
    if not isinstance(model_id, str) or model_id not in self.two_policies:
      raise RequestError("找不到选定的双暗模型。")
    self.config["two_model"] = model_id
    if self.manual_game is not None:
      self.manual_game.policy = self.two_policies[model_id]

  def two_dark_request(self, operation, data):
    with self.lock:
      if operation.endswith("/restart"):
        data = {**data, "opening_id": operation.removesuffix("/restart")}
        operation = "live"
      if operation == "live":
        players = _read_players(data, 2, self.two_policies.keys() | {"strong", "random"})
        temperature = data.get("temperature", 0)
        if type(temperature) not in (int, float) or temperature not in (0, 0.5, 1):
          raise RequestError("未知的模型出招方式。")
        opening = self._opening(data, self.two_games)
        repetition_rule = data.get(
          "repetition_rule", getattr(opening, "repetition_rule", "threefold")
        )
        if (
          not isinstance(repetition_rule, str)
          or repetition_rule not in judge.TWO_DARK_REPETITION_MODES
        ):
          raise RequestError("未知的重复走子规则。")
        if opening is None:
          seed = int(np.random.default_rng().integers(2**31))
          game = TwoDarkLiveSession(
            seed,
            players,
            self.two_policies,
            temperature=temperature,
            repetition_rule=repetition_rule,
          )
        else:
          game = opening.reopen(players, temperature, repetition_rule)
        game_id = token_hex(16)
        if len(self.two_games) == _MAX_SESSIONS:
          self.two_games.pop(next(iter(self.two_games)))
        self.two_games[game_id] = game
        return {**game.state(), "id": game_id}
      if "/" in operation:
        game_id, action = operation.split("/", 1)
        game = self.two_games.get(game_id)
        if game is None:
          raise RequestError("找不到这盘棋。", HTTPStatus.NOT_FOUND)
        try:
          return game.live_request(action, data)
        except (KeyError, TypeError, ValueError) as error:
          raise RequestError(str(error)) from error
      if operation == "select-model":
        self.select_two_model(data.get("model"))
        operation = "position"
      if self.manual_game is None:
        self.manual_game = TwoDarkSession(self.two_policies.get(self.config["two_model"]))
      try:
        return self.manual_game.request(operation, data)
      except (KeyError, TypeError, ValueError) as error:
        raise RequestError(str(error)) from error

  def opening_layouts(self, rng):
    if self.setup is None:
      return judge.random_layouts(int(rng.integers(2**63)))
    return self.setup.sample(rng, SEATS)

  def opening_layout(self, rng, seat):
    if self.setup is None:
      return self.opening_layouts(rng)[seat]
    return self.setup.sample(rng)

  def layouts(self, data):
    if "seat" not in data and "jql" not in data:
      return {"layouts": self.opening_layouts(np.random.default_rng()).tolist()}
    seat = data.get("seat")
    if type(seat) is not int or not 0 <= seat < SEATS:
      raise RequestError("请选择有效的布阵席位。")
    if "jql" not in data:
      return {"layout": self.opening_layout(np.random.default_rng(), seat).tolist()}
    encoded = data["jql"]
    if not isinstance(encoded, str):
      raise RequestError("请选择有效的阵型文件。")
    direction = data.get("direction", -1)
    if direction not in (-1, 1):
      raise RequestError("请选择有效的行棋顺序。")
    if decode_jql is None:
      raise RequestError(_NO_IMPORTER)
    try:
      # 逆时针对局按棋手的左右手摆放阵型；顺时针对局是它的镜像。
      layout = decode_jql(b64decode(encoded, validate=True), mirror=direction == -1)
      return {"layout": list(layout)}
    except ValueError as error:
      raise RequestError("JQL 格式或布阵无效，请检查棋子数量和位置。") from error

  def import_replay(self, data):
    """把上传的复盘加入「局面复盘」，同一份复盘重复上传时沿用已有条目。"""
    name, encoded = data.get("name"), data.get("jgs")
    if not isinstance(name, str) or not name.strip() or len(name) > 255:
      raise RequestError("请选择外部对局的复盘文件。")
    if not isinstance(encoded, str):
      raise RequestError("请选择外部对局的复盘文件。")
    if decode_jgs is None:
      raise RequestError(_NO_IMPORTER)
    try:
      replay = decode_jgs(b64decode(encoded, validate=True))
    except ValueError as error:
      raise RequestError("无法读取这份 JGS 复盘，目前只支持四人对局。") from error
    try:
      scenario = Scenario.from_record(scenario_record(replay, Path(name).stem))
    except ValueError as error:
      raise RequestError(f"复盘与裁判规则不一致：{error}") from error
    summary = {key: scenario.metadata[key] for key in ("id", "title", "category", "target_ply")}
    if summary["id"] not in self.scenarios:
      self.scenarios[summary["id"]] = scenario
      self.config["scenarios"].append(summary)
    return summary

  def scenario(self, scenario_id):
    scenario = self.scenarios.get(scenario_id)
    if scenario is None:
      raise RequestError("找不到这份局面棋谱。", HTTPStatus.NOT_FOUND)
    return scenario

  def scenario_frames(self, scenario_id):
    scenario = self.scenario(scenario_id)
    session = FourDarkSession(
      scenario_id, scenario.game_at(0), "watch", 0, ("", ""), 1.0, np.random.default_rng()
    )
    frames = [session.state()]
    for action in scenario.actions:
      session.step(action)
      frames.append(session.state())
    return {"metadata": scenario.metadata, "frames": frames}

  def scenario_analysis(self, scenario_id, data):
    scenario = self.scenario(scenario_id)
    ply, model = data.get("ply"), data.get("model")
    if type(ply) is not int or not 0 <= ply <= len(scenario.actions):
      raise RequestError("步数超出棋谱范围。")
    if not isinstance(model, str) or model not in self.policies:
      raise RequestError("请从模型列表中选择分析策略。")
    alpha = _read_quiet_urgency_alpha(data) if "quiet_urgency_alpha" in data else 1.0
    game = scenario.game_at(ply)
    if game.done:
      raise RequestError("本局已结束。", HTTPStatus.CONFLICT)
    session = FourDarkSession(
      scenario_id,
      game,
      "watch",
      0,
      (model, model),
      1.0,
      np.random.default_rng(),
      quiet_urgency_alpha=alpha,
    )
    recorded = scenario.actions[ply] if ply < len(scenario.actions) else None
    if recorded is not None and recorded >= RESIGN_ACTION:
      # 投降不在候选走法里，没有可比较的概率和名次。
      recorded = None
    expected = (
      scenario.metadata["expected_actions"] if ply == scenario.metadata["target_ply"] else ()
    )
    return session.analysis(
      self.policies[model], recorded_action=recorded, expected_actions=expected
    )

  @staticmethod
  def _opening(data, sessions):
    """开局配置可以改变，只有显式刷新才重新抽阵。"""
    if "opening_id" not in data:
      return None
    key = data["opening_id"]
    if not isinstance(key, str) or key not in sessions:
      raise RequestError("找不到预览的布局。")
    return sessions[key]

  def create(self, data):
    mode, seat = data.get("mode"), data.get("seat")
    if mode not in ("live", "human", "watch", "external"):
      raise RequestError("请选择对局模式。")
    if mode == "external" and not _EXTERNAL_PLAY:
      raise RequestError("请更新裁判以使用手动录入。", HTTPStatus.SERVICE_UNAVAILABLE)
    if type(seat) is not int or not 0 <= seat < SEATS:
      raise RequestError("席位必须在 0 到 3 之间。")
    direction = data.get("direction", -1)
    if type(direction) is not int or direction not in (-1, 1):
      raise RequestError("请选择顺时针或逆时针行棋。")
    first = data.get("first", _ORANGE_SEAT)
    if type(first) is not int or not 0 <= first < SEATS:
      raise RequestError("请选择有效的先手颜色。")
    teams = (data.get("north_south"), data.get("east_west"))
    human_seats = ()
    if mode == "live":
      players = _read_players(data, SEATS, self.policies)
      teams = tuple(p.get("model") for p in players)
      human_seats = tuple(i for i, p in enumerate(players) if p["human"])
    elif any(not isinstance(name, str) or name not in self.policies for name in teams):
      raise RequestError("请从模型列表中选择双方策略。")
    temperature = data.get("temperature", 0.0 if mode == "live" else 1.0)
    if type(temperature) not in (int, float) or not 0 <= temperature <= float_info.max:
      raise RequestError("采样温度必须是有限的非负数。")
    if "quiet_urgency_alpha" in data:
      alpha = _read_quiet_urgency_alpha(data)
    else:
      quiet_urgency = data.get("quiet_urgency", False)
      if type(quiet_urgency) is not bool:
        raise RequestError("和棋紧迫感必须是布尔值。")
      alpha = 2.0 if quiet_urgency else 1.0
    rng = np.random.default_rng()
    reported_opening = None
    if mode == "external":
      if "layouts" in data:
        raise RequestError("手动录入只接收自己的阵型。")
      layout = data.get("layout") if "layout" in data else self.opening_layout(rng, seat).tolist()
      if not isinstance(layout, list) or len(layout) != LAYOUT_SIZE:
        raise RequestError("请提供自己这一席的 25 枚棋子。")
      reported_opening = ReportedOpening(layout.copy(), seat, first, direction)
      try:
        game = reported_opening.start()
      except (TypeError, ValueError, OverflowError) as error:
        raise RequestError("本席阵型无效，请检查棋子数量和布阵位置。") from error
    else:
      opening = self._opening(data, self.sessions)
      if opening and opening.reported_opening:
        raise RequestError("手动棋谱仅包含本席布局。")
      layouts = judge.record(opening.game)["layouts"] if opening else self.opening_layouts(rng)
      game = judge.game_from_layouts(layouts, first=first, direction=direction, allow_pass=True)
    session = FourDarkSession(
      token_hex(16),
      game,
      mode,
      seat,
      teams,
      float(temperature),
      rng,
      quiet_urgency_alpha=alpha,
      reported_opening=reported_opening,
      human_seats=human_seats,
      max_plies=0 if mode == "external" else FOUR_DARK_LENGTH_LIMIT,
    )
    if len(self.sessions) == _MAX_SESSIONS:
      del self.sessions[next(iter(self.sessions))]
    self.sessions[session.id] = session
    return session.state()

  def get(self, game_id):
    session = self.sessions.pop(game_id, None)
    if session is None:
      raise RequestError("找不到这盘棋，请开始新对局。", HTTPStatus.NOT_FOUND)
    # 会话满额时淘汰最久没用的一盘。每次刷新布局都会新建会话，不能按创建先后挤掉正在下的棋。
    self.sessions[game_id] = session
    return session

  def analysis(self, game_id, data):
    """分析一个局面，供并发的 HTTP 请求调用。

    回看和旁观分析在局面副本上计算，期间不占会话锁，搜索再慢也不会挡住落子。
    """
    with self.lock:
      compute, detached = self._analysis_job(game_id, data)
      if not detached:
        return compute()
    return compute()

  def _analysis_job(self, game_id, data):
    """取出一次分析所需的局面与策略，调用方须持有会话锁。

    返回计算函数，以及它是否只读取独立的局面副本。轮到模型行棋的当前局面与出招共用
    一份缓存，页面显示的候选就是模型实际出招的依据，须在锁内算完；其余分析在副本上进行。
    """
    session = self.get(game_id)
    game = session.game
    ply = data.get("ply")
    if type(ply) is not int:
      raise RequestError("步数必须是整数。")
    revisited = 0 <= ply < game.ply
    if revisited:
      # 只在回看缺少分析时重放到所选步，保持实战裁判和出招缓存独立。
      reports = session.reports[:ply]
      if session.reported_opening:
        game = session._replay_reports(reports)
      else:
        record = judge.record(game)
        record["actions"] = record["actions"][:ply]
        game = judge.replay(**record)
      session = replace(session, game=game, reports=reports)
    if ply != game.ply:
      raise RequestError("局面已经更新，请刷新后重试。", HTTPStatus.CONFLICT)
    if session.done:
      raise RequestError("本局已结束。", HTTPStatus.CONFLICT)
    external = session.mode == "external"
    human_turn = session.human_turn()
    if session.mode == "human" and not human_turn:
      raise RequestError("仅在自己的回合显示分析。", HTTPStatus.FORBIDDEN)
    if external and game.turn != session.seat:
      raise RequestError("手动录入只为你自己的席位提供建议。", HTTPStatus.FORBIDDEN)

    # 真人席和录入席没有自己的出招策略，分析模型由页面指定，可以中途更换。
    observed = session.mode == "live" and human_turn
    observer = data.get("model") if observed or external else None
    if observed and observer is None:
      unavailable = {"available": False, "seat": game.turn, "moves": [], "value": None}
      return (lambda: unavailable), True
    if observer is None:
      policy = self.policies[session.teams[game.turn % len(session.teams)]]
    elif isinstance(observer, str) and observer in self.policies:
      policy = self.policies[observer]
    else:
      raise RequestError("找不到分析模型。")
    if not (revisited or observed or external):
      return (lambda: session.analysis(policy)), False

    if not revisited:
      # 真人与录入席可以不等分析就落子，这里另取一份局面，不与实战裁判共用。
      reports = list(session.reports)
      if session.reported_opening:
        game = session._replay_reports(reports)
      else:
        game = judge.replay(**judge.record(game))
      session = replace(session, game=game, reports=reports)
    detached = replace(session, decision=None, rng=np.random.default_rng())
    return (lambda: detached.analysis(policy)), True

  def update(self, game_id, operation, data):
    if operation == "restart":
      return self.create({**data, "mode": "live", "opening_id": game_id})
    if operation == "analysis":
      return self._analysis_job(game_id, data)[0]()
    session = self.get(game_id)
    game = session.game
    ply = data.get("ply")
    if type(ply) is not int:
      raise RequestError("步数必须是整数。")
    if ply != game.ply:
      raise RequestError("局面已经更新，请刷新后重试。", HTTPStatus.CONFLICT)
    external = session.mode == "external"
    if operation == "undo":
      if not external or not ply:
        raise RequestError("当前没有可以撤回的走法。", HTTPStatus.CONFLICT)
      session.undo()
      return session.state()
    if operation == "amend":
      if not external or not session.reports:
        raise RequestError("当前没有可补录的走法。", HTTPStatus.CONFLICT)
      move = session.reports[-1]
      if "flag_cells" in data:
        flag_cells = data["flag_cells"]
        if flag_cells not in session.last_flag_options or any(
          type(cell) is not int for cell in flag_cells
        ):
          raise RequestError("这个亮旗结果与最新一手不一致。")
        move = replace(move, flag_cells=tuple(flag_cells))
      elif "no_move_eliminated" in data:
        retired = data["no_move_eliminated"]
        allowed = sum(1 << seat for seat in session.last_no_move_seats)
        if type(retired) is not int or not retired or retired & ~allowed:
          raise RequestError("这些席位不能录为无棋可走。")
        move = replace(move, no_move_eliminated=move.no_move_eliminated | retired)
      elif "winner" in data:
        winner = data["winner"]
        if game.done or type(winner) is not int or winner not in (-1, 0, 1):
          raise RequestError("这个终局结果与最新一手不一致。")
        move = replace(move, winner=winner)
      else:
        raise RequestError("请选择需要补录的结果。")
      try:
        session.amend(move)
      except ValueError as error:
        raise RequestError("补录结果与最新一手不一致。") from error
      return session.state()
    if session.done:
      raise RequestError("本局已结束。", HTTPStatus.CONFLICT)
    action = data.get("action")
    selected_pass = operation == "move" and type(action) is int and action == PASS_ACTION
    if operation == "pass" or selected_pass:
      if not (external or session.human_turn()):
        raise RequestError("当前不能手动跳过。", HTTPStatus.FORBIDDEN)
      if not game.allow_pass or not game.pass_remaining[game.turn]:
        raise RequestError("当前颜色已用完本局的跳过次数。", HTTPStatus.CONFLICT)
      try:
        if external:
          session.report(PassReport())
        else:
          session.step(PASS_ACTION)
      except ValueError as error:
        raise RequestError("当前局面不能跳过。", HTTPStatus.CONFLICT) from error
      return session.state()
    if operation == "resign":
      if not external:
        raise RequestError("只有手动录入对局可记录投降。", HTTPStatus.FORBIDDEN)
      if not callable(judge.report_resign):
        raise RequestError("请更新裁判以录入投降。", HTTPStatus.SERVICE_UNAVAILABLE)
      seat = data.get("seat", game.turn)
      if type(seat) is not int or not 0 <= seat < SEATS:
        raise RequestError("请选择投降的颜色。")
      try:
        session.report(ResignReport(seat))
      except ValueError as error:
        raise RequestError("该颜色已退场。", HTTPStatus.CONFLICT) from error
      return session.state()
    if operation == "quiet-urgency":
      alpha = _read_quiet_urgency_alpha(data)
      if alpha != session.quiet_urgency_alpha:
        session.quiet_urgency_alpha = alpha
        session.decision = None
      return session.state()
    human_turn = session.human_turn()
    if operation in ("move", "move-options"):
      if not (external or human_turn):
        raise RequestError("当前轮到 AI 行棋。", HTTPStatus.CONFLICT)
      if type(action) is not int or not 0 <= action <= PASS_ACTION:
        raise RequestError("走法编号无效。")
      if operation == "move-options":
        if not external:
          raise RequestError("只有手动录入对局需要战果选项。", HTTPStatus.FORBIDDEN)
        return {"options": session.move_options(action)}
      try:
        if external:
          session.report(MoveReport.from_data(action, data))
        else:
          session.step(action)
      except ValueError as error:
        message = "走法或战果与当前局面不一致，请核对录入。" if external else "当前局面不能这样走。"
        raise RequestError(message) from error
      return session.state()
    if operation == "advance" and external:
      raise RequestError("请在棋盘上选择走法。", HTTPStatus.CONFLICT)
    if operation == "advance" and human_turn:
      raise RequestError("当前轮到你行棋。", HTTPStatus.CONFLICT)

    policy = self.policies[session.teams[game.turn % len(session.teams)]]
    if operation == "advance":
      decision = session.predict(policy)
      index = (
        session.rng.choice(len(decision.actions), p=decision.sampling_probabilities)
        if session.temperature > 0 or policy is None
        else decision.order[0]
      )
      session.step(int(decision.actions[index]), canonical=True)
      return session.state()
    raise RequestError("找不到操作。", HTTPStatus.NOT_FOUND)
