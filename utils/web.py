"""本机对弈与分析工作台：HTTP、会话、四席视角和战术例题。"""

import argparse
import json
import os
import re
from base64 import b64decode
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_hex
from sys import float_info
from threading import Lock

import numpy as np

from junqi import (
  CELLS,
  FOUR_DARK_LENGTH_LIMIT,
  INVENTORY,
  LAYOUT_SIZE,
  PASS_ACTION,
  PASS_LIMIT,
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
  make_policy,
  softmax,
)
from utils.import_layouts import decode_jql
from utils.replay import annotations

_STATIC = {
  "/": ("index.html", "text/html; charset=utf-8"),
  "/style.css": ("style.css", "text/css; charset=utf-8"),
  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UI = Path(__file__).with_name("assets") / "web_ui"
_GAME_ROUTE = re.compile(
  r"/api/games/([0-9a-f]{32})"
  r"(?:/(move|move-options|pass|resign|amend|advance|analysis|quiet-urgency|undo))?"
)
_SCENARIO_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_SCENARIO_ROUTE = re.compile(rf"/api/scenarios/({_SCENARIO_ID})(/analysis)?")
_BOARD_FIELDS = ("coordinates", "terrain", "road_edges", "rail_edges")
_MAX_SESSIONS = 64
_MAX_BODY = 4096
_TOP_MOVES = 10
_QUIET_LIMIT = 70  # four-dark-v1
_ORANGE_SEAT = 0
_EXTERNAL_PLAY = callable(judge.reported_move_options)


class RequestError(Exception):
  def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
    super().__init__(message)
    self.status = status


def _read_quiet_urgency_alpha(data):
  alpha = data.get("quiet_urgency_alpha")
  if type(alpha) not in (int, float) or not 1 <= alpha <= 5:
    raise RequestError("静默和棋观测指数 α 必须在 1 到 5 之间。")
  return float(alpha)


def _observed_quiet(quiet, alpha):
  if alpha == 1 or quiet >= _QUIET_LIMIT:
    return float(quiet)
  return _QUIET_LIMIT * (1.0 - (1.0 - quiet / _QUIET_LIMIT) ** alpha)


@dataclass(frozen=True)
class Decision:
  actions: np.ndarray
  probabilities: np.ndarray
  order: np.ndarray
  value: list | None
  expected_value: float | None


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
    if not isinstance(scenario_id, str) or not re.fullmatch(_SCENARIO_ID, scenario_id):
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
    for name, moves in (("actions", actions), ("expected_actions", expected)):
      if not isinstance(moves, list) or any(
        type(action) is not int or not 0 <= action < action_limit for action in moves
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
  scenarios = []
  for path in paths:
    try:
      data = json.loads(path.read_text(encoding="utf-8"))
      records = data if isinstance(data, list) else [data]
      scenarios.extend(Scenario.from_record(record) for record in records)
    except (TypeError, ValueError, OverflowError) as error:
      raise ValueError(f"{path}: {error}") from error
  return scenarios


@dataclass
class Session:
  id: str
  game: Game
  mode: str
  seat: int
  teams: tuple[str, str]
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

  @property
  def length_cutoff(self):
    return 0 < self.max_plies <= self.game.ply

  @property
  def done(self):
    return self.length_cutoff or self.game.done

  def human_turn(self):
    return self.mode == "human" and self.game.turn == self.seat and not self.done

  # 人机和手动录入只发送本席私有信息；观战视角与策略输入分别构造。
  def state(self):
    multi_view = self.mode == "watch"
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
    view, model_actions, actions = four_dark_policy_inputs(
      self.game, getattr(policy, "history_length", 0)
    )
    if self.quiet_urgency_alpha != 1:
      phase = view["global"].astype(np.float32)
      phase[3] = _observed_quiet(int(phase[3]), self.quiet_urgency_alpha)
      view["global"] = phase
    logits, probabilities, outcome = analyze_policy(
      policy, view, model_actions, np.array([0, len(model_actions)]), self.temperature
    )
    if outcome is not None:
      if outcome.ndim == 2:
        value = softmax(outcome[0])[::-1].tolist()
        expected_value = value[0] - value[2]
      else:
        expected_value = float(outcome[0])
    order = np.argsort(-logits, kind="stable")
    self.decision = Decision(actions, probabilities, order, value, expected_value)
    return self.decision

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


class Workbench:
  def __init__(self, models, setup=None, layout_label="随机合法布阵", scenarios=()):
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
      raise RequestError("请选择有效的 QQ 军棋 JQL 阵型文件。")
    try:
      return {"layout": list(decode_jql(b64decode(encoded, validate=True)))}
    except ValueError as error:
      raise RequestError("JQL 格式或布阵无效，请检查棋子数量和位置。") from error

  def scenario(self, scenario_id):
    scenario = self.scenarios.get(scenario_id)
    if scenario is None:
      raise RequestError("找不到这份局面棋谱。", HTTPStatus.NOT_FOUND)
    return scenario

  def scenario_frames(self, scenario_id):
    scenario = self.scenario(scenario_id)
    session = Session(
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
    session = Session(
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
    expected = (
      scenario.metadata["expected_actions"] if ply == scenario.metadata["target_ply"] else ()
    )
    return session.analysis(
      self.policies[model], recorded_action=recorded, expected_actions=expected
    )

  def create(self, data):
    mode, seat = data.get("mode"), data.get("seat")
    if mode not in ("human", "watch", "external"):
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
    if any(not isinstance(name, str) or name not in self.policies for name in teams):
      raise RequestError("请从模型列表中选择双方策略。")
    temperature = data.get("temperature", 1.0)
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
      game = judge.game_from_layouts(
        self.opening_layouts(rng), first=first, direction=direction, allow_pass=True
      )
    session = Session(
      token_hex(16),
      game,
      mode,
      seat,
      teams,
      float(temperature),
      rng,
      quiet_urgency_alpha=alpha,
      reported_opening=reported_opening,
      max_plies=0 if mode == "external" else FOUR_DARK_LENGTH_LIMIT,
    )
    if len(self.sessions) == _MAX_SESSIONS:
      del self.sessions[next(iter(self.sessions))]
    self.sessions[session.id] = session
    return session.state()

  def get(self, game_id):
    session = self.sessions.get(game_id)
    if session is None:
      raise RequestError("找不到这盘棋，请开始新对局。", HTTPStatus.NOT_FOUND)
    return session

  def update(self, game_id, operation, data):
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
    if operation == "analysis" and session.mode == "human" and not human_turn:
      raise RequestError("仅在自己的回合显示分析。", HTTPStatus.FORBIDDEN)
    if operation == "analysis" and external and game.turn != session.seat:
      raise RequestError("手动录入只为你自己的席位提供建议。", HTTPStatus.FORBIDDEN)

    policy = self.policies[session.teams[game.turn % 2]]
    if operation == "advance":
      decision = session.predict(policy)
      index = (
        session.rng.choice(len(decision.actions), p=decision.probabilities)
        if session.temperature > 0 or policy is None
        else decision.order[0]
      )
      session.step(int(decision.actions[index]), canonical=True)
      return session.state()
    return session.analysis(policy)


class Handler(BaseHTTPRequestHandler):
  def send_payload(self, payload, content_type, status=HTTPStatus.OK):
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(payload)))
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.send_header(
      "Content-Security-Policy",
      "default-src 'self'; style-src 'self' 'unsafe-inline'; "
      "base-uri 'none'; frame-ancestors 'none'",
    )
    self.end_headers()
    self.wfile.write(payload)

  def send_json(self, data, status=HTTPStatus.OK):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    self.send_payload(payload.encode("utf-8"), "application/json; charset=utf-8", status)

  # 工作台仅接受本机地址与同源请求。
  def verify_origin(self):
    host = self.headers.get("Host")
    port = self.server.server_port
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
      raise RequestError("请从服务器显示的本机地址打开。", HTTPStatus.FORBIDDEN)
    origin = self.headers.get("Origin")
    if origin is not None and origin != f"http://{host}":
      raise RequestError("请求来源与工作台地址不同。", HTTPStatus.FORBIDDEN)

  def read_json(self):
    if self.headers.get_content_type() != "application/json":
      raise RequestError("请求必须使用 JSON。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
    length = self.headers.get("Content-Length", "")
    if not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= _MAX_BODY:
      raise RequestError("请求大小无效。")
    try:
      data = json.loads(self.rfile.read(int(length)).decode("utf-8"))
    except (ValueError, RecursionError) as error:
      raise RequestError("无法读取请求内容。") from error
    if not isinstance(data, dict):
      raise RequestError("请求内容必须是对象。")
    return data

  def do_GET(self):
    try:
      self.verify_origin()
      path = self.path.partition("?")[0]
      if path in _STATIC:
        name, content_type = _STATIC[path]
        try:
          payload = (_UI / name).read_bytes()
        except OSError as error:
          raise RequestError("无法读取页面。", HTTPStatus.INTERNAL_SERVER_ERROR) from error
        self.send_payload(payload, content_type)
        return
      app = self.server.app
      if path == "/api/config":
        self.send_json(app.config)
        return
      scenario = _SCENARIO_ROUTE.fullmatch(path)
      if scenario and not scenario[2]:
        self.send_json(app.scenario_frames(scenario[1]))
        return
      match = _GAME_ROUTE.fullmatch(path)
      if match and match[2] is None:
        with app.lock:
          state = app.get(match[1]).state()
        self.send_json(state)
        return
      raise RequestError("找不到页面。", HTTPStatus.NOT_FOUND)
    except RequestError as error:
      self.send_json({"error": str(error)}, error.status)

  def do_POST(self):
    try:
      self.verify_origin()
      path = self.path.partition("?")[0]
      match = _GAME_ROUTE.fullmatch(path)
      scenario = _SCENARIO_ROUTE.fullmatch(path)
      if path not in ("/api/games", "/api/layouts") and not (
        match and match[2] or scenario and scenario[2]
      ):
        raise RequestError("找不到操作。", HTTPStatus.NOT_FOUND)
      data = self.read_json()
      app = self.server.app
      with app.lock:
        if path == "/api/layouts":
          result = app.layouts(data)
        elif scenario:
          result = app.scenario_analysis(scenario[1], data)
        elif match:
          result = app.update(match[1], match[2], data)
        else:
          result = app.create(data)
      self.send_json(result)
    except RequestError as error:
      self.send_json({"error": str(error)}, error.status)
    except (RuntimeError, ValueError) as error:
      self.log_error("Workbench operation failed: %s", error)
      self.send_json({"error": "策略运行失败，请查看服务日志。"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--model",
    action="append",
    default=[],
    metavar="LABEL=PATH",
    help="checkpoint to offer in the workbench (repeatable)",
  )
  parser.add_argument("--layouts", type=Path, help="human layout pool or deployment checkpoint")
  parser.add_argument(
    "--scenario",
    type=Path,
    action="append",
    default=[],
    help="judge replay with scenario metadata, or a JSON list of such replays (repeatable)",
  )
  parser.add_argument(
    "--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU inference threads"
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--port", type=int, default=8765)
  args = parser.parse_args()
  if args.threads < 1 or not 0 <= args.port <= 65535:
    parser.error("threads must be positive and port must be between 0 and 65535")

  models = []
  labels = {"随机策略", "强启发式"}
  try:
    if args.model or (args.layouts and args.layouts.suffix.lower() != ".json"):
      import torch

      torch.set_num_threads(args.threads)
    for index, item in enumerate(args.model, 1):
      label, _, path = item.partition("=")
      label = label.strip()
      if not label or not path or label in labels:
        parser.error("each --model needs a distinct label and checkpoint path (LABEL=PATH)")
      labels.add(label)
      models.append((f"model-{index}", label, CheckpointPolicy(Path(path), args.device)))
    models.append(("strong", "强启发式", make_policy("strong")))
    models.append(("random", "随机策略", None))
    required = {
      key
      for key in ("piece_support", "capture_counts")
      if any(getattr(policy, f"requires_{key}", False) for _, _, policy in models)
    }
    if required:
      missing = required.difference(Game().observe(history_limit=0))
      if missing:
        missing_keys = ", ".join(sorted(missing))
        parser.error(f"Ataraxos inference requires the rebuilt Junqi engine with {missing_keys}")
    setup, label = None, "随机合法布阵"
    if args.layouts:
      from junqi.agent import HumanLayoutPolicy, load_setup_policy

      setup = load_setup_policy(args.layouts, args.device)
      label = "人类阵型池" if isinstance(setup, HumanLayoutPolicy) else "预设布阵策略"
    app = Workbench(models, setup, label, load_scenarios(args.scenario))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
      server.app = app
      print(f"Junqi workbench at http://127.0.0.1:{server.server_port}", flush=True)
      server.serve_forever()
  except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
    parser.error(str(error))
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
