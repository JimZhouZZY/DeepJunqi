"""QQ 四国军棋 JGS 复盘的解析、裁判核对与批量导入。"""

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from junqi import PASS_ACTION, RESIGN_ACTION, RULESET, SEATS, action_id, board, judge
from junqi.checkpoint import write_json
from utils.import_layouts import QQ_KINDS

_MAGIC = b"QQGame JQS\0"
_PLAYER_OFFSET, _PLAYER_SIZE = 0x20, 88
_RECORD_OFFSET, _RECORD_SIZE = 0x19C, 10
_TRAILER_SIZE = 8
_GRID = 17
_MOVE, _NOTICE = 0x5F, 0xF5
# 通知类型：超时跳过、退场、未知（不改变棋局）、终局。
_SKIP, _EXIT, _UNKNOWN_NOTICE, _END = 2, 3, 4, 5
# 退场原因按 44,857 局与裁判重放对照得出。
_FLAG_CAPTURED, _NO_LEGAL_MOVE, _SKIP_LIMIT, _RESIGNED, _LEFT = 1, 2, 3, 4, 6
_EXIT_REASONS = {
  _FLAG_CAPTURED: "FLAG_CAPTURED",
  _NO_LEGAL_MOVE: "NO_LEGAL_MOVE",
  _SKIP_LIMIT: "PASS_LIMIT",
  _RESIGNED: "RESIGNED",
  _LEFT: "RESIGNED",
}
# 终局代码 4 和 8 由退场决出胜负，2 为和棋，其余是没有分出胜负的中止。
_END_DECIDED, _END_DRAW = (4, 8), 2


@dataclass(frozen=True)
class QQEvent:
  """QQ 记录的一手及其公开结果，用来核对裁判重放。"""

  action: int
  outcome: int | None = None
  exits: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class QQReplay:
  """席位采用文件内的座位号，`record` 可直接交给 `judge.replay`。"""

  record: dict
  events: tuple[QQEvent, ...]
  players: tuple[str, ...]
  recorder: int
  end: int | None


@lru_cache(maxsize=1)
def _cells():
  """QQ 屏幕格到裁判格点的映射，使文件座位号等于裁判席位。

  QQ 用 17×17 的屏幕坐标，座位 0 在右侧并按 0、3、2、1 逆时针行棋。把屏幕逆时针转
  90° 后座位 0 落在北侧，递减的席位号正是裁判 `direction=-1` 的轮转顺序。
  """
  return {(_GRID - 1 - int(y), int(x)): cell for cell, (x, y) in enumerate(board()["coordinates"])}


def _deployment_cell(seat, index):
  """布阵第 `index` 格在 QQ 屏幕上的位置。每席按自己的视角从前排、从左到右存放。"""
  row, col = divmod(index, 5)
  return (
    (11 + row, 10 - col),
    (6 + col, 11 + row),
    (5 - row, 6 + col),
    (10 - col, 5 - row),
  )[seat]


def _layouts(data):
  kinds, players = {}, []
  for slot in range(SEATS):
    start = _PLAYER_OFFSET + _PLAYER_SIZE * slot
    block = data[start : start + _PLAYER_SIZE]
    if block[0] != slot:
      raise ValueError("JGS replay does not seat four players")
    players.append(block[8:28].split(b"\0")[0].decode("gbk", "replace"))
    for index, code in enumerate(block[28:58]):
      if code:
        if not 2 <= code <= 13:
          raise ValueError("invalid JGS piece code")
        kinds[_cells()[_deployment_cell(slot, index)]] = int(QQ_KINDS[code - 2])
  try:
    layouts = [[kinds[cell] for cell in cells] for cells in board()["deployment_cells"].tolist()]
  except KeyError as error:
    raise ValueError("JGS deployment leaves a station empty") from error
  if len(kinds) != sum(len(layout) for layout in layouts):
    raise ValueError("JGS deployment occupies a camp")
  return layouts, tuple(players)


def decode_jgs(data):
  """解析一份 JGS 复盘。棋局本身由 `verify_replay` 交给裁判核对。"""
  count = int.from_bytes(data[0x1A:0x1C], "little") if len(data) >= _RECORD_OFFSET else -1
  if (
    not data.startswith(_MAGIC)
    or len(data) != _RECORD_OFFSET + _RECORD_SIZE * count + _TRAILER_SIZE
  ):
    raise ValueError("expected a QQ Game JGS replay")
  layouts, players = _layouts(data)
  cells = _cells()

  events, owners, first, end = [], {}, None, None
  for cell_list in board()["deployment_cells"].tolist():
    owners.update(dict.fromkeys(cell_list, cell_list[0] // 30))
  for index in range(count):
    start = _RECORD_OFFSET + _RECORD_SIZE * index
    kind, detail, *fields = data[start : start + 6]
    if end is not None:
      raise ValueError("JGS replay continues after its end record")
    if kind == _MOVE:
      try:
        src, dst = cells[fields[0], fields[1]], cells[fields[2], fields[3]]
      except KeyError as error:
        raise ValueError("JGS move leaves the board") from error
      actor, outcome = owners.pop(src, None), detail & 7
      if actor is None or outcome > 3:
        raise ValueError("JGS move has no piece or an unknown outcome")
      if outcome in (0, 1):
        owners[dst] = actor
      elif outcome == 3:
        owners.pop(dst, None)
      events.append(QQEvent(action_id(src, dst), outcome))
    elif kind != _NOTICE:
      raise ValueError("unknown JGS record")
    elif detail == _END:
      end = fields[1]
      continue
    elif detail == _UNKNOWN_NOTICE:
      continue
    elif detail not in (_SKIP, _EXIT) or fields[0] >= SEATS:
      raise ValueError("unknown JGS notice")
    else:
      actor, reason = fields[0], fields[1]
      if detail == _SKIP:
        events.append(QQEvent(PASS_ACTION))
      elif reason not in _EXIT_REASONS:
        raise ValueError("unknown JGS exit reason")
      else:
        exit_ = (actor, _EXIT_REASONS[reason])
        # 第五次超时只留下退场记录；投降与离开没有对应的走子。
        if reason == _SKIP_LIMIT:
          events.append(QQEvent(PASS_ACTION, exits=(exit_,)))
        elif reason in (_RESIGNED, _LEFT):
          events.append(QQEvent(RESIGN_ACTION + actor, exits=(exit_,)))
        elif not events:
          raise ValueError("JGS exit precedes the first move")
        else:
          events[-1] = QQEvent(events[-1].action, events[-1].outcome, (*events[-1].exits, exit_))
        owners = {cell: owner for cell, owner in owners.items() if owner != actor}
        if reason in (_FLAG_CAPTURED, _NO_LEGAL_MOVE):
          continue
    if first is None:
      first = actor
  if first is None:
    raise ValueError("JGS replay has no move")

  record = {
    "ruleset": RULESET,
    "immediate_no_move_elimination": True,
    "last_flag_draw": False,
    "layouts": layouts,
    "first": first,
    "actions": [event.action for event in events],
    "direction": -1,
    "allow_pass": True,
  }
  return QQReplay(record, tuple(events), players, data[0x0F], end)


def read_record(path):
  """把一份 JGS 读成裁判记录。

  `junqi.belief_train --replay-reader utils.import_replays:read_record` 用它取训练帧。
  """
  return decode_jgs(Path(path).read_bytes()).record


def verify_replay(replay, *, actors=None):
  """核对整盘的战果、退场和终局。建库时可同时收集每手的行动席。"""
  record = replay.record
  game = judge.replay(**{**record, "actions": []})
  for ply, event in enumerate(replay.events, 1):
    if actors is not None:
      actors.append(game.turn)
    before = game.status()["elimination_reasons"]
    try:
      game.step(event.action)
    except ValueError as error:
      raise ValueError(f"ply {ply}: {error}") from error
    if event.outcome is not None:
      outcome = int(game.observe(history_limit=1)["history"][-1][3])
      if outcome != event.outcome:
        raise ValueError(f"ply {ply}: QQ outcome {event.outcome}, judge outcome {outcome}")
    after = game.status()["elimination_reasons"]
    exits = tuple(
      sorted((seat, after[seat]) for seat in range(SEATS) if after[seat] != before[seat])
    )
    if exits != tuple(sorted(event.exits)):
      raise ValueError(f"ply {ply}: QQ exits {sorted(event.exits)}, judge exits {list(exits)}")
  if replay.end in _END_DECIDED and (not game.done or game.winner < 0):
    raise ValueError("QQ decided the game but the judge has no winner")
  if replay.end not in _END_DECIDED and game.done:
    reason = game.status()["terminal_reason"]
    if replay.end != _END_DRAW or game.winner >= 0:
      raise ValueError(f"judge ended the game ({reason}) but QQ did not decide it")
  return game


def scenario_record(replay, name, game=None):
  """补上分析棋盘「局面复盘」需要的标题与赛果说明。"""
  game = verify_replay(replay) if game is None else game
  slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "replay"
  digest = hashlib.sha256(json.dumps(replay.record, sort_keys=True).encode()).hexdigest()[:8]
  if game.done:
    result = "和棋" if game.winner < 0 else ("北南" if game.winner == 0 else "东西") + "队获胜"
  else:
    result = "协议和棋" if replay.end == _END_DRAW else "对局中止"
  seats = "北东南西"
  players = "，".join(
    f"{seats[seat]} {player or '匿名'}" for seat, player in enumerate(replay.players)
  )
  return {
    **replay.record,
    "metadata": {
      "id": f"{slug}-{digest}",
      "title": name,
      "target_ply": 0,
      "category": "QQ 复盘",
      "description": f"{players}。录制席位：{seats[replay.recorder % SEATS]}。{result}。",
      "players": list(replay.players),
      "recorder": replay.recorder,
      "winner": game.winner if game.done else None,
      "finished": bool(game.done) or replay.end == _END_DRAW,
    },
  }


def import_replays(source, *, players=(), limit=None):
  """读取目录内的 JGS 文件，只保留裁判能逐手复现的对局。"""
  source = Path(source)
  paths = [source] if source.is_file() else sorted(source.rglob("*"))
  records, stats = [], Counter()
  for path in paths:
    if path.suffix.lower() != ".jgs" or not path.is_file() or path.is_symlink():
      continue
    if limit is not None and len(records) >= limit:
      break
    stats["jgs_files"] += 1
    try:
      replay = decode_jgs(path.read_bytes())
    except ValueError:
      stats["undecoded"] += 1
      continue
    if players and replay.players[replay.recorder % SEATS] not in players:
      stats["other_recorder"] += 1
      continue
    try:
      game = verify_replay(replay)
    except ValueError as error:
      stats["rejected"] += 1
      stats["rejected: " + re.sub(r"^ply \d+: ", "", str(error))[:60]] += 1
      continue
    records.append(scenario_record(replay, path.stem, game))
    stats["imported"] += 1
    stats["plies"] += len(replay.events)
  return records, dict(stats)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("source", type=Path, help="a JGS file or a directory of extracted JGS files")
  parser.add_argument("--output", type=Path, required=True, help="replay records for --scenario")
  parser.add_argument("--report", type=Path, help="import statistics")
  parser.add_argument("--player", action="append", default=[], help="keep this recorder nickname")
  parser.add_argument("--limit", type=int, help="stop after this many imported games")
  args = parser.parse_args()
  try:
    records, stats = import_replays(args.source, players=tuple(args.player), limit=args.limit)
    if not records:
      raise ValueError("no JGS replay could be imported")
    write_json(args.output, records, indent=None, ensure_ascii=False, compact=True)
    if args.report:
      write_json(args.report, stats, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False), flush=True)
  except (OSError, ValueError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
