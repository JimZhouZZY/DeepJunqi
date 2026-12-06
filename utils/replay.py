"""校验裁判棋谱、重建逐步局面并导出独立 HTML 回放。"""

import argparse
import json
from pathlib import Path

from junqi import RULESET, SEATS, board, judge

_TEMPLATE = Path(__file__).with_name("assets") / "replay_viewer.html"
_HISTORY_MODULE = _TEMPLATE.parent / "web_ui" / "history.js"
_BOARD_FIELDS = ("coordinates", "terrain", "road_edges", "rail_edges")


def _text(metadata, key, default):
  value = metadata.get(key, default)
  if not isinstance(value, str):
    raise ValueError(f"metadata.{key} must be text")
  return value


def annotations(metadata, plies):
  highlights = metadata.get("highlights", [])
  if not isinstance(highlights, list):
    raise ValueError("metadata.highlights must be a list")
  result = []
  for entry in highlights:
    if not isinstance(entry, dict):
      raise ValueError("each highlight must be an object")
    ply = entry.get("ply")
    if type(ply) is not int or not 0 <= ply <= plies:
      raise ValueError(f"highlight ply must be between 0 and {plies}")
    result.append(
      {
        "ply": ply,
        "label": _text(entry, "label", f"第 {ply} 步"),
        "detail": _text(entry, "detail", ""),
      }
    )
  return sorted(result, key=lambda entry: entry["ply"])


def _frame(game):
  state = judge.snapshot(game)
  moved = state["moved"][::-1]
  known = state["known_engineer"][::-1]
  pieces = [
    [owner, kind, moved[cell] == "1", known[cell] == "1"] if owner >= 0 else None
    for cell, (owner, kind) in enumerate(state["board"].tolist())
  ]
  event = None
  if game.ply:
    observation = game.observe(history_limit=1)
    actor, src, dst, outcome, *flags, eliminated, _ = observation["history"][-1].tolist()
    event = {
      "actor": actor,
      "src": src,
      "dst": dst,
      "outcome": outcome,
      "flags": flags,
      "eliminated": [seat for seat in range(SEATS) if eliminated & (1 << seat)],
    }
    if "pass_history" in observation and observation["pass_history"][-1] >= 0:
      event["pass"] = True
  return {
    "pieces": pieces,
    "flags": list(state["revealed_flags"]),
    "alive": list(state["alive"]),
    "turn": game.turn,
    "done": game.done,
    "winner": game.winner,
    "terminal_reason": state["terminal_reason"],
    "elimination_reasons": state["elimination_reasons"],
    "event": event,
  }


def build_replay(record):
  """Validate a judge record and reconstruct its post-move frames."""
  if not isinstance(record, dict):
    raise ValueError("a judge record must be a JSON object")
  for key in ("layouts", "first", "actions"):
    if key not in record:
      raise ValueError(f"missing judge record field: {key}")
  ruleset = record.get("ruleset", RULESET)
  if ruleset != RULESET:
    raise ValueError(f"unsupported ruleset: {ruleset!r}")
  immediate = record.get("immediate_no_move_elimination", False)
  if type(immediate) is not bool:
    raise ValueError("immediate_no_move_elimination must be a boolean")
  last_flag_draw = record.get("last_flag_draw", False)
  if type(last_flag_draw) is not bool:
    raise ValueError("last_flag_draw must be a boolean")
  allow_pass = record.get("allow_pass", False)
  if type(allow_pass) is not bool:
    raise ValueError("allow_pass must be a boolean")
  actions = record["actions"]
  if not isinstance(actions, list):
    raise ValueError("actions must be a list of absolute action IDs")
  if type(record["first"]) is not int or not 0 <= record["first"] < SEATS:
    raise ValueError("first must be a seat ID from 0 to 3")
  direction = record.get("direction", 1)
  if type(direction) is not int or direction not in (-1, 1):
    raise ValueError("direction must be 1 or -1")
  metadata = record.get("metadata", {})
  if not isinstance(metadata, dict):
    raise ValueError("metadata must be an object")
  teams = metadata.get("teams", ["北南队", "东西队"])
  if not isinstance(teams, list) or len(teams) != 2 or not all(isinstance(t, str) for t in teams):
    raise ValueError("metadata.teams must contain two team names")
  start = metadata.get("initial_ply", 0)
  if type(start) is not int or not 0 <= start <= len(actions):
    raise ValueError("metadata.initial_ply is outside the replay")

  game = judge.game_from_layouts(
    record["layouts"],
    record["first"],
    immediate_no_move_elimination=immediate,
    direction=direction,
    last_flag_draw=last_flag_draw,
    allow_pass=allow_pass,
  )
  frames = [_frame(game)]
  for ply, action in enumerate(actions, 1):
    if type(action) is not int:
      raise ValueError(f"cannot replay ply {ply}: action ID must be an integer")
    try:
      game.step(action)
    except (TypeError, ValueError, OverflowError) as error:
      raise ValueError(f"cannot replay ply {ply}: {error}") from error
    frames.append(_frame(game))

  topology = board()
  return {
    "title": _text(metadata, "title", "四国军棋对局复盘"),
    "subtitle": _text(metadata, "subtitle", "四暗 · 对家组队"),
    "teams": teams,
    "ruleset": ruleset,
    "immediate_no_move_elimination": immediate,
    "direction": direction,
    "last_flag_draw": last_flag_draw,
    "initial_ply": start,
    "highlights": annotations(metadata, len(actions)),
    "board": {key: topology[key].tolist() for key in _BOARD_FIELDS},
    "frames": frames,
  }


def render_html(replay):
  """Embed replay JSON safely even if annotations contain HTML characters."""
  payload = json.dumps(replay, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
  # 避免棋谱文字中的 HTML 字符结束内嵌数据块。
  payload = payload.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
  template = _TEMPLATE.read_text(encoding="utf-8")
  template = template.replace("__HISTORY_MODULE__", _HISTORY_MODULE.read_text(encoding="utf-8"), 1)
  return template.replace("__REPLAY_DATA__", payload, 1)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("record", type=Path, help="JSON with layouts, first and absolute actions")
  parser.add_argument("-o", "--output", type=Path, required=True, help="standalone HTML output")
  args = parser.parse_args()
  try:
    if args.record.resolve() == args.output.resolve():
      raise ValueError("choose an output different from the original record")
    data = build_replay(json.loads(args.record.read_text(encoding="utf-8")))
    html = render_html(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
  except (OSError, TypeError, ValueError, OverflowError) as error:
    parser.error(str(error))
  print(f"{args.output} ({len(data['frames']) - 1} plies)")


if __name__ == "__main__":
  main()
