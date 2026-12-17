"""把人类复盘建成自对弈的开局库。

训练默认从空盘开局，于是中残局只能靠自己走到。这里按局存下布阵与整段着法；训练时抽
一局、再抽一个切点，照着走到那里就回到当时的局面，从那里接着自对弈。存着法而不存盘面，
是因为裁判重放出来的局面连历史、候选位和手数计数都是自洽的，自己拼一份反而容易漏。

按局存而不按局面存，是因为相邻切点共用同一段前缀：第 200 手的前缀包含第 150 手的。
一局一条能覆盖这一局所有的切点，而把每个切点各存一份要上 GB。

库里带着真人的布阵，不要提交到仓库。
"""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi import PASS_ACTION, RULESET, SEATS, judge, transform_action
from utils.import_replays import decode_jgs, scenario_record

# 裁判认识的规则项；`metadata` 是导入器加的，重放时要摘掉。
RULE_KEYS = (
  "layouts",
  "first",
  "actions",
  "ruleset",
  "immediate_no_move_elimination",
  "direction",
  "last_flag_draw",
  "allow_pass",
)


def clean_prefix_length(actions):
  """这一局能用到第几手：第一次不是走子的记录为止。

  QQ 把超时记成跳过，把中途退出记成认输，两者让出的那一手都不是任何人的本意，之后的
  局面一路带着这个让步。认输还另有一层：它编的是绝对席位，换到行动席视角没有对应的着
  法，设备采样器也认不出来。棋盘上的着法都排在 PASS_ACTION 之前，比一下就够。
  """
  for ply, action in enumerate(actions):
    if action >= PASS_ACTION:
      return ply
  return len(actions)


def replay_prefix(record, plies):
  """按裁判的规则重放前 `plies` 手，返回局面；中途不合法就抛错。"""
  options = {key: record[key] for key in RULE_KEYS if key in record}
  game = judge.replay(**{**options, "actions": []})
  for action in record["actions"][:plies]:
    game.step(int(action))
  return game


def canonical_prefix(record, plies):
  """把前 `plies` 手逐一换算成行动席视角的着法。

  设备采样器吃的是 canonical 着法，而 canonical 观测把行动席转到 0，所以在那边读不回
  绝对席位——行动席只能在这里、重放的时候记下来。退场会让轮转跳席，硬算也不行。
  """
  options = {key: record[key] for key in RULE_KEYS if key in record}
  game = judge.replay(**{**options, "actions": []})
  moves = []
  for action in record["actions"][:plies]:
    moves.append(transform_action(int(action), (SEATS - game.turn) % SEATS))
    game.step(int(action))
  return moves


def game_row(record, *, low, high):
  """一局的库条目；窗里没有切点就返回 None。

  着法只留到上界为止——切点取不到那之后，后面那段存了也用不上。
  """
  limit = min(clean_prefix_length(record["actions"]), high)
  if limit <= low:
    return None
  return {
    "layouts": np.asarray(record["layouts"], dtype=np.uint8),
    "first": int(record["first"]),
    "direction": int(record.get("direction", 1)),
    "prefix": np.asarray(record["actions"][:limit], dtype=np.int32),
    "canonical": np.asarray(canonical_prefix(record, limit), dtype=np.int32),
    "limit": limit,
  }


def collect_games(paths, *, low, high, seed, wanted):
  """沿着打乱后的档案逐局收，攒够即停；`wanted` 为 0 表示全收。"""
  rng = np.random.default_rng(seed)
  rows, skipped = [], {"unreadable": 0, "no_window": 0, "illegal": 0}

  for index in rng.permutation(len(paths)):
    if wanted and len(rows) >= wanted:
      break
    path = paths[index]
    try:
      record = scenario_record(decode_jgs(path.read_bytes()), path.stem)
    except Exception:
      skipped["unreadable"] += 1
      continue
    if record.get("ruleset", RULESET) != RULESET:
      skipped["unreadable"] += 1
      continue
    try:
      row = game_row(record, low=low, high=high)
    except Exception:
      skipped["illegal"] += 1
      continue
    if row is None:
      skipped["no_window"] += 1
      continue
    rows.append(row)
  return rows, skipped


def pack(rows, *, low, high):
  """摊成定长数组：着法右侧补 -1，可切到第几手单独存。

  窗也一起存：切点是训练时抽的，库自己带着合法范围，省得两头的参数对不上。
  """
  width = max(row["limit"] for row in rows)
  moves = {
    name: np.full((len(rows), width), -1, dtype=np.int32) for name in ("prefix", "canonical")
  }
  for index, row in enumerate(rows):
    for name, stored in moves.items():
      stored[index, : row["limit"]] = row[name]
  return {
    "layouts": np.stack([row["layouts"] for row in rows]),
    "first": np.array([row["first"] for row in rows], dtype=np.uint8),
    "direction": np.array([row["direction"] for row in rows], dtype=np.int8),
    "limit": np.array([row["limit"] for row in rows], dtype=np.int32),
    "window": np.array([low, high], dtype=np.int32),
    **moves,
  }


def replay_paths(source, index, split, *, suffix=".jgs"):
  """档案清单：给了索引就按划分取名字，否则扫整个目录。"""
  source = Path(source)
  if index is None:
    return sorted(source.glob(f"*{suffix}"))
  names = json.loads(Path(index).read_text(encoding="utf-8"))["splits"][split]
  return [source / (name if name.endswith(suffix) else f"{name}{suffix}") for name in names]


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--source", required=True, help="复盘档案目录")
  parser.add_argument("--index", help="划分索引，省略则扫整个目录")
  parser.add_argument("--split", default="train", help="用哪个划分，默认 train")
  parser.add_argument("--output", required=True, help="写到哪个 npz")
  # 下界 25 已经走出开局，上界 250 之后只有 13.7% 的人类对局还活着，再往后同一批长局会被
  # 反复取。定在 25–250，39,781 局里 92.7% 有窗，起手中位 68 手。
  parser.add_argument("--low", type=int, default=25, help="取样窗下界，默认 25 手")
  parser.add_argument("--high", type=int, default=250, help="取样窗上界，默认 250 手")
  parser.add_argument("--count", type=int, default=0, help="最多收多少局，默认全收")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  if not 0 <= args.low < args.high:
    raise SystemExit("expected 0 <= low < high")

  paths = replay_paths(args.source, args.index, args.split)
  rows, skipped = collect_games(
    paths, low=args.low, high=args.high, seed=args.seed, wanted=args.count
  )
  if not rows:
    raise SystemExit("no usable games")

  output = Path(args.output)
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output, **pack(rows, low=args.low, high=args.high))

  limits = np.array([row["limit"] for row in rows])
  summary = {
    "source": str(args.source),
    "split": args.split if args.index else None,
    "archives": len(paths),
    "games": len(rows),
    "cut_points": int((limits - args.low).sum()),
    "window": [args.low, args.high],
    "seed": args.seed,
    "median_limit": int(np.median(limits)),
    "skipped": skipped,
    "seats": SEATS,
  }
  output.with_suffix(".json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
  )
  print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
  main()
