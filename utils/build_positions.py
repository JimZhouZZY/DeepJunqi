"""从人类复盘里抽中局，建成自对弈的开局库。

训练默认从空盘开局，于是中残局只能靠自己走到。这里把复盘重放到指定手数，把当时的
布阵和已走的着法存下来；训练时照着这段前缀走一遍就回到同一个局面，再从那里接着自
对弈。存前缀而不存盘面，是因为裁判重放出来的局面连历史、候选位和手数计数都是自洽
的，自己拼一份反而容易漏。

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


def sample_ply(rng, limit, low, high):
  """在取样窗与干净前缀的交集里取一手，取不到返回 None。"""
  start, stop = low, min(limit, high)
  if stop <= start:
    return None
  return int(rng.integers(start, stop))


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


def collect_positions(paths, *, low, high, seed, wanted):
  """沿着打乱后的档案逐局取一个中局，攒够即停。

  一局只取一个点：同一局相邻两手几乎是同一个局面，都收进去等于给那一局加权。
  """
  rng = np.random.default_rng(seed)
  order = rng.permutation(len(paths))
  rows, skipped = [], {"unreadable": 0, "no_window": 0, "illegal": 0, "clockwise": 0}

  for index in order:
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

    plies = sample_ply(rng, clean_prefix_length(record["actions"]), low, high)
    if plies is None:
      skipped["no_window"] += 1
      continue
    try:
      game = replay_prefix(record, plies)
    except Exception:
      skipped["illegal"] += 1
      continue
    if game.done:
      skipped["no_window"] += 1
      continue

    rows.append(
      {
        "layouts": np.asarray(record["layouts"], dtype=np.uint8),
        "first": int(record["first"]),
        "direction": int(record.get("direction", 1)),
        "prefix": np.asarray(record["actions"][:plies], dtype=np.int32),
        "canonical": np.asarray(canonical_prefix(record, plies), dtype=np.int32),
        "plies": plies,
      }
    )
  return rows, skipped


def pack(rows):
  """摊成定长数组：前缀右侧补 -1，长度单独存。"""
  width = max(row["plies"] for row in rows)
  moves = {name: np.full((len(rows), width), -1, dtype=np.int32) for name in ("prefix", "canonical")}
  for index, row in enumerate(rows):
    for name, stored in moves.items():
      stored[index, : row["plies"]] = row[name]
  return {
    "layouts": np.stack([row["layouts"] for row in rows]),
    "first": np.array([row["first"] for row in rows], dtype=np.uint8),
    "direction": np.array([row["direction"] for row in rows], dtype=np.int8),
    "plies": np.array([row["plies"] for row in rows], dtype=np.int32),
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
  parser.add_argument("--count", type=int, default=10000, help="要多少条，默认一万")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()

  if not 0 <= args.low < args.high:
    raise SystemExit("expected 0 <= low < high")

  paths = replay_paths(args.source, args.index, args.split)
  rows, skipped = collect_positions(
    paths, low=args.low, high=args.high, seed=args.seed, wanted=args.count
  )
  if not rows:
    raise SystemExit("no usable positions")

  output = Path(args.output)
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output, **pack(rows))

  plies = np.array([row["plies"] for row in rows])
  summary = {
    "source": str(args.source),
    "split": args.split if args.index else None,
    "archives": len(paths),
    "positions": len(rows),
    "window": [args.low, args.high],
    "seed": args.seed,
    "median_plies": int(np.median(plies)),
    "skipped": skipped,
    "seats": SEATS,
  }
  output.with_suffix(".json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8"
  )
  print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
  main()
