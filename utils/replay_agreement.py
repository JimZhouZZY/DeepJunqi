"""用 QQ JGS 复盘评测行棋权重与录制者的吻合率，并挖掘两者分歧最大的局面。

`collect` 逐局重放复盘，在录制者每次走子前取权重的策略分布与价值；`report` 汇总各分片，
输出吻合率统计、分歧列表和可在分析棋盘「局面复盘」中打开的棋谱。
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from junqi import CELLS, PASS_ACTION, SEATS, judge, transform_action
from junqi.agent import CheckpointPolicy, four_dark_policy_inputs
from junqi.checkpoint import write_json
from utils.import_replays import decode_jgs, scenario_record, verify_replay

# 每个决策点一行；`report` 只依赖这些列。
_COLUMNS = {
  "game": np.int32,
  "ply": np.int32,
  "seat": np.int8,
  "quiet": np.int16,
  "legal": np.int16,
  "kind": np.int8,
  "capture": np.bool_,
  "action": np.int32,
  "top_action": np.int32,
  "top_capture": np.bool_,
  "probability": np.float32,
  "rank": np.int16,
  "top_probability": np.float32,
  "entropy": np.float32,
  "value": np.float32,
}
_KIND_NAMES = (
  "工兵",
  "排长",
  "连长",
  "营长",
  "团长",
  "旅长",
  "师长",
  "军长",
  "司令",
  "地雷",
  "炸弹",
  "军旗",
)
_SEAT_NAMES = "北东南西"


def _replay_paths(source, shard, shards):
  source = Path(source)
  paths = [source] if source.is_file() else sorted(source.rglob("*"))
  paths = [path for path in paths if path.suffix.lower() == ".jgs" and path.is_file()]
  return paths[shard::shards]


def _decisions(replay):
  """重放一局，逐个给出录制者走子前的模型输入。超时跳过和投降不是他的选择，略去。"""
  hero = replay.recorder % SEATS
  game = judge.replay(**{**replay.record, "actions": []})
  for action in replay.record["actions"]:
    if game.turn == hero and action < PASS_ACTION:
      yield game, action
    game.step(action)


class _Collector:
  """攒够一批局面后做一次前向，把每个决策点压成一行统计。"""

  def __init__(self, policy, batch_size):
    self.policy = policy
    self.batch_size = batch_size
    self.pending = []
    self.rows = {name: [] for name in _COLUMNS}

  def add(self, index, game, action):
    view, model_actions, actions = four_dark_policy_inputs(game, self.policy.history_length)
    seat = game.turn
    chosen = np.flatnonzero(actions == transform_action(action, -seat))
    if chosen.size != 1:
      raise ValueError("recorded move is not among the legal actions")
    board = judge.snapshot(game)["board"]
    src, dst = divmod(action, CELLS)
    meta = {
      "game": index,
      "ply": game.ply,
      "seat": seat,
      "quiet": int(view["global"][3]),
      "kind": int(board[src, 1]),
      "capture": bool(board[dst, 0] >= 0),
      "action": action,
    }
    self.pending.append((view, model_actions, actions, int(chosen[0]), meta, board[:, 0] >= 0))
    if len(self.pending) >= self.batch_size:
      self.flush()

  def flush(self):
    if not self.pending:
      return
    views, model_actions = [item[0] for item in self.pending], [item[1] for item in self.pending]
    observation = {key: np.stack([view[key] for view in views]) for key in views[0]}
    offsets = np.concatenate(([0], np.cumsum([len(ids) for ids in model_actions])))
    _, logits, outcome = self.policy.predict(observation, np.concatenate(model_actions), offsets)
    logits = logits.astype(np.float64)
    for row, (_, ids, actions, chosen, meta, occupied) in enumerate(self.pending):
      scores = logits[row, : len(ids)]
      weights = np.exp(scores - scores.max())
      probabilities = weights / weights.sum()
      top = int(np.argmax(probabilities))
      top_action = int(transform_action(int(actions[top]), meta["seat"]))
      value = outcome[row]
      if value.ndim:
        # Ataraxos 的三个输出依次是负、和、胜的评分。
        wdl = np.exp(value - value.max())
        value = (wdl[2] - wdl[0]) / wdl.sum()
      meta.update(
        legal=len(ids),
        top_action=top_action,
        top_capture=top_action != PASS_ACTION and bool(occupied[top_action % CELLS]),
        probability=probabilities[chosen],
        rank=int(np.count_nonzero(probabilities > probabilities[chosen])) + 1,
        top_probability=probabilities[top],
        entropy=float(-(probabilities * np.log(np.maximum(probabilities, 1e-30))).sum()),
        value=float(value),
      )
      for name in _COLUMNS:
        self.rows[name].append(meta[name])
    self.pending.clear()


def collect(source, policy, output, *, batch_size=256, shard=0, shards=1, limit=None):
  """`policy` 提供 `history_length` 和批量 `predict`，例如 `CheckpointPolicy`。"""
  collector = _Collector(policy, batch_size)
  names, results, heroes, stats = [], [], [], {"files": 0, "skipped": 0}
  for path in _replay_paths(source, shard, shards):
    if limit is not None and len(names) >= limit:
      break
    stats["files"] += 1
    try:
      replay = decode_jgs(path.read_bytes())
      final = verify_replay(replay)
    except ValueError:
      stats["skipped"] += 1
      continue
    hero = replay.recorder % SEATS
    for game, action in _decisions(replay):
      collector.add(len(names), game, action)
    names.append(path.stem)
    heroes.append(hero)
    # 录制者一队的赛果：胜 1、和 0、负 -1；协议和棋与中止的对局记 2。
    results.append(
      2 if not final.done else 0 if final.winner < 0 else 1 if final.winner == hero % 2 else -1
    )
    if len(names) % 500 == 0:
      print(json.dumps({"games": len(names), "decisions": len(collector.rows["game"])}), flush=True)
  collector.flush()
  output = Path(output)
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    names=np.array(names),
    results=np.array(results, dtype=np.int8),
    heroes=np.array(heroes, dtype=np.int8),
    **{name: np.array(collector.rows[name], dtype=kind) for name, kind in _COLUMNS.items()},
  )
  stats.update(games=len(names), decisions=len(collector.rows["game"]))
  print(json.dumps(stats), flush=True)


def _load(paths):
  """合并各分片，对局编号改为合并后的全局编号。"""
  parts, names, results, heroes = {name: [] for name in _COLUMNS}, [], [], []
  for path in paths:
    with np.load(path) as data:
      for name in _COLUMNS:
        column = data[name]
        parts[name].append(column + len(names) if name == "game" else column)
      names.extend(data["names"].tolist())
      results.append(data["results"])
      heroes.append(data["heroes"])
  rows = {name: np.concatenate(columns) for name, columns in parts.items()}
  return rows, names, np.concatenate(results), np.concatenate(heroes)


def _agreement(rows, mask):
  count = int(mask.sum())
  if not count:
    return {"decisions": 0}
  rank, probability = rows["rank"][mask], rows["probability"][mask].astype(np.float64)
  return {
    "decisions": count,
    "top1": float((rank == 1).mean()),
    "top3": float((rank <= 3).mean()),
    "top5": float((rank <= 5).mean()),
    "mean_probability": float(probability.mean()),
    "cross_entropy": float(-np.log(np.maximum(probability, 1e-12)).mean()),
    "mean_legal": float(rows["legal"][mask].mean()),
  }


def _buckets(rows, values, edges, labels):
  index = np.digitize(values, edges)
  return {label: _agreement(rows, index == bucket) for bucket, label in enumerate(labels)}


def _next_values(rows):
  """同一局里录制者下一次决策时的价值；没有下一次时为 NaN。"""
  following = np.full(len(rows["value"]), np.nan, dtype=np.float32)
  same = rows["game"][1:] == rows["game"][:-1]
  following[:-1][same] = rows["value"][1:][same]
  return following


def _move_text(action):
  if action == PASS_ACTION:
    return "跳过"
  src, dst = divmod(int(action), CELLS)

  def cell(index):
    if index >= 120:
      return f"中{index - 119}"
    return f"{_SEAT_NAMES[index // 30]}{index % 30 // 5 + 1}·{index % 5 + 1}"

  return f"{cell(src)} → {cell(dst)}"


def summarize(rows, results):
  everything = np.ones(len(rows["game"]), dtype=bool)
  outcome = results[rows["game"]]
  confident = rows["top_probability"]
  summary = {
    "games": int(len(results)),
    "overall": _agreement(rows, everything),
    "by_ply": _buckets(
      rows, rows["ply"], [40, 100, 200, 400], ["0-39", "40-99", "100-199", "200-399", "400+"]
    ),
    "by_legal_moves": _buckets(
      rows, rows["legal"], [10, 20, 40, 80], ["1-9", "10-19", "20-39", "40-79", "80+"]
    ),
    "by_move_type": {
      "碰子": _agreement(rows, rows["capture"]),
      "走空": _agreement(rows, ~rows["capture"]),
    },
    "by_piece": {
      name: _agreement(rows, rows["kind"] == kind)
      for kind, name in enumerate(_KIND_NAMES)
      if (rows["kind"] == kind).any()
    },
    "by_result": {
      label: _agreement(rows, outcome == code)
      for code, label in ((1, "录制者胜"), (0, "和棋"), (-1, "录制者负"), (2, "未分胜负"))
    },
    # 模型越有把握时，录制者与它一致的比例应当越高；这也是首选概率的校准曲线。
    "by_model_confidence": _buckets(
      rows,
      confident,
      [0.5, 0.7, 0.9, 0.99],
      ["<0.5", "0.5-0.7", "0.7-0.9", "0.9-0.99", ">=0.99"],
    ),
    "type_confusion": {
      "录制者碰子而模型首选走空": int((rows["capture"] & ~rows["top_capture"]).sum()),
      "录制者走空而模型首选碰子": int((~rows["capture"] & rows["top_capture"]).sum()),
      "同为碰子": int((rows["capture"] & rows["top_capture"]).sum()),
      "同为走空": int((~rows["capture"] & ~rows["top_capture"]).sum()),
    },
  }
  decided = np.abs(outcome) == 1
  if decided.any():
    value, won = rows["value"][decided], outcome[decided] == 1
    summary["value_vs_result"] = {
      "decisions": int(decided.sum()),
      "sign_accuracy": float(((value > 0) == won).mean()),
      "mean_value_when_won": float(value[won].mean()) if won.any() else None,
      "mean_value_when_lost": float(value[~won].mean()) if (~won).any() else None,
    }
  return summary


def report(inputs, output, *, source, top_probability, probability, swing, examples):
  rows, names, results, heroes = _load(inputs)
  output = Path(output)
  output.mkdir(parents=True, exist_ok=True)
  summary = summarize(rows, results)
  years = np.array(
    [int(match[1]) if (match := re.search(r"(20\d\d)", name)) else 0 for name in names]
  )
  summary["by_year"] = {
    str(year): _agreement(rows, years[rows["game"]] == year) for year in sorted(set(years.tolist()))
  }

  following = _next_values(rows)
  change = following - rows["value"]
  sharp = (rows["top_probability"] >= top_probability) & (rows["probability"] <= probability)
  # 模型很有把握而录制者走了它几乎不考虑的一手。之后模型自己的评估明显上升，说明模型
  # 低估了这一手；明显下降则更像录制者的失误。对手随后的应对也会改变评估，只作筛选线索。
  groups = {
    "model_blind_spots": sharp & (change >= swing),
    "recorder_mistakes": sharp & (change <= -swing),
    "sharp_disagreements": sharp,
  }
  summary["disagreements"] = {
    "criteria": {
      "top_probability_at_least": top_probability,
      "recorder_probability_at_most": probability,
      "value_swing": swing,
    },
    **{name: int(mask.sum()) for name, mask in groups.items()},
  }
  write_json(output / "summary.json", summary, ensure_ascii=False)

  order = {
    "model_blind_spots": -change,
    "recorder_mistakes": change,
    "sharp_disagreements": rows["probability"] - rows["top_probability"],
  }
  scenarios = []
  for name, mask in groups.items():
    picked = np.flatnonzero(mask)
    picked = picked[
      np.argsort(np.where(np.isnan(order[name][picked]), np.inf, order[name][picked]))
    ]
    with (output / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
      for position in picked:
        game = int(rows["game"][position])
        entry = {
          "replay": names[game],
          "ply": int(rows["ply"][position]),
          "seat": int(rows["seat"][position]),
          "recorder_move": _move_text(rows["action"][position]),
          "recorder_action": int(rows["action"][position]),
          "recorder_probability": float(rows["probability"][position]),
          "recorder_rank": int(rows["rank"][position]),
          "model_move": _move_text(rows["top_action"][position]),
          "model_action": int(rows["top_action"][position]),
          "model_probability": float(rows["top_probability"][position]),
          "value": float(rows["value"][position]),
          "next_value": None if np.isnan(following[position]) else float(following[position]),
          "result": int(results[game]),
        }
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    if source is None or name == "sharp_disagreements":
      continue
    label = "模型可能低估" if name == "model_blind_spots" else "录制者可能失误"
    for number, position in enumerate(picked[:examples], 1):
      game = int(rows["game"][position])
      path = next(Path(source).rglob(names[game] + ".[jJ][gG][sS]"))
      record = scenario_record(decode_jgs(path.read_bytes()), names[game])
      ply, seat = int(rows["ply"][position]), int(rows["seat"][position])
      record["metadata"].update(
        id=f"{record['metadata']['id']}-p{ply}",
        title=f"{label} {number:03d} · {names[game]} 第 {ply + 1} 手",
        category=label,
        target_ply=ply,
        review_question=f"{_SEAT_NAMES[seat]}方（录制者）行棋。",
        answer=(
          f"录制者走 {_move_text(rows['action'][position])}，模型给它 "
          f"{rows['probability'][position]:.1%}（第 {rows['rank'][position]} 选）。模型首选 "
          f"{_move_text(rows['top_action'][position])}（{rows['top_probability'][position]:.1%}）。"
          f"模型对录制者一方的评估从 {rows['value'][position]:+.2f} 变为 {following[position]:+.2f}。"
        ),
        expected_actions=[int(rows["top_action"][position])],
      )
      scenarios.append(record)
  if scenarios:
    write_json(output / "scenarios.json", scenarios, indent=None, ensure_ascii=False, compact=True)
  print(json.dumps({"overall": summary["overall"], **summary["disagreements"]}, ensure_ascii=False))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  commands = parser.add_subparsers(dest="command", required=True)
  gather = commands.add_parser("collect", help="evaluate a checkpoint on the recorder's decisions")
  gather.add_argument("source", type=Path, help="a JGS file or a directory of extracted JGS files")
  gather.add_argument("--checkpoint", type=Path, required=True)
  gather.add_argument("--output", type=Path, required=True, help="decision statistics (.npz)")
  gather.add_argument("--device", default="cpu")
  gather.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
  gather.add_argument("--batch-size", type=int, default=256)
  gather.add_argument("--shard", type=int, default=0)
  gather.add_argument("--shards", type=int, default=1)
  gather.add_argument("--limit", type=int, help="stop after this many games")
  digest = commands.add_parser("report", help="summarize collected shards and mine disagreements")
  digest.add_argument("inputs", type=Path, nargs="+", help="files written by collect")
  digest.add_argument("--output", type=Path, required=True, help="report directory")
  digest.add_argument("--source", type=Path, help="JGS directory, to export workbench scenarios")
  digest.add_argument("--top-probability", type=float, default=0.9)
  digest.add_argument("--probability", type=float, default=0.02)
  digest.add_argument("--swing", type=float, default=0.2)
  digest.add_argument("--examples", type=int, default=50, help="scenarios exported per group")
  args = parser.parse_args()
  try:
    if args.command == "collect":
      if not 0 <= args.shard < args.shards:
        raise ValueError("shard must be below the shard count")
      collect(
        args.source,
        CheckpointPolicy(args.checkpoint, args.device, True, precision=args.precision),
        args.output,
        batch_size=args.batch_size,
        shard=args.shard,
        shards=args.shards,
        limit=args.limit,
      )
    else:
      report(
        args.inputs,
        args.output,
        source=args.source,
        top_probability=args.top_probability,
        probability=args.probability,
        swing=args.swing,
        examples=args.examples,
      )
  except (OSError, ValueError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
