"""让给定模型列表进行配对换边的单循环比赛，统一拟合 Elo。"""

import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from junqi import judge
from junqi.checkpoint import atomic_write, write_json

ELO_SCALE = 400 / math.log(10)


def fit_elo(names, matches, anchor, anchor_rating=1500.0, prior_sigma=800.0):
  """胜计一分、和计半分，用整批赛果拟合 Elo，避免按处理顺序更新造成偏差。

  固定 anchor 的分数消除整体平移自由度；弱高斯先验使全胜、全负时仍有有限解。
  """
  if len(names) < 2 or len(set(names)) != len(names) or anchor not in names:
    raise ValueError("require unique players and a known anchor")
  if not math.isfinite(anchor_rating) or not math.isfinite(prior_sigma) or prior_sigma <= 0:
    raise ValueError("require finite anchor rating and positive prior sigma")
  indices = {name: index for index, name in enumerate(names)}
  graph = {name: set() for name in names}
  design, scores, games = [], [], []
  totals = {name: dict(wins=0, draws=0, losses=0) for name in names}
  for match in matches:
    left, right = match["left"], match["right"]
    if left not in indices or right not in indices or left == right:
      raise ValueError("match must name two distinct registered players")
    wins, draws, losses = (match[key] for key in ("wins", "draws", "losses"))
    counts = (wins, draws, losses)
    if any(type(value) is not int or value < 0 for value in counts) or not sum(counts):
      raise ValueError("match counts must be nonnegative integers with at least one game")
    row = np.zeros(len(names))
    row[indices[left]], row[indices[right]] = 1, -1
    design.append(row)
    scores.append(wins + 0.5 * draws)
    games.append(sum(counts))
    graph[left].add(right)
    graph[right].add(left)
    for name, values in ((left, counts), (right, counts[::-1])):
      for key, value in zip(("wins", "draws", "losses"), values):
        totals[name][key] += value
  reached, pending = set(), [anchor]
  while pending:
    name = pending.pop()
    if name not in reached:
      reached.add(name)
      pending.extend(graph[name] - reached)
  if len(reached) != len(names):
    raise ValueError("comparison graph is disconnected; ratings need linked matches")

  free = [index for index, name in enumerate(names) if name != anchor]
  matrix = np.asarray(design)[:, free]
  scores, games = np.asarray(scores), np.asarray(games)
  ridge = (ELO_SCALE / prior_sigma) ** 2
  strength = np.zeros(len(free))

  def objective(value):
    differences = matrix @ value
    return float(
      (games * np.logaddexp(0, differences) - scores * differences).sum()
      + ridge * (value @ value) / 2
    )

  for _ in range(100):
    differences = matrix @ strength
    probability = np.exp(-np.logaddexp(0, -differences))
    gradient = matrix.T @ (games * probability - scores) + ridge * strength
    if np.max(np.abs(gradient)) < 1e-9:
      break
    curvature = games * probability * (1 - probability)
    hessian = matrix.T @ (curvature[:, None] * matrix) + ridge * np.eye(len(free))
    direction = np.linalg.solve(hessian, gradient)
    step = 1.0
    while objective(strength - step * direction) > objective(strength) and step > 1e-8:
      step *= 0.5
    strength -= step * direction
  else:
    raise RuntimeError("Elo fit did not converge")

  ratings = np.full(len(names), float(anchor_rating))
  ratings[free] += ELO_SCALE * strength
  table = []
  for name, rating in zip(names, ratings):
    row = totals[name]
    count = sum(row.values())
    table.append(
      dict(
        name=name,
        elo=float(rating),
        games=count,
        **row,
        score=(row["wins"] + 0.5 * row["draws"]) / count,
      )
    )
  return sorted(table, key=lambda row: (-row["elo"], row["name"]))


def layout_report(matches, layouts):
  """按绝对席位统计布局实际胜和负，分母为该布局出场的席次。"""
  counts = np.zeros((len(layouts), 3), dtype=np.int64)
  games = 0
  for match in matches:
    if "layout_pairs" not in match:
      continue
    pairs = match["layout_pairs"]
    if 2 * len(pairs) != match["games"]:
      raise ValueError("incomplete paired layout results")
    for pair in pairs:
      seats, winners = pair["seats"], pair["winners"]
      if len(seats) != 4 or len(winners) != 2 or any(i < 0 or i >= len(layouts) for i in seats):
        raise ValueError("invalid four-seat layout record")
      for winner in winners:
        if winner not in (-1, 0, 1):
          raise ValueError("invalid terminal team")
        for seat, layout_id in enumerate(seats):
          outcome = 1 if winner == -1 else 0 if seat % 2 == winner else 2
          counts[layout_id, outcome] += 1
        games += 1

  rows = []
  for i, (wins, draws, losses) in enumerate(counts.tolist()):
    total = wins + draws + losses
    rows.append(
      dict(
        id=i,
        layout=list(map(int, layouts[i])),
        appearances=total,
        wins=wins,
        draws=draws,
        losses=losses,
        win_rate=wins / total if total else None,
      )
    )
  return dict(recorded_games=games, layouts=rows)


def file_hash(path):
  digest = hashlib.sha256()
  with Path(path).open("rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(block)
  return digest.hexdigest()


@dataclass(frozen=True)
class _MatchConfig:
  """联赛确定的对局参数。进程调度、输出路径和排名基准由联赛单独管理。"""

  ruleset: str
  device: str
  precision: str
  setup: Path | None
  pairs: int
  seed: int
  rotate_layouts: bool
  greedy: bool = False

  @property
  def batch_size(self):
    return min(self.pairs, 32)


def _play_matches(jobs, players, match_config, match_dir, total):
  """每个进程独立持有模型和采样器，只写自己负责的组合，避免共享随机生成器。"""
  import torch

  from junqi.agent import HumanLayoutPolicy, load_move_model, load_setup_policy, make_policy
  from junqi.arena import evaluate, evaluate_two_models, prepare_layouts

  torch.set_num_threads(1)
  two = judge.is_two_dark(match_config.ruleset)
  if two:
    layouts = prepare_layouts(match_config.setup, match_config.pairs, match_config.seed)
  else:
    setup = load_setup_policy(match_config.setup) if match_config.setup else None

  @lru_cache(maxsize=4)
  def policy(name):
    if two:
      model, _, _ = load_move_model(
        players[name], match_config.device, ruleset=match_config.ruleset, use_ema=True
      )
      return model
    return make_policy(players[name], device=match_config.device, greedy=match_config.greedy)

  for index, left, right in jobs:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=match_config.precision == "bf16"):
      try:
        if two:
          result = evaluate_two_models(
            policy(left),
            policy(right),
            layouts=layouts,
            batch_size=match_config.batch_size,
            seed=match_config.seed,
            device=match_config.device,
          )
        else:
          # 用赛程编号派生布局种子，保证中断续赛和并行分片抽到相同的开局。
          layout_seed = match_config.seed + index + 1 if match_config.rotate_layouts else None
          result = evaluate(
            policy(left),
            policy(right),
            pairs=match_config.pairs,
            batch_size=match_config.batch_size,
            seed=match_config.seed,
            shared_setup=setup,
            record_layouts=isinstance(setup, HumanLayoutPolicy),
            layout_seed=layout_seed,
          )
      except ValueError as error:
        raise RuntimeError(f"match {index + 1}: {left} vs {right} failed") from error
    match = dict(left=left, right=right, **result)
    write_json(match_dir / f"{index:05d}.json", match)
    print(
      json.dumps(
        {
          "match": index + 1,
          "total": total,
          "left": left,
          "right": right,
          "wins": match["wins"],
          "draws": match["draws"],
          "losses": match["losses"],
        }
      ),
      flush=True,
    )


def run(args):
  import junqi_four_dark
  import torch

  from junqi import networks
  from junqi.agent import HumanLayoutPolicy, load_setup_policy

  two = judge.is_two_dark(args.ruleset)
  library = None
  if args.rotate_layouts:
    library = load_setup_policy(args.setup) if args.setup and not two else None
    if not isinstance(library, HumanLayoutPolicy):
      raise ValueError("rotating layouts requires a four-dark human layout library")
  device = args.device if args.device is not None else ("cuda" if two else "cpu")
  if two and device != "cuda":
    raise ValueError("双暗 Elo 使用 CUDA 裁判，请选择 CUDA 设备")

  # 小批次 GPU 推理由独立进程并发推进，CPU 对局默认串行。
  parallel = args.parallel if args.parallel is not None else (4 if device == "cuda" else 1)
  if min(args.pairs, parallel) < 1:
    raise ValueError("pairs and parallel must be positive")
  paths = [path.resolve() for path in args.models]
  if len(paths) < 2 or len(set(paths)) != len(paths):
    raise ValueError("provide at least two distinct model files")
  torch.set_num_threads(1)
  if device == "cuda" and not torch.cuda.is_available():
    raise ValueError("CUDA is unavailable in this Python environment")
  # 同名权重用完整路径区分，列表可直接包含不同任务下的 latest.pt。
  stems = Counter(path.stem for path in paths)
  players = {path.stem if stems[path.stem] == 1 else path.as_posix(): str(path) for path in paths}
  names = list(players)
  schedule = list(combinations(names, 2))
  output = args.output
  manifest = output / "manifest.json"
  previous = None
  if manifest.exists():
    if not args.resume:
      raise ValueError("existing tournament requires --resume")
    previous = json.loads(manifest.read_text(encoding="utf-8"))
  elif args.resume:
    raise ValueError("no tournament manifest to resume")
  elif output.exists() and any(output.iterdir()):
    raise ValueError("use an empty output directory for a new tournament")

  # 新联赛使用固定种子和首个模型基准；续赛沿用清单中的随机流与分数原点。
  match_config = _MatchConfig(
    ruleset=args.ruleset,
    device=device,
    precision="bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32",
    setup=args.setup,
    pairs=args.pairs,
    seed=previous["seed"] if previous else 42,
    rotate_layouts=args.rotate_layouts,
  )
  anchor = previous["anchor"] if previous else names[0]
  anchor_rating = previous["anchor_rating"] if previous else 1500
  prior_sigma = previous["prior_sigma"] if previous else 800
  config = {
    "ruleset": args.ruleset,
    "players": {name: {"path": path, "sha256": file_hash(path)} for name, path in players.items()},
    "setup": str(args.setup.resolve()) if args.setup else None,
    "setup_sha256": file_hash(args.setup) if args.setup else None,
    "native_sha256": file_hash(judge.two_dark.__file__ if two else junqi_four_dark.__file__),
    "network_sha256": file_hash(networks.__file__),
    "torch": torch.__version__,
    "device": match_config.device,
    "precision": match_config.precision,
    "pairs": match_config.pairs,
    "batch_size": match_config.batch_size,
    "seed": match_config.seed,
    "greedy": match_config.greedy,
    "anchor": anchor,
    "anchor_rating": anchor_rating,
    "prior_sigma": prior_sigma,
    "schedule": schedule,
  }
  if args.rotate_layouts:
    config["layout_seed_rule"] = "seed + zero_based_match_index + 1"
  if two:
    config["cuda_sha256"] = file_hash(judge.rollout_library_path(args.ruleset))
    config["prefer_ema"] = True
  normalized = json.loads(json.dumps(config))
  if previous is not None and previous != normalized:
    raise ValueError("resuming requires the same models and configuration")
  output.mkdir(parents=True, exist_ok=True)
  write_json(manifest, config)
  match_dir = output / "matches"
  match_dir.mkdir(exist_ok=True)
  jobs = []
  for index, (left, right) in enumerate(schedule):
    path = match_dir / f"{index:05d}.json"
    if path.exists():
      match = json.loads(path.read_text(encoding="utf-8"))
      if (match["left"], match["right"]) != (left, right):
        raise ValueError("stored match does not agree with tournament schedule")
    else:
      jobs.append((index, left, right))
  print(
    json.dumps({"planned": len(schedule), "pending": len(jobs), "parallel": parallel}),
    flush=True,
  )
  if jobs and parallel > 1:
    # spawn 同时适用于 Windows 和 CUDA；进程数不改变任一组合的对局种子。
    with ProcessPoolExecutor(max_workers=parallel, mp_context=get_context("spawn")) as pool:
      futures = [
        pool.submit(
          _play_matches, jobs[index::parallel], players, match_config, match_dir, len(schedule)
        )
        for index in range(min(parallel, len(jobs)))
      ]
      for future in as_completed(futures):
        future.result()
  elif jobs:
    _play_matches(jobs, players, match_config, match_dir, len(schedule))
  matches = [
    json.loads((match_dir / f"{index:05d}.json").read_text(encoding="utf-8"))
    for index in range(len(schedule))
  ]
  rankings = fit_elo(names, matches, anchor, anchor_rating, prior_sigma)
  if any("layout_pairs" in match for match in matches):
    if library is None:
      library = load_setup_policy(args.setup)
    write_json(output / "layout-rates.json", layout_report(matches, library.layouts))
  report = dict(config=config, games=sum(row["games"] for row in matches), rankings=rankings)
  write_json(output / "ratings.json", report)
  lines = [
    f"Elo 基准：{anchor} = {anchor_rating:g}。胜计 1 分，和计 0.5 分。",
    "",
    "| 模型 | Elo | 对局 | 胜 | 和 | 负 | 得分率 |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
  ]
  for row in rankings:
    lines.append(
      f"| {row['name']} | {row['elo']:.1f} | {row['games']} | {row['wins']} | "
      f"{row['draws']} | {row['losses']} | {row['score']:.1%} |"
    )
  atomic_write(output / "ratings.md", lambda handle: handle.write("\n".join(lines) + "\n"))
  return report


def main(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
  parser.add_argument(
    "--models", type=Path, nargs="+", required=True, help="参加单循环的权重路径列表"
  )
  parser.add_argument("--pairs", type=int, default=8, help="每组换边对局的对数，一对为两盘")
  parser.add_argument("--setup", type=Path, help="四暗共用布阵策略或阵型池，双暗共用 .npz 阵型库")
  parser.add_argument("--device", choices=("cpu", "cuda"), help="四暗默认 CPU，双暗使用 CUDA")
  parser.add_argument("--parallel", type=int, help="并行对战进程数，默认 CUDA 为 4、CPU 为 1")
  parser.add_argument("--resume", action="store_true")
  parser.add_argument(
    "--rotate-layouts",
    action="store_true",
    help="各模型配对从四暗人类阵型库独立抽取开局，同对两盘共用布局",
  )
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args(argv)
  try:
    run(args)
  except (ValueError, OSError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
