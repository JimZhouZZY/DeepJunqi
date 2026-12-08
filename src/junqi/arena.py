"""执行单局或批量策略对局，生成棋谱并进行换边配对评估。"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from . import KINDS, LAYOUT_SIZE, NO_ACTION, RULESET, SEATS, Batch, judge
from .agent import (
  CheckpointPolicy,
  four_dark_policy_inputs,
  load_move_model,
  make_policy,
  sample_two_dark_setup_checkpoint,
  select_actions,
  select_rows,
)
from .checkpoint import latest_snapshots, write_json
from .heuristics import HiddenMacV7Teacher
from .search import information_state


def play_game(
  north_south,
  east_west,
  *,
  layout_seed,
  move_seed,
  first=0,
  north_south_setup=None,
  east_west_setup=None,
  allow_pass=False,
  layouts=None,
  direction=1,
):
  """Run each policy on only its acting seat's canonical view.

  传入 `layouts` 时直接使用这四席阵型，布阵策略与 `layout_seed` 不再参与。
  """
  layout_rng = np.random.default_rng(layout_seed)
  move_rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(move_seed).spawn(2)]
  if layouts is None:
    layouts = judge.random_layouts(layout_seed)
    for side, setup in enumerate((north_south_setup, east_west_setup)):
      if setup is not None:
        layouts[side::2] = setup.sample(layout_rng, 2)
  game = judge.game_from_layouts(layouts, first=first, allow_pass=allow_pass, direction=direction)
  teams = (north_south, east_west)
  while not game.done:
    side = game.turn % 2
    policy = teams[side]
    if getattr(policy, "needs_information_state", False):
      # 搜索策略读取本席的完整信息状态，由驱动从真实棋局中整理。
      state = information_state(game, policy.history_length)
      game.step(policy.choose(state, move_rngs[side]), canonical=True)
      continue
    # 逆时针对局由输入适配层镜像，策略选出的模型动作再换回裁判编号。
    view, legal, step_actions = four_dark_policy_inputs(game, policy.history_length)
    batched_view = {key: value[None] for key, value in view.items()}
    actions = policy(batched_view, legal, np.array([0, len(legal)]), move_rngs[side])
    game.step(int(step_actions[np.flatnonzero(legal == actions[0])[0]]), canonical=True)
  record = judge.record(game)
  record["layouts"] = record["layouts"].tolist()
  record["actions"] = record["actions"].tolist()
  return game.winner, record


def play_leg(
  candidate,
  opponent,
  layouts,
  candidate_side,
  rng,
  *,
  diagnostics=None,
  max_quiet=None,
  allow_pass=False,
):
  batch = Batch(len(layouts), allow_pass=allow_pass)
  judge.reset_layouts(batch, layouts)
  first = np.arange(len(layouts)) % SEATS
  history = max(candidate.history_length, opponent.history_length)
  while True:
    observation = batch.observe(history_limit=history, canonical=True)
    if diagnostics is not None:
      np.maximum(max_quiet, observation["global"][:, 3], out=max_quiet)
    active = observation["global"][:, 4] == 0
    if not active.any():
      result = batch.observe(history_limit=0)["global"]
      winner = result[:, 5]
      outcomes = np.where(winner < 0, 0, np.where(winner == candidate_side, 1, -1))
      if diagnostics is not None:
        diagnostics.quiet_limit_draws += sum(
          game["terminal_reason"] == "NO_COLLISION_LIMIT" for game in batch.status()
        )
      return outcomes, result[:, 2]

    ids, offsets = batch.legal_actions(canonical=True)
    # canonical 首席编号是绝对首席减去当前席位，据此恢复绝对队伍。
    actor_side = (first - observation["global"][:, 11]) % 2
    candidate_rows = actor_side == candidate_side
    actions = np.full(len(layouts), NO_ACTION, dtype=np.int32)
    for policy, mask in ((candidate, candidate_rows), (opponent, ~candidate_rows)):
      rows = np.flatnonzero(active & mask)
      if rows.size:
        obs_subset, ids_subset, offsets_subset = select_rows(observation, ids, offsets, rows)
        actions[rows] = policy(obs_subset, ids_subset, offsets_subset, rng)
    batch.step(actions, canonical=True)


@dataclass
class _Diagnostics:
  quiet_limit_draws: int = 0


def _result(outcomes):
  wins = int(np.count_nonzero(outcomes > 0))
  draws = int(np.count_nonzero(outcomes == 0))
  losses = int(np.count_nonzero(outcomes < 0))
  return {
    "games": wins + draws + losses,
    "wins": wins,
    "draws": draws,
    "losses": losses,
    "score": (wins + 0.5 * draws) / (wins + draws + losses),
  }


def _sample_layouts(setup, count, rng):
  sampled = np.asarray(setup.sample(rng, count))
  if sampled.shape != (count, LAYOUT_SIZE) or sampled.dtype.kind not in "iu":
    raise ValueError("setup policy must return one integer layout per seat")
  if np.any((sampled < 0) | (sampled >= KINDS)):
    raise ValueError("setup policy returned a piece outside the ruleset")
  return sampled.astype(np.uint8, copy=False)


def _paired_layouts(layouts, candidate_setup, opponent_setup, setup_rng):
  """Return the two legs, keeping each custom setup with the policy that drew it."""
  if candidate_setup is None and opponent_setup is None:
    return layouts, layouts
  first_leg = np.array(layouts, dtype=np.uint8, copy=True)
  count = len(first_leg)
  for side, setup in enumerate((candidate_setup, opponent_setup)):
    if setup is None:
      continue
    sampled = _sample_layouts(setup, count * 2, setup_rng)
    first_leg[:, side::2] = sampled.reshape(count, 2, LAYOUT_SIZE)
  return first_leg, np.roll(first_leg, 1, axis=1)


def evaluate(
  candidate,
  opponent,
  *,
  pairs,
  batch_size,
  seed,
  candidate_setup=None,
  opponent_setup=None,
  shared_setup=None,
  record_layouts=False,
  layout_seed=None,
  diagnostics=False,
  allow_pass=False,
):
  """执行两方的一组换边赛，每对比赛保持绝对先手一致。

  使用共享布阵时，两盘沿用相同的四席布局。layout_seed 仅控制这组布局的抽样；
  record_layouts 将实际布局编号和裁判胜方写入赛果，供调用方汇总。
  """
  if pairs < 1 or batch_size < 1:
    raise ValueError("pairs and batch-size must be positive")
  team_setups = candidate_setup is not None or opponent_setup is not None
  if shared_setup is not None and team_setups:
    raise ValueError("shared setup is incompatible with team setup policies")
  if record_layouts and not hasattr(shared_setup, "layouts"):
    raise ValueError("recording layout IDs requires a shared layout library")
  start = perf_counter()
  # 阵型、两盘行棋、区间重采样各用独立随机流，互不影响采样序列。
  layouts_rng, even_rng, odd_rng, interval_rng, setup_rng = [
    np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
  ]
  if shared_setup is not None:
    if layout_seed is not None:
      setup_rng = np.random.default_rng(layout_seed)
    shared_layouts = _sample_layouts(shared_setup, pairs * SEATS, setup_rng)
    shared_layouts = shared_layouts.reshape(pairs, SEATS, LAYOUT_SIZE)
  else:
    layouts_seeds = layouts_rng.integers(np.iinfo(np.int64).max, size=pairs)
  outcomes = np.empty((pairs, 2), dtype=np.int8)
  lengths = np.empty((pairs, 2), dtype=np.int32)
  report = _Diagnostics() if diagnostics else None
  max_quiet = np.zeros((pairs, 2), dtype=np.int32) if diagnostics else None
  for begin in range(0, pairs, batch_size):
    stop = min(pairs, begin + batch_size)
    if shared_setup is not None:
      layouts = shared_layouts[begin:stop]
      legs = (layouts, layouts)
    else:
      layouts = [judge.random_layouts(int(value)) for value in layouts_seeds[begin:stop]]
      legs = _paired_layouts(layouts, candidate_setup, opponent_setup, setup_rng)
    for side, (leg, rng) in enumerate(zip(legs, (even_rng, odd_rng))):
      outcomes[begin:stop, side], lengths[begin:stop, side] = play_leg(
        candidate,
        opponent,
        leg,
        side,
        rng,
        diagnostics=report,
        max_quiet=max_quiet[begin:stop, side] if diagnostics else None,
        allow_pass=allow_pass,
      )

  # 以整对对局为单位重采样，保留同阵型两盘之间的关联。
  pair_scores = (outcomes.mean(axis=1) + 1) / 2
  confidence = None
  if pairs > 1:
    resampled = np.empty(4_000)
    for start_index in range(0, len(resampled), 128):
      length = min(128, len(resampled) - start_index)
      indices = interval_rng.integers(pairs, size=(length, pairs))
      resampled[start_index : start_index + length] = pair_scores[indices].mean(axis=1)
    confidence = np.quantile(resampled, (0.025, 0.975)).tolist()

  result = {
    "candidate": candidate.name,
    "opponent": opponent.name,
    "ruleset": RULESET,
    "deployment": (
      "paired_shared_setups"
      if shared_setup is not None
      else "paired_policy_setups"
      if team_setups
      else "engine_random"
    ),
    "pairs": pairs,
    "seed": seed,
    "batch_size": batch_size,
    **_result(outcomes),
    "paired_bootstrap_95": confidence,
    "candidate_starts": _result(outcomes[np.arange(pairs), (np.arange(pairs) % batch_size) % 2]),
    "candidate_moves_second": _result(
      outcomes[np.arange(pairs), 1 - (np.arange(pairs) % batch_size) % 2]
    ),
    "plies": int(lengths.sum()),
    "mean_plies_per_game": float(lengths.mean()),
    "wall_seconds": perf_counter() - start,
  }
  if report is not None:
    result["diagnostics"] = {
      "quiet_limit_draws": report.quiet_limit_draws,
      "median_max_quiet_plies": float(np.median(max_quiet)),
    }
  if record_layouts:
    # 两盘的绝对座位和布局不变。把候选方视角的结果转回裁判队号，和棋记为 -1。
    layout_ids = {row.tobytes(): i for i, row in enumerate(shared_setup.layouts)}
    result["layout_pairs"] = [
      {
        "seats": [layout_ids[row.tobytes()] for row in board],
        "winners": [
          -1 if outcome == 0 else side if outcome > 0 else 1 - side
          for side, outcome in enumerate(scores)
        ],
      }
      for board, scores in zip(shared_layouts, outcomes)
    ]
  if allow_pass:
    result["allow_pass"] = True
  return result


def evaluate_main(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
  parser.add_argument("--candidate", required=True, help="checkpoint path or named heuristic")
  parser.add_argument(
    "--opponent",
    action="append",
    default=[],
    help="checkpoint path or named heuristic (repeat for several)",
  )
  parser.add_argument(
    "--opponent-dir",
    type=Path,
    help="also evaluate the last immutable checkpoint_*.pt snapshots in this directory",
  )
  parser.add_argument("--opponent-count", type=int, default=3)
  parser.add_argument("--candidate-setup", type=Path, help="setup policy for the candidate team")
  parser.add_argument("--opponent-setup", type=Path, help="setup policy for each opponent team")
  parser.add_argument(
    "--shared-setup",
    type=Path,
    help="draw all four layouts once and keep their seats fixed across both legs",
  )
  parser.add_argument("--pairs", type=int, default=64)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--seed", type=int, default=420142)
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--greedy", action="store_true", help="use argmax for checkpoints")
  parser.add_argument("--allow-pass", action="store_true", help="enable four-dark pass rules")
  parser.add_argument(
    "--candidate-temperature",
    type=float,
    help="checkpoint sampling temperature, zero for argmax; overrides --greedy",
  )
  parser.add_argument(
    "--candidate-reversal-penalty",
    type=float,
    default=0.0,
    help="subtract this many logits from an immediate quiet reversal",
  )
  parser.add_argument(
    "--candidate-take-last-flag",
    action="store_true",
    help="take a legal capture of the opposing team's final revealed flag",
  )
  parser.add_argument(
    "--diagnostics",
    action="store_true",
    help="report quiet-limit draws and the median longest quiet streak",
  )
  parser.add_argument("--output", type=Path, help="write JSON results")
  args = parser.parse_args(argv)

  opponents = args.opponent.copy()
  if args.opponent_dir:
    if args.opponent_count < 1:
      parser.error("--opponent-count must be positive")
    snapshots = latest_snapshots(args.opponent_dir, args.opponent_count)
    if not snapshots:
      parser.error(f"no immutable checkpoints in {args.opponent_dir}")
    opponents.extend(str(path) for path in snapshots)
  if not opponents:
    parser.error("supply --opponent or --opponent-dir")
  if args.shared_setup and (args.candidate_setup or args.opponent_setup):
    parser.error("--shared-setup is incompatible with --candidate-setup or --opponent-setup")
  candidate_setup = opponent_setup = shared_setup = None
  if args.candidate_setup or args.opponent_setup or args.shared_setup:
    from .agent import load_setup_policy

    if args.candidate_setup:
      candidate_setup = load_setup_policy(args.candidate_setup, args.device)
    if args.opponent_setup:
      opponent_setup = load_setup_policy(args.opponent_setup, args.device)
    if args.shared_setup:
      shared_setup = load_setup_policy(args.shared_setup, args.device)
  try:
    candidate = make_policy(
      args.candidate,
      args.device,
      args.greedy and args.candidate_temperature is None,
      temperature=1.0 if args.candidate_temperature is None else args.candidate_temperature,
      reversal_penalty=args.candidate_reversal_penalty,
      take_last_flag=args.candidate_take_last_flag,
    )
  except ValueError as error:
    parser.error(str(error))
  results = []
  for spec in dict.fromkeys(opponents):
    opponent = make_policy(spec, args.device, args.greedy)
    result = evaluate(
      candidate,
      opponent,
      pairs=args.pairs,
      batch_size=args.batch_size,
      seed=args.seed,
      candidate_setup=candidate_setup,
      opponent_setup=opponent_setup,
      shared_setup=shared_setup,
      diagnostics=args.diagnostics,
      allow_pass=args.allow_pass,
    )
    if args.candidate_setup or args.opponent_setup:
      result["candidate_setup"] = str(args.candidate_setup) if args.candidate_setup else None
      result["opponent_setup"] = str(args.opponent_setup) if args.opponent_setup else None
    if args.shared_setup:
      result["shared_setup"] = str(args.shared_setup)
    result["checkpoint_sampling"] = "argmax" if args.greedy else "categorical"
    if isinstance(candidate, CheckpointPolicy) and (
      args.candidate_temperature is not None
      or args.candidate_reversal_penalty
      or args.candidate_take_last_flag
    ):
      result["candidate_inference"] = {
        "temperature": candidate.temperature,
        "reversal_penalty": candidate.reversal_penalty,
        "take_last_flag": candidate.take_last_flag,
      }
      result["opponent_temperature"] = getattr(opponent, "temperature", None)
      result.pop("checkpoint_sampling")
    results.append(result)
    print(json.dumps(result), flush=True)
  if args.output:
    write_json(args.output, results)


def play_main(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
  parser.add_argument("--north-south", required=True, help="checkpoint or named policy")
  parser.add_argument("--east-west", default="random", help="checkpoint or named policy")
  parser.add_argument("--north-south-setup", type=Path)
  parser.add_argument("--east-west-setup", type=Path)
  sides = ("north_south", "east_west")
  for side in sides:
    option = side.replace("_", "-")
    parser.add_argument(
      f"--{option}-temperature",
      type=float,
      default=1.0,
      help="checkpoint sampling temperature (0 chooses the top move)",
    )
    parser.add_argument(
      f"--{option}-reversal-penalty",
      type=float,
      default=0.0,
      help="subtract this score for reversing the seat's last quiet move",
    )
    parser.add_argument(
      f"--{option}-take-last-flag",
      action="store_true",
      help="capture a revealed final enemy flag when legally reachable",
    )
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--layout-seed", type=int, default=27)
  parser.add_argument("--move-seed", type=int, default=71)
  parser.add_argument("--first", type=int, choices=range(4), default=0)
  parser.add_argument("--allow-pass", action="store_true", help="enable four-dark pass rules")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args(argv)

  def load_setup(path):
    if path is None:
      return None
    from .agent import load_setup_policy

    return load_setup_policy(path, args.device)

  try:
    names = [getattr(args, side) for side in sides]
    inference = [
      {
        key: getattr(args, f"{side}_{key}")
        for key in ("temperature", "reversal_penalty", "take_last_flag")
      }
      for side in sides
    ]
    policies = [
      make_policy(name, args.device, **options) for name, options in zip(names, inference)
    ]
    winner, record = play_game(
      *policies,
      layout_seed=args.layout_seed,
      move_seed=args.move_seed,
      first=args.first,
      north_south_setup=load_setup(args.north_south_setup),
      east_west_setup=load_setup(args.east_west_setup),
      allow_pass=args.allow_pass,
    )
    record["metadata"] = {
      "title": "四暗军棋实战",
      "teams": [Path(name).name for name in names],
      "provenance": {
        "policies": names,
        "layout_seed": args.layout_seed,
        "move_seed": args.move_seed,
        "setups": [
          str(path) if path else None for path in (args.north_south_setup, args.east_west_setup)
        ],
        "inference": inference,
      },
    }
    write_json(args.output, record, ensure_ascii=False)
  except (ValueError, OSError) as error:
    parser.error(str(error))
  print(json.dumps({"winner": winner, "plies": len(record["actions"]), "record": str(args.output)}))


def play_batch(
  left,
  right,
  layouts,
  first,
  history_limit,
  device,
  max_plies,
  deterministic,
  seed,
  *,
  repetition_rule="threefold",
  no_combat_limit=200,
):
  import torch

  from .judge import CudaBatch

  if seed is not None:
    torch.manual_seed(seed)
  batch = CudaBatch(
    layouts,
    ruleset=judge.two_dark.RULESET,
    first=first,
    history_limit=history_limit,
    legal_width=512,
    device=device,
    repetition_rule=repetition_rule,
    no_combat_limit=no_combat_limit,
    ply_limit=max_plies,
  )
  size = len(layouts)
  first_tensor = torch.as_tensor(first, device=device, dtype=torch.int32)
  for _ in range(max_plies):
    observation, legal, counts = batch.read()
    active = observation["global"][:, 4] == 0
    if not bool(active.any()):
      break
    acting_seat = (first_tensor + observation["global"][:, 2]) % 2
    selected = torch.zeros(size, dtype=torch.long, device=device)
    selected += select_actions(
      left, observation, legal, counts, active & (acting_seat == 0), deterministic, device
    )
    selected += select_actions(
      right, observation, legal, counts, active & (acting_seat == 1), deterministic, device
    )
    actions = legal.gather(1, selected[:, None]).squeeze(1).to(torch.int32)
    actions = torch.where(active, actions, torch.full_like(actions, -1))
    batch.step(actions)
  final, _, _ = batch.read(viewer=0)
  batch.check()
  return final["global"]


def _terminal_winners(state, max_plies):
  unfinished = int((state[:, 4] == 0).sum().item())
  if unfinished:
    raise RuntimeError(
      "two-dark evaluation requires a terminal result for every game. "
      f"{unfinished} of {len(state)} games remained unfinished after {max_plies} plies."
    )
  return state[:, 5].long()


def play_pair(
  left,
  right,
  layouts,
  first,
  history_limit,
  device,
  max_plies,
  deterministic,
  seed,
  *,
  batch_games=None,
  **rules,
):
  import torch

  size = len(layouts)
  batch_games = batch_games or size
  batches = [
    play_batch(
      left,
      right,
      layouts[start : start + batch_games],
      first[start : start + batch_games],
      history_limit,
      device,
      max_plies,
      deterministic,
      (seed + start if seed is not None else None),
      **rules,
    )
    for start in range(0, size, batch_games)
  ]
  state = torch.cat(batches) if len(batches) > 1 else batches[0]
  size = len(layouts)
  winner = _terminal_winners(state, max_plies)
  decisive = winner >= 0
  left_wins = decisive & (winner == 0)
  right_wins = decisive & (winner == 1)
  plies = state[:, 2].float()
  return {
    "games": size,
    "decisive": int(decisive.sum().item()),
    "undecided_or_limit": int((~decisive).sum().item()),
    "left_wins": int(left_wins.sum().item()),
    "right_wins": int(right_wins.sum().item()),
    "left_win_rate_all": float(left_wins.float().mean().item()),
    "right_win_rate_all": float(right_wins.float().mean().item()),
    "left_win_rate_decisive": float(
      left_wins.float().sum().item() / max(1, int(decisive.sum().item()))
    ),
    "right_win_rate_decisive": float(
      right_wins.float().sum().item() / max(1, int(decisive.sum().item()))
    ),
    "mean_plies": float(plies.mean().item()),
    "mean_plies_decisive": float(plies[decisive].mean().item()) if bool(decisive.any()) else 0.0,
  }


def prepare_layouts(path: str | None, games: int, seed: int):
  if path:
    with np.load(path, allow_pickle=False) as data:
      source = np.asarray(data["layouts"], dtype=np.uint8)
  else:
    source = np.stack(
      [judge.random_layouts(seed + i, ruleset=judge.two_dark.RULESET) for i in range(games)]
    ).astype(np.uint8)
  if len(source) < games:
    raise ValueError(f"evaluation layout bank has {len(source)} layouts, need {games}")
  rng = np.random.default_rng(seed)
  indices = rng.choice(len(source), size=games, replace=False)
  return source[indices].copy()


def evaluate_two_models(candidate, opponent, *, layouts, batch_size, seed, device):
  """同一阵型和先手下交换红黑双方，按候选模型视角统计完整对局。"""
  import torch

  pairs = len(layouts)
  history = max(candidate.history_length, opponent.history_length)
  outcomes = np.empty((pairs, 2), dtype=np.int8)
  total_plies = 0
  with torch.inference_mode():
    for start in range(0, pairs, batch_size):
      chunk = layouts[start : start + batch_size]
      first = (np.arange(start, start + len(chunk)) + seed) % 2
      for side, (red, black) in enumerate(((candidate, opponent), (opponent, candidate))):
        state = play_batch(
          red,
          black,
          chunk,
          first,
          history,
          device,
          judge.two_dark.MAX_PLY,
          False,
          seed + 2 * start + side,
        )
        winner = _terminal_winners(state, judge.two_dark.MAX_PLY).cpu().numpy()
        outcomes[start : start + len(chunk), side] = np.where(
          winner < 0, 0, np.where(winner == side, 1, -1)
        )
        total_plies += int(state[:, 2].sum().item())
  return dict(ruleset=judge.two_dark.RULESET, pairs=pairs, plies=total_plies, **_result(outcomes))


def checkpoint_setups(checkpoint, count, device, seed, layout_library=None, *, use_ema=True):
  """Sample an owned setup policy, or draw red-side templates from an explicit bank."""
  if layout_library:
    return prepare_layouts(layout_library, count, seed)[:, 0].copy()
  if checkpoint is None:
    return prepare_layouts(None, count, seed)[:, 0].copy()
  return sample_two_dark_setup_checkpoint(checkpoint, count, device, seed, use_ema=use_ema)


def evaluate_two(argv):
  import torch

  from .checkpoint import BOARD_XY, LEGACY_ZERO, checkpoint_coordinate_format

  if argv[:1] == ["heuristic"]:
    return _teacher_main(argv[1:])
  parser = judge.ruleset_parser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--reference-checkpoint")

  parser.add_argument("--layout-library")
  parser.add_argument("--reference-layout-library")
  parser.add_argument("--own-layouts", action="store_true")
  parser.add_argument("--coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument("--reference-coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument(
    "--repetition-rule", choices=judge.TWO_DARK_REPETITION_MODES, default="threefold"
  )
  parser.add_argument("--no-combat-limit", type=int, default=200)
  parser.add_argument("--batch-games", type=int)
  parser.add_argument("--games", type=int, default=512)
  parser.add_argument("--seed", type=int, default=20261125)
  parser.add_argument("--max-plies", type=int, default=judge.two_dark.MAX_PLY)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--stochastic", action="store_true")
  parser.add_argument("--no-random", action="store_true", help="omit random-opponent cases")
  parser.add_argument(
    "--use-ema",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="evaluate the EMA checkpoint by default, or pass --no-use-ema for raw weights",
  )
  parser.add_argument("--output")
  args = parser.parse_args(argv)
  if args.games < 1:
    parser.error("--games must be positive")
  if not 1 <= args.max_plies <= judge.two_dark.MAX_PLY or args.no_combat_limit < 0:
    parser.error("invalid two-dark ply limits")
  if args.batch_games is not None and args.batch_games < 1:
    parser.error("--batch-games must be positive")
  if args.reference_layout_library and not args.own_layouts:
    parser.error("--reference-layout-library requires --own-layouts")
  if args.no_random and not args.reference_checkpoint:
    parser.error("--no-random requires --reference-checkpoint")

  device = torch.device(args.device)
  if device.type != "cuda":
    raise ValueError("two-dark evaluation requires a CUDA device")
  torch.cuda.set_device(device)
  model, checkpoint, model_key = load_move_model(
    args.checkpoint,
    device,
    ruleset=judge.two_dark.RULESET,
    use_ema=args.use_ema,
    coordinate_format=args.coordinate_format,
  )
  reference = None
  reference_checkpoint = reference_key = None
  if args.reference_checkpoint:
    reference, reference_checkpoint, reference_key = load_move_model(
      args.reference_checkpoint,
      device,
      ruleset=judge.two_dark.RULESET,
      use_ema=args.use_ema,
      coordinate_format=args.reference_coordinate_format,
    )
  if args.own_layouts:
    own = checkpoint_setups(
      checkpoint, args.games, device, args.seed, args.layout_library, use_ema=args.use_ema
    )

    def own_pair(opponent_layouts):
      return (
        judge.two_dark_setup_layouts(np.stack((own, opponent_layouts), axis=1)),
        judge.two_dark_setup_layouts(np.stack((opponent_layouts, own), axis=1)),
      )

    random_layouts = (
      own_pair(checkpoint_setups(None, args.games, device, args.seed + 1))
      if not args.no_random
      else None
    )
    reference_layouts = (
      own_pair(
        checkpoint_setups(
          reference_checkpoint,
          args.games,
          device,
          args.seed + 2,
          args.reference_layout_library,
          use_ema=args.use_ema,
        )
      )
      if reference is not None
      else None
    )
  else:
    common = prepare_layouts(args.layout_library, args.games, args.seed)
    random_layouts = reference_layouts = (common, common)
  first = (np.arange(args.games, dtype=np.uint8) + np.uint8(args.seed % 2)) % 2
  deterministic = not args.stochastic

  results = {
    "checkpoint": str(args.checkpoint),
    "checkpoint_update": int(checkpoint["update"]),
    "reference_checkpoint": str(args.reference_checkpoint) if args.reference_checkpoint else None,
    "reference_update": int(reference_checkpoint["update"]) if reference_checkpoint else None,
    "games_per_case": args.games,
    "layout_mode": "own" if args.own_layouts else "shared",
    "repetition_rule": args.repetition_rule,
    "no_combat_limit": args.no_combat_limit,
    "max_plies": args.max_plies,
    "layout_library": str(args.layout_library) if args.layout_library else None,
    "seed": args.seed,
    "policy_mode": "stochastic" if args.stochastic else "greedy",
    "checkpoint_model_key": model_key,
    "reference_model_key": reference_key,
    "coordinate_format": checkpoint_coordinate_format(checkpoint, args.coordinate_format),
    "reference_coordinate_format": (
      checkpoint_coordinate_format(reference_checkpoint, args.reference_coordinate_format)
      if reference_checkpoint is not None
      else None
    ),
    "cases": [],
  }

  def run_case(name, left, right, current_side, seed_offset, layouts):
    history_limit = max(policy.history_length for policy in (left, right) if policy is not None)
    result = play_pair(
      left,
      right,
      layouts,
      first,
      history_limit,
      device,
      args.max_plies,
      deterministic,
      args.seed + seed_offset,
      batch_games=args.batch_games,
      repetition_rule=args.repetition_rule,
      no_combat_limit=args.no_combat_limit,
    )
    current_wins = result["left_wins"] if current_side == 0 else result["right_wins"]
    current_rate_all = (
      result["left_win_rate_all"] if current_side == 0 else result["right_win_rate_all"]
    )
    current_rate_decisive = (
      result["left_win_rate_decisive"] if current_side == 0 else result["right_win_rate_decisive"]
    )
    current_draws = result["games"] - result["decisive"]
    current_score_all = (current_wins + 0.5 * current_draws) / result["games"]
    results["cases"].append(
      {
        "name": name,
        "current_side": current_side,
        "current_wins": current_wins,
        "current_draws": current_draws,
        "current_losses": result["games"] - current_wins - current_draws,
        "current_win_rate_all": current_rate_all,
        "current_win_rate_decisive": current_rate_decisive,
        "current_score_all": current_score_all,
        **result,
      }
    )

  if not args.no_random:
    run_case("current_vs_random_seat0", model, None, 0, 1, random_layouts[0])
    run_case("current_vs_random_seat1", None, model, 1, 2, random_layouts[1])
  if reference is not None:
    run_case("current_vs_reference_seat0", model, reference, 0, 3, reference_layouts[0])
    run_case("current_vs_reference_seat1", reference, model, 1, 4, reference_layouts[1])

  text = json.dumps(results, ensure_ascii=False, indent=2)
  print(text)
  if args.output:
    output = Path(args.output)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(text + "\n", encoding="utf-8")
    os.replace(temporary, output)


def _play_teacher(
  left, right, layouts_data, first, history_limit, device, max_plies, stochastic, seed
):
  state = play_batch(
    left, right, layouts_data, first, history_limit, device, max_plies, not stochastic, seed
  )
  size = len(layouts_data)
  winner = _terminal_winners(state, max_plies)
  decisive = winner >= 0
  left_wins = decisive & (winner == 0)
  right_wins = decisive & (winner == 1)
  draws = ~decisive
  return {
    "games": size,
    "decisive": int(decisive.sum()),
    "draws_or_limit": int(draws.sum()),
    "left_wins": int(left_wins.sum()),
    "right_wins": int(right_wins.sum()),
    "left_score": float((left_wins.float() + 0.5 * draws.float()).mean()),
    "right_score": float((right_wins.float() + 0.5 * draws.float()).mean()),
    "mean_plies": float(state[:, 2].float().mean()),
  }


def _teacher_main(argv):
  import torch

  parser = judge.ruleset_parser()
  parser.add_argument("--checkpoint", required=True)
  parser.add_argument("--layout-library", required=True)
  parser.add_argument("--games", type=int, default=512)
  parser.add_argument("--seed", type=int, default=20271100)
  parser.add_argument("--max-plies", type=int, default=judge.two_dark.MAX_PLY)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--use-ema", action="store_true")
  parser.add_argument("--stochastic", action="store_true")
  parser.add_argument("--output", required=True)
  args = parser.parse_args(argv)
  if args.games < 1:
    parser.error("--games must be positive")
  if args.max_plies < 1:
    parser.error("--max-plies must be positive")
  device = torch.device(args.device)
  torch.cuda.set_device(device)
  model, checkpoint, model_key = load_move_model(
    args.checkpoint, device, ruleset=judge.two_dark.RULESET, use_ema=args.use_ema
  )
  teacher = HiddenMacV7Teacher()
  data = prepare_layouts(args.layout_library, args.games, args.seed)
  first = (np.arange(args.games, dtype=np.uint8) + np.uint8(args.seed % 2)) % 2
  history_limit = int(checkpoint["config"]["history_limit"])
  cases = []
  for name, left, right, seed in (
    ("model_vs_heuristic", model, teacher, 1),
    ("heuristic_vs_model", teacher, model, 2),
  ):
    result = _play_teacher(
      left,
      right,
      data,
      first,
      history_limit,
      device,
      args.max_plies,
      args.stochastic,
      args.seed + seed,
    )
    current_score = result["left_score"] if left is model else result["right_score"]
    cases.append({"name": name, "current_score": current_score, **result})
  output = {
    "checkpoint": str(args.checkpoint),
    "checkpoint_update": int(checkpoint["update"]),
    "model_key": model_key,
    "games_per_case": args.games,
    "layout_library": str(args.layout_library),
    "seed": args.seed,
    "policy_mode": "stochastic" if args.stochastic else "greedy",
    "cases": cases,
  }
  text = json.dumps(output, ensure_ascii=False, indent=2)
  print(text)
  Path(args.output).write_text(text + "\n", encoding="utf-8")


def main(argv=None):
  """默认执行评估，play 子命令生成单局棋谱。"""
  import sys

  argv = list(sys.argv[1:] if argv is None else argv)
  ruleset, argv = judge.split_ruleset_args(argv)
  if ruleset == judge.two_dark.RULESET:
    return evaluate_two(argv)
  if argv and argv[0] == "play":
    play_main(argv[1:])
  else:
    evaluate_main(argv[1:] if argv and argv[0] == "evaluate" else argv)


if __name__ == "__main__":
  main()
