"""执行单局或批量策略对弈，并生成可确定性重放的裁判棋谱。"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import NO_ACTION, SEATS, Batch, judge
from .inference import make_policy, quiet_reversal_mask
from .utils import select_rows


def play_game(
  north_south,
  east_west,
  *,
  layout_seed,
  move_seed,
  first=0,
  north_south_setup=None,
  east_west_setup=None,
):
  """Run each policy on only its acting seat's canonical view."""
  layout_rng = np.random.default_rng(layout_seed)
  move_rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(move_seed).spawn(2)]
  layouts = judge.random_layouts(layout_seed)
  for side, setup in enumerate((north_south_setup, east_west_setup)):
    if setup is not None:
      layouts[side::2] = setup.sample(layout_rng, 2)
  game = judge.game_from_layouts(layouts, first=first)
  teams = (north_south, east_west)
  while not game.done:
    side = game.turn % 2
    policy = teams[side]
    view = game.observe(history_limit=policy.history_length, canonical=True)
    batched_view = {key: value[None] for key, value in view.items()}
    legal = game.legal_actions(canonical=True)
    actions = policy(batched_view, legal, np.array([0, len(legal)]), move_rngs[side])
    game.step(int(actions[0]), canonical=True)
  record = judge.record(game)
  record["layouts"] = record["layouts"].tolist()
  record["actions"] = record["actions"].tolist()
  return game.winner, record


def play_leg(
  candidate, opponent, layouts, candidate_side, rng, *, diagnostics=None, max_quiet=None
):
  batch = Batch(len(layouts))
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
        diagnostics.quiet_limit_draws += int(np.count_nonzero((winner < 0) & (result[:, 3] == 70)))
      return outcomes, result[:, 2]

    ids, offsets = batch.legal_actions(canonical=True)
    # Canonical first-seat IDs are (absolute first - absolute actor) % 4.
    # canonical 首席编号是绝对首席减去当前席位，据此恢复绝对队伍。
    actor_side = (first - observation["global"][:, 11]) % 2
    candidate_rows = actor_side == candidate_side
    actions = np.full(len(layouts), NO_ACTION, dtype=np.int32)
    for policy, mask in ((candidate, candidate_rows), (opponent, ~candidate_rows)):
      rows = np.flatnonzero(active & mask)
      if rows.size:
        obs_subset, ids_subset, offsets_subset = select_rows(observation, ids, offsets, rows)
        actions[rows] = policy(obs_subset, ids_subset, offsets_subset, rng)
    # 诊断单独补足公开历史，不改变策略实际收到的观测。
    if diagnostics is not None:
      rows = np.flatnonzero(candidate_rows & (actions >= 0))
      if rows.size:
        # Keep the policy's history exactly as requested. A separate
        # public view can supply up to four plies for legacy models.
        diagnostic_view = (
          observation if history >= SEATS else batch.observe(history_limit=SEATS, canonical=True)
        )
        reversal_view = {key: diagnostic_view[key][rows] for key in ("cells", "history")}
        diagnostics.candidate_moves += len(rows)
        diagnostics.candidate_quiet_reversals += int(
          np.count_nonzero(quiet_reversal_mask(reversal_view, actions[rows, None]))
        )
    batch.step(actions, canonical=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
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
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()

  def load_setup(path):
    if path is None:
      return None
    from .setup_policy import load_setup_policy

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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
      json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
  except (ValueError, OSError) as error:
    parser.error(str(error))
  print(json.dumps({"winner": winner, "plies": len(record["actions"]), "record": str(args.output)}))


if __name__ == "__main__":
  main()
