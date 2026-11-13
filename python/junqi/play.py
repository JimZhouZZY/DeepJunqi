"""Play one complete four-dark game between two policies and save its judge record."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import judge
from .evaluation import make_policy


def play_game(north_south, east_west, *, layout_seed, move_seed, first=0,
              north_south_setup=None, east_west_setup=None):
    """Run each policy on only its acting seat's canonical view."""
    layout_rng = np.random.default_rng(layout_seed)
    move_rngs = [np.random.default_rng(child) for child in
                 np.random.SeedSequence(move_seed).spawn(2)]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--north-south", required=True, help="checkpoint or named policy")
    parser.add_argument("--east-west", default="random", help="checkpoint or named policy")
    parser.add_argument("--north-south-setup", type=Path)
    parser.add_argument("--east-west-setup", type=Path)
    sides = ("north_south", "east_west")
    for side in sides:
        option = side.replace("_", "-")
        parser.add_argument(f"--{option}-temperature", type=float, default=1.0,
                            help="checkpoint sampling temperature (0 chooses the top move)")
        parser.add_argument(f"--{option}-reversal-penalty", type=float, default=0.0,
                            help="subtract this score for reversing the seat's last quiet move")
        parser.add_argument(f"--{option}-take-last-flag", action="store_true",
                            help="capture a revealed final enemy flag when legally reachable")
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
        inference = [{key: getattr(args, f"{side}_{key}") for key in
                      ("temperature", "reversal_penalty", "take_last_flag")} for side in sides]
        policies = [make_policy(name, args.device, **options)
                    for name, options in zip(names, inference)]
        winner, record = play_game(
            *policies, layout_seed=args.layout_seed, move_seed=args.move_seed, first=args.first,
            north_south_setup=load_setup(args.north_south_setup),
            east_west_setup=load_setup(args.east_west_setup),
        )
        record["metadata"] = {
            "title": "四暗军棋实战", "teams": [Path(name).name for name in names],
            "provenance": {
                "policies": names, "layout_seed": args.layout_seed, "move_seed": args.move_seed,
                "setups": [str(path) if path else None for path in
                           (args.north_south_setup, args.east_west_setup)],
                "inference": inference,
            },
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps({"winner": winner, "plies": len(record["actions"]), "record": str(args.output)}))


if __name__ == "__main__":
    main()
