"""Check complete CUDA Junqi games against the native CPU judge, move by move."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch

from junqi import NO_ACTION, RULESET, SEATS, judge, transform_action


HISTORY_RING = 64
OBSERVATION_DTYPES = {
    "cells": torch.int16,
    "history": torch.int16,
    "global": torch.int32,
    "piece_support": torch.int32,
}


@dataclass(frozen=True)
class GameCase:
    name: str
    layouts: list | np.ndarray
    first: int
    absolute_actions: tuple[int, ...] = ()


def load_cases(args, rng):
    cases = []
    if args.scenarios is not None:
        records = json.loads(args.scenarios.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            records = [records]
        for index, record in enumerate(records):
            if record["ruleset"] != RULESET:
                raise ValueError(f"scenario {index} has a different ruleset")
            cases.append(GameCase(record.get("metadata", {}).get("id", f"scenario-{index}"),
                                  record["layouts"], record["first"], tuple(record["actions"])))
    scenario_count = len(cases)
    for index in range(args.games):
        seed = int(rng.integers(2**63, dtype=np.int64))
        cases.append(GameCase(f"random-{index}-seed-{seed}", judge.random_layouts(seed), index % SEATS))
    if not cases:
        raise ValueError("provide at least one random game or curated scenario")
    return cases, scenario_count


def compare_tensor(label, actual, expected, dtype, device, tick, cases, games):
    if not isinstance(actual, torch.Tensor) or actual.dtype != dtype or actual.device != device:
        raise AssertionError(f"tick {tick} {label}: expected a {dtype} tensor on {device}, "
                             f"got dtype={getattr(actual, 'dtype', None)} device={getattr(actual, 'device', None)}")
    if tuple(actual.shape) != expected.shape:
        raise AssertionError(f"tick {tick} {label}: actual shape {tuple(actual.shape)}, expected {expected.shape}")
    host = actual.detach().cpu().numpy()
    different = host != expected
    if different.any():
        index = tuple(map(int, np.unravel_index(different.argmax(), different.shape)))
        game = index[0]
        raise AssertionError(f"tick {tick}, game {game} {cases[game].name} at ply {games[game].ply}, "
                             f"{label}{index[1:]}: CUDA {host[index]}, CPU {expected[index]}")


def compare_position(device_batch, cases, games, tick, history_limit, legal_width, device):
    rows = [game.legal_actions(canonical=True) for game in games]
    counts = np.array([len(row) for row in rows], dtype=np.int32)
    legal = np.full((len(games), legal_width), NO_ACTION, dtype=np.int32)
    for index, row in enumerate(rows):
        if len(row) > legal_width:
            raise AssertionError(f"tick {tick}, {cases[index].name}: CPU has {len(row)} legal actions "
                                 f"but the CUDA buffer width is {legal_width}")
        legal[index, :len(row)] = row

    latest_events = None
    for viewer in (None, *range(SEATS)):
        if viewer is None:
            cpu_views = [game.observe(history_limit=history_limit, canonical=True) for game in games]
            view_label = "acting seat"
        else:
            cpu_views = [judge.observe_for(game, viewer, history_limit=history_limit, canonical=True)
                         for game in games]
            view_label = f"fixed seat {viewer}"
        observation, actual_legal, actual_counts = device_batch.read(viewer=viewer)
        check_backend(device_batch, f"tick {tick}, {view_label} read")
        compare_tensor(f"{view_label} legal_counts", actual_counts, counts, torch.int32,
                       device, tick, cases, games)
        compare_tensor(f"{view_label} legal_ids", actual_legal, legal, torch.int32,
                       device, tick, cases, games)
        for key, dtype in OBSERVATION_DTYPES.items():
            expected = np.stack([view[key] for view in cpu_views])
            compare_tensor(f"{view_label} {key}", observation[key], expected, dtype, device, tick, cases, games)
            if viewer is None and key == "history" and history_limit:
                latest_events = expected[:, -1]
    return rows, latest_events


def check_backend(device_batch, label):
    try:
        result = device_batch.check()
    except RuntimeError as error:
        raise AssertionError(f"{label}: {error}") from error
    if result is not None and int(result) != 0:
        raise AssertionError(f"{label}: CUDA reported sticky error {result}")


def initialize_cases(args, device, batch_type, cases):
    games = [judge.game_from_layouts(case.layouts, first=case.first) for case in cases]
    layouts = np.array([case.layouts for case in cases], dtype=np.uint8)
    first = np.array([case.first for case in cases], dtype=np.int32)
    device_batch = batch_type(layouts, first=first, history_limit=args.history_limit,
                              legal_width=args.legal_width, device=device, library=args.library)
    check_backend(device_batch, "initialization")
    return device_batch, games


def check_opening_visibility(args, device, batch_type):
    a, b = judge.random_layouts(123), judge.random_layouts(456)
    b[0] = a[0]
    if np.array_equal(a[1], b[1]):
        raise AssertionError("the counterfactual opening must change an opponent layout")
    cases = [GameCase("original-hidden-layout", a, 0), GameCase("changed-hidden-layout", b, 0)]
    device_batch, games = initialize_cases(args, device, batch_type, cases)
    compare_position(device_batch, cases, games, 0, args.history_limit, args.legal_width, device)
    obs, legal, counts = device_batch.read(viewer=0)
    check_backend(device_batch, "counterfactual opening seat 0")
    for key, value in {**obs, "legal_ids": legal, "legal_counts": counts}.items():
        if not torch.equal(value[0], value[1]):
            raise AssertionError(f"opponent layout leaked into seat 0's {key}")
    obs, _, _ = device_batch.read(viewer=1)
    check_backend(device_batch, "counterfactual opening seat 1")
    if torch.equal(obs["cells"][0, :, 2], obs["cells"][1, :, 2]):
        raise AssertionError("changing seat 1's own layout must be visible to seat 1")


def run_parity(args, device, batch_type):
    rng = np.random.default_rng(args.seed)
    cases, scenario_count = load_cases(args, rng)
    began = time.perf_counter()
    check_opening_visibility(args, device, batch_type)
    device_batch, games = initialize_cases(args, device, batch_type, cases)
    moves = curated_moves = mixed_terminal_ticks = max_legal_actions = 0
    acted = np.zeros(len(games), dtype=bool)
    outcomes = np.zeros(4, dtype=np.int64)
    flags_revealed = seats_eliminated = 0
    for tick in range(args.max_ticks + 1):
        legal, latest_events = compare_position(
            device_batch, cases, games, tick, args.history_limit, args.legal_width, device
        )
        if latest_events is not None:
            events = latest_events[acted]
            outcomes += np.bincount(events[:, 3], minlength=len(outcomes))
            flags_revealed += int(np.count_nonzero(events[:, 4:8] >= 0))
            seats_eliminated += sum(int(event).bit_count() for event in events[:, 8])
        max_legal_actions = max(max_legal_actions, max(map(len, legal)))
        remaining = sum(not game.done for game in games)
        if not remaining:
            break
        if tick == args.max_ticks:
            active = ", ".join(f"{case.name} (ply {game.ply})" for case, game in zip(cases, games)
                               if not game.done)
            raise RuntimeError(f"{remaining} games still active after {tick} ticks: {active}")
        mixed_terminal_ticks += remaining != len(games)
        actions = np.full(len(games), NO_ACTION, dtype=np.int32)
        for index, (case, game, legal_actions) in enumerate(zip(cases, games, legal, strict=True)):
            if game.ply < len(case.absolute_actions):
                action = transform_action(case.absolute_actions[game.ply], -game.turn)
                if action not in legal_actions:
                    raise AssertionError(f"{case.name}: recorded action at ply {game.ply} is illegal in the CPU judge")
                curated_moves += 1
            elif game.done:
                continue
            else:
                action = int(rng.choice(legal_actions))
            actions[index] = action
            game.step(action, canonical=True)
            moves += 1
        device_batch.step(torch.as_tensor(actions, device=device))
        check_backend(device_batch, f"tick {tick} step")
        acted = actions != NO_ACTION

    # Re-read every seat after sending a no-op to all already-finished games.
    device_batch.step(torch.full((len(games),), NO_ACTION, device=device, dtype=torch.int32))
    check_backend(device_batch, "terminal no-op")
    compare_position(device_batch, cases, games, tick + 1, args.history_limit, args.legal_width, device)
    if curated_moves != sum(len(case.absolute_actions) for case in cases):
        raise AssertionError("a curated record did not replay through its final recorded move")
    if args.history_limit and outcomes.sum() != moves:
        raise AssertionError("history coverage did not account for every move")
    position_checks = len(games) * (tick + 2)
    return {
        "device": str(device),
        "seed": args.seed,
        "games": len(games),
        "curated_games": scenario_count,
        "random_only_games": args.games,
        "plies": moves,
        "recorded_plies": curated_moves,
        "completed_games": sum(game.done for game in games),
        "draws": sum(game.winner < 0 for game in games),
        "games_past_history_ring": sum(game.ply > HISTORY_RING for game in games),
        "plies_after_history_ring_filled": sum(max(0, game.ply - HISTORY_RING) for game in games),
        "max_game_plies": max(game.ply for game in games),
        "mixed_terminal_ticks": mixed_terminal_ticks,
        "position_checks": position_checks,
        "observation_checks": (SEATS + 1) * position_checks,
        "hidden_information_pairs": 1,
        "move_outcomes": dict(zip(("quiet", "attacker_wins", "defender_wins", "both_removed"),
                                  outcomes.tolist())) if args.history_limit else None,
        "flags_revealed": flags_revealed if args.history_limit else None,
        "seats_eliminated": seats_eliminated if args.history_limit else None,
        "max_legal_actions": max_legal_actions,
        "history_limit": args.history_limit,
        "legal_width": args.legal_width,
        "verification_wall_seconds": time.perf_counter() - began,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True, help="compiled CUDA rollout shared library")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--games", type=int, default=16, help="number of seeded random games")
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--history-limit", type=int, default=HISTORY_RING)
    parser.add_argument("--legal-width", type=int, default=512)
    parser.add_argument("--max-ticks", type=int, default=8_000)
    parser.add_argument("--scenarios", type=Path, help="optional referee replay JSON file")
    args = parser.parse_args()
    if min(args.games, args.seed, args.history_limit) < 0 or args.history_limit > HISTORY_RING:
        parser.error(f"games and seed must be nonnegative and history-limit in [0, {HISTORY_RING}]")
    if args.max_ticks < 1 or args.legal_width < 1:
        parser.error("max-ticks and legal-width must be positive")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("verification requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    from junqi.cuda_rollout import CudaBatch

    print(json.dumps(run_parity(args, device, CudaBatch), indent=2))


if __name__ == "__main__":
    main()
