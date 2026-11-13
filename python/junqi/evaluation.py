"""Paired match evaluation of checkpoints and observation-only policies."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import KINDS, LAYOUT_SIZE, NO_ACTION, RULESET, SEATS, Batch, judge
from .heuristics import HEURISTICS, choose_heuristic


@dataclass(frozen=True)
class HeuristicPolicy:
    name: str
    history_length: int = 8

    def __call__(self, observation, ids, offsets, rng):
        return choose_heuristic(self.name, observation, ids, offsets, rng)


class CheckpointPolicy:
    def __init__(self, path, device, greedy):
        import torch

        from .policy import PolicyValueNet

        self.name = str(path)
        self.device = torch.device(device)
        self.greedy = greedy
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = PolicyValueNet(**checkpoint["model_config"]).to(self.device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.model.requires_grad_(False)
        self.generator = None if greedy else torch.Generator(device=self.device)
        self.history_length = self.model.history_length
        if checkpoint.get("history_limit", self.history_length) != self.history_length:
            raise ValueError(f"inconsistent checkpoint history length: {path}")
        if checkpoint.get("ruleset", RULESET) != RULESET:
            raise ValueError(f"checkpoint ruleset does not match {RULESET!r}: {path}")

    def __call__(self, observation, ids, offsets, rng):
        import torch

        from .policy import pad_legal, tensor_observation

        history = observation["history"]
        available = history.shape[1]
        if available != self.history_length:
            observation = dict(observation)
            if available > self.history_length:
                # Preserve the engine's unpadded event count when cropping.
                observation["history"] = history[:, available - self.history_length:]
                global_features = observation["global"].copy()
                global_features[:, 10] = np.minimum(global_features[:, 10], self.history_length)
                observation["global"] = global_features
            else:
                observation["history"] = np.pad(
                    history, ((0, 0), (self.history_length - available, 0), (0, 0)),
                    constant_values=-1,
                )
        with torch.inference_mode():
            legal = torch.as_tensor(pad_legal(ids, offsets), device=self.device)
            logits, _ = self.model(tensor_observation(observation, self.device), legal)
            if not self.greedy:
                generator = self.generator.manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
                logits = logits - torch.empty_like(logits).exponential_(generator=generator).log_()
            return legal.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1).cpu().numpy()


def make_policy(spec, device="cpu", greedy=False):
    if spec in HEURISTICS:
        return HeuristicPolicy(spec)
    return CheckpointPolicy(spec, device, greedy)


def _select_rows(observation, ids, offsets, rows):
    starts = offsets[rows]
    counts = offsets[rows + 1] - starts
    selected_offsets = np.concatenate(([0], np.cumsum(counts)))
    indices = (np.arange(selected_offsets[-1]) +
               np.repeat(starts - selected_offsets[:-1], counts))
    return {key: value[rows] for key, value in observation.items()}, ids[indices], selected_offsets


def _play_leg(candidate, opponent, layouts, candidate_side, rng):
    batch = Batch(len(layouts))
    judge.reset_layouts(batch, layouts)
    first = np.arange(len(layouts)) % SEATS
    history = max(candidate.history_length, opponent.history_length)
    while True:
        observation = batch.observe(history_limit=history, canonical=True)
        active = observation["global"][:, 4] == 0
        if not active.any():
            result = batch.observe(history_limit=0)["global"]
            winner = result[:, 5]
            outcomes = np.where(winner < 0, 0, np.where(winner == candidate_side, 1, -1))
            return outcomes, result[:, 2]

        ids, offsets = batch.legal_actions(canonical=True)
        # Canonical first-seat IDs are (absolute first - absolute actor) % 4.
        actor_side = (first - observation["global"][:, 11]) % 2
        candidate_rows = actor_side == candidate_side
        actions = np.full(len(layouts), NO_ACTION, dtype=np.int32)
        for policy, mask in ((candidate, candidate_rows), (opponent, ~candidate_rows)):
            rows = np.flatnonzero(active & mask)
            if rows.size:
                obs_subset, ids_subset, offsets_subset = _select_rows(
                    observation, ids, offsets, rows
                )
                actions[rows] = policy(obs_subset, ids_subset, offsets_subset, rng)
        batch.step(actions, canonical=True)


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


def _paired_layouts(layouts, candidate_setup, opponent_setup, setup_rng):
    """Return the two legs, keeping each custom setup with the policy that drew it."""
    if candidate_setup is None and opponent_setup is None:
        return layouts, layouts
    first_leg = np.array(layouts, dtype=np.uint8, copy=True)
    count = len(first_leg)
    for side, setup in enumerate((candidate_setup, opponent_setup)):
        if setup is None:
            continue
        sampled = np.asarray(setup.sample(setup_rng, count * 2))
        if sampled.shape != (count * 2, LAYOUT_SIZE) or sampled.dtype.kind not in "iu":
            raise ValueError("setup policy must return one integer layout per seat")
        if np.any((sampled < 0) | (sampled >= KINDS)):
            raise ValueError("setup policy returned a piece outside the ruleset")
        first_leg[:, side::2] = sampled.reshape(count, 2, LAYOUT_SIZE)
    return first_leg, np.roll(first_leg, 1, axis=1)


def _latest_snapshots(directory, count):
    snapshots = []
    for path in directory.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isascii() and suffix.isdecimal() and path.is_file():
            snapshots.append((int(suffix), path))
    return [path for _, path in sorted(snapshots)[-count:]]


def evaluate(candidate, opponent, *, pairs, batch_size, seed,
             candidate_setup=None, opponent_setup=None):
    """Swap sides and keep the absolute first seat fixed within each pair."""
    if pairs < 1 or batch_size < 1:
        raise ValueError("pairs and batch-size must be positive")
    start = perf_counter()
    layouts_rng, even_rng, odd_rng, interval_rng, setup_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
    ]
    layouts_seeds = layouts_rng.integers(np.iinfo(np.int64).max, size=pairs)
    outcomes = np.empty((pairs, 2), dtype=np.int8)
    lengths = np.empty((pairs, 2), dtype=np.int32)
    for begin in range(0, pairs, batch_size):
        stop = min(pairs, begin + batch_size)
        layouts = [judge.random_layouts(int(value)) for value in layouts_seeds[begin:stop]]
        legs = _paired_layouts(layouts, candidate_setup, opponent_setup, setup_rng)
        for side, (leg, rng) in enumerate(zip(legs, (even_rng, odd_rng))):
            outcomes[begin:stop, side], lengths[begin:stop, side] = _play_leg(
                candidate, opponent, leg, side, rng
            )

    pair_scores = (outcomes.mean(axis=1) + 1) / 2
    confidence = None
    if pairs > 1:
        resampled = np.empty(4_000)
        for start_index in range(0, len(resampled), 128):
            length = min(128, len(resampled) - start_index)
            indices = interval_rng.integers(pairs, size=(length, pairs))
            resampled[start_index:start_index + length] = pair_scores[indices].mean(axis=1)
        confidence = np.quantile(resampled, (0.025, 0.975)).tolist()

    return {
        "candidate": candidate.name,
        "opponent": opponent.name,
        "ruleset": RULESET,
        "deployment": "paired_policy_setups" if candidate_setup is not None or
        opponent_setup is not None else "engine_random",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="checkpoint path or named heuristic")
    parser.add_argument("--opponent", action="append", default=[],
                        help="checkpoint path or named heuristic (repeat for several)")
    parser.add_argument("--opponent-dir", type=Path,
                        help="also evaluate the last immutable checkpoint_*.pt snapshots in this directory")
    parser.add_argument("--opponent-count", type=int, default=3)
    parser.add_argument("--candidate-setup", type=Path, help="setup policy for the candidate team")
    parser.add_argument("--opponent-setup", type=Path, help="setup policy for each opponent team")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=420142)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--greedy", action="store_true", help="use argmax for checkpoints")
    parser.add_argument("--output", type=Path, help="write JSON results")
    args = parser.parse_args()

    opponents = args.opponent.copy()
    if args.opponent_dir:
        if args.opponent_count < 1:
            parser.error("--opponent-count must be positive")
        snapshots = _latest_snapshots(args.opponent_dir, args.opponent_count)
        if not snapshots:
            parser.error(f"no immutable checkpoints in {args.opponent_dir}")
        opponents.extend(str(path) for path in snapshots)
    if not opponents:
        parser.error("supply --opponent or --opponent-dir")
    candidate_setup = opponent_setup = None
    if args.candidate_setup or args.opponent_setup:
        from .setup_policy import SetupPolicy

        if args.candidate_setup:
            candidate_setup = SetupPolicy.load(args.candidate_setup)
        if args.opponent_setup:
            opponent_setup = SetupPolicy.load(args.opponent_setup)
    candidate = make_policy(args.candidate, args.device, args.greedy)
    results = []
    for spec in dict.fromkeys(opponents):
        opponent = make_policy(spec, args.device, args.greedy)
        result = evaluate(candidate, opponent, pairs=args.pairs,
                          batch_size=args.batch_size, seed=args.seed,
                          candidate_setup=candidate_setup, opponent_setup=opponent_setup)
        if args.candidate_setup or args.opponent_setup:
            result["candidate_setup"] = str(args.candidate_setup) if args.candidate_setup else None
            result["opponent_setup"] = str(args.opponent_setup) if args.opponent_setup else None
        result["checkpoint_sampling"] = "argmax" if args.greedy else "categorical"
        results.append(result)
        print(json.dumps(result), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
