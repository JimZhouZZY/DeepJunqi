"""Paired match evaluation of checkpoints and observation-only policies."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from . import CELLS, KINDS, LAYOUT_SIZE, NO_ACTION, RULESET, SEATS, Batch, Kind, Outcome, judge
from .heuristics import HEURISTICS, choose_heuristic


_QUIET_LIMIT = 70  # four-dark-v1


@dataclass(frozen=True)
class HeuristicPolicy:
    name: str
    history_length: int = 8

    def __call__(self, observation, ids, offsets, rng):
        return choose_heuristic(self.name, observation, ids, offsets, rng)


def _quiet_reversal_mask(observation, legal):
    history = observation["history"]
    indices = np.arange(history.shape[1])
    if not len(indices):
        return np.zeros(legal.shape, dtype=bool)
    last_own = np.where(history[:, :, 0] == 0, indices, -1).max(axis=1)
    rows = np.arange(len(legal))
    previous = history[rows, last_own]
    quiet = (history[:, :, 3] == Outcome.QUIET) & (history[:, :, 8] == 0)
    quiet &= (history[:, :, 4:8] == -1).all(axis=2)
    uninterrupted = ((indices < last_own[:, None]) | quiet).all(axis=1)
    reverse = previous[:, 2].astype(np.int32) * CELLS + previous[:, 1]
    empty = observation["cells"][rows, previous[:, 1], 1] == -1
    return (legal == reverse[:, None]) & (legal >= 0) & (
        (last_own >= 0) & uninterrupted & empty
    )[:, None]


def _last_flag_mask(observation, legal):
    cells = observation["cells"][np.arange(len(legal))[:, None], legal % CELLS]
    one_enemy_left = observation["global"][:, 7:10:2].sum(axis=1) == 1
    enemy = (cells[:, :, 1] == 1) | (cells[:, :, 1] == 3)
    return ((legal >= 0) & enemy &
            (cells[:, :, 3] == Kind.FLAG) & one_enemy_left[:, None])


class CheckpointPolicy:
    def __init__(self, path, device, greedy=False, *, temperature=1.0,
                 reversal_penalty=0.0, take_last_flag=False):
        import torch

        from .policy import make_move_network

        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if not math.isfinite(reversal_penalty) or reversal_penalty < 0:
            raise ValueError("reversal penalty must be finite and nonnegative")
        self.name = str(path)
        self.device = torch.device(device)
        self.temperature = 0.0 if greedy else float(temperature)
        self.greedy = self.temperature == 0
        self.reversal_penalty = float(reversal_penalty)
        self.take_last_flag = take_last_flag
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.requires_piece_support = checkpoint["model_config"].get("architecture") == "ataraxos"
        self.model = make_move_network(**checkpoint["model_config"]).to(self.device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.model.requires_grad_(False)
        self.generator = None if self.greedy else torch.Generator(device=self.device)
        model_history = self.model.history_length
        self.history_length = max(model_history, SEATS) if reversal_penalty else model_history
        if checkpoint.get("history_limit", model_history) != model_history:
            raise ValueError(f"inconsistent checkpoint history length: {path}")
        if checkpoint.get("ruleset", RULESET) != RULESET:
            raise ValueError(f"checkpoint ruleset does not match {RULESET!r}: {path}")

    def _forward(self, observation, ids, offsets, *, distribution=False):
        import torch

        from .policy import pad_legal, tensor_observation

        if self.requires_piece_support and "piece_support" not in observation:
            raise RuntimeError("Ataraxos inference requires the rebuilt Junqi engine with piece_support")
        history = observation["history"]
        available = history.shape[1]
        model_history = self.model.history_length
        policy_observation = observation
        if available != model_history:
            policy_observation = dict(observation)
            if available > model_history:
                # Preserve the engine's unpadded event count when cropping.
                policy_observation["history"] = history[:, available - model_history:]
                global_features = observation["global"].copy()
                global_features[:, 10] = np.minimum(global_features[:, 10], model_history)
                policy_observation["global"] = global_features
            else:
                policy_observation["history"] = np.pad(
                    history, ((0, 0), (model_history - available, 0), (0, 0)),
                    constant_values=-1,
                )
        padded = pad_legal(ids, offsets)
        legal = torch.as_tensor(padded, device=self.device)
        inputs = tensor_observation(policy_observation, self.device)
        if distribution and self.requires_piece_support:
            logits, value = self.model(inputs, legal, return_outcome_logits=True)
        else:
            logits, value = self.model(inputs, legal)
        return padded, legal, logits, value

    def predict(self, observation, ids, offsets):
        """Return NumPy arrays for padded legal IDs, raw logits, and value.

        Accept a canonical single observation or a batch. Padded action slots
        have ID NO_ACTION. Value is a signed scalar per graph-network row or
        three raw Ataraxos logits per row in loss, draw, win order.
        """
        import torch

        if observation["cells"].ndim == 2:
            observation = {key: value[None] for key, value in observation.items()}
        with torch.inference_mode():
            padded, _, logits, value = self._forward(observation, ids, offsets, distribution=True)
            return padded, logits.cpu().numpy(), value.cpu().numpy()

    def __call__(self, observation, ids, offsets, rng):
        import torch

        with torch.inference_mode():
            padded, legal, logits, _ = self._forward(observation, ids, offsets)
            if self.reversal_penalty:
                reverse = torch.as_tensor(_quiet_reversal_mask(observation, padded), device=self.device)
                penalty = min(self.reversal_penalty, torch.finfo(logits.dtype).max)
                logits = logits - reverse * penalty
            if not self.greedy:
                generator = self.generator.manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
                noise = torch.empty_like(logits).exponential_(generator=generator).log_()
                if self.temperature <= 1:
                    logits = logits - noise * self.temperature
                else:
                    logits = logits / min(self.temperature, torch.finfo(logits.dtype).max) - noise
            if self.take_last_flag:
                finish = torch.as_tensor(_last_flag_mask(observation, padded), device=self.device)
                logits = logits.masked_fill(finish, torch.inf)
            return legal.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1).cpu().numpy()


def make_policy(spec, device="cpu", greedy=False, *, temperature=1.0,
                reversal_penalty=0.0, take_last_flag=False):
    if spec in HEURISTICS:
        if temperature != 1.0 or reversal_penalty or take_last_flag:
            raise ValueError("inference options require a checkpoint policy")
        return HeuristicPolicy(spec)
    return CheckpointPolicy(spec, device, greedy, temperature=temperature,
                            reversal_penalty=reversal_penalty, take_last_flag=take_last_flag)


def _select_rows(observation, ids, offsets, rows):
    starts = offsets[rows]
    counts = offsets[rows + 1] - starts
    selected_offsets = np.concatenate(([0], np.cumsum(counts)))
    indices = (np.arange(selected_offsets[-1]) +
               np.repeat(starts - selected_offsets[:-1], counts))
    return {key: value[rows] for key, value in observation.items()}, ids[indices], selected_offsets


@dataclass
class _Diagnostics:
    candidate_moves: int = 0
    candidate_quiet_reversals: int = 0
    quiet_limit_draws: int = 0


def _play_leg(candidate, opponent, layouts, candidate_side, rng, *,
              diagnostics=None, max_quiet=None):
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
                diagnostics.quiet_limit_draws += int(np.count_nonzero(
                    (winner < 0) & (result[:, 3] == _QUIET_LIMIT)
                ))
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
        if diagnostics is not None:
            rows = np.flatnonzero(candidate_rows & (actions >= 0))
            if rows.size:
                # Keep the policy's history exactly as requested. A separate
                # public view can supply up to four plies for legacy models.
                diagnostic_view = observation if history >= SEATS else batch.observe(
                    history_limit=SEATS, canonical=True
                )
                reversal_view = {key: diagnostic_view[key][rows] for key in ("cells", "history")}
                diagnostics.candidate_moves += len(rows)
                diagnostics.candidate_quiet_reversals += int(np.count_nonzero(
                    _quiet_reversal_mask(reversal_view, actions[rows, None])
                ))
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


def _latest_snapshots(directory, count):
    snapshots = []
    for path in directory.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isascii() and suffix.isdecimal() and path.is_file():
            snapshots.append((int(suffix), path))
    return [path for _, path in sorted(snapshots)[-count:]]


def evaluate(candidate, opponent, *, pairs, batch_size, seed,
             candidate_setup=None, opponent_setup=None, shared_setup=None, diagnostics=False):
    """Swap sides and keep the absolute first seat fixed within each pair."""
    if pairs < 1 or batch_size < 1:
        raise ValueError("pairs and batch-size must be positive")
    team_setups = candidate_setup is not None or opponent_setup is not None
    if shared_setup is not None and team_setups:
        raise ValueError("shared setup is incompatible with team setup policies")
    start = perf_counter()
    layouts_rng, even_rng, odd_rng, interval_rng, setup_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(5)
    ]
    if shared_setup is not None:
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
            outcomes[begin:stop, side], lengths[begin:stop, side] = _play_leg(
                candidate, opponent, leg, side, rng, diagnostics=report,
                max_quiet=max_quiet[begin:stop, side] if diagnostics else None,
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

    result = {
        "candidate": candidate.name,
        "opponent": opponent.name,
        "ruleset": RULESET,
        "deployment": ("paired_shared_setups" if shared_setup is not None else
                       "paired_policy_setups" if team_setups else "engine_random"),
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
        reversal_rate = report.candidate_quiet_reversals / max(report.candidate_moves, 1)
        result["diagnostics"] = {
            "candidate_moves": report.candidate_moves,
            "candidate_quiet_reversals": report.candidate_quiet_reversals,
            "candidate_quiet_reversal_rate": reversal_rate,
            "quiet_limit_draws": report.quiet_limit_draws,
            "median_max_quiet_plies": float(np.median(max_quiet)),
        }
    return result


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
    parser.add_argument("--shared-setup", type=Path,
                        help="draw all four layouts once and keep their seats fixed across both legs")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=420142)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--greedy", action="store_true", help="use argmax for checkpoints")
    parser.add_argument("--candidate-temperature", type=float,
                        help="checkpoint sampling temperature, zero for argmax; overrides --greedy")
    parser.add_argument("--candidate-reversal-penalty", type=float, default=0.0,
                        help="subtract this many logits from an immediate quiet reversal")
    parser.add_argument("--candidate-take-last-flag", action="store_true",
                        help="take a legal capture of the opposing team's final revealed flag")
    parser.add_argument("--diagnostics", action="store_true",
                        help="report candidate quiet reversals and quiet-limit draws")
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
    if args.shared_setup and (args.candidate_setup or args.opponent_setup):
        parser.error("--shared-setup is incompatible with --candidate-setup or --opponent-setup")
    candidate_setup = opponent_setup = shared_setup = None
    if args.candidate_setup or args.opponent_setup or args.shared_setup:
        from .setup_policy import load_setup_policy

        if args.candidate_setup:
            candidate_setup = load_setup_policy(args.candidate_setup, args.device)
        if args.opponent_setup:
            opponent_setup = load_setup_policy(args.opponent_setup, args.device)
        if args.shared_setup:
            shared_setup = load_setup_policy(args.shared_setup, args.device)
    try:
        candidate = make_policy(
            args.candidate, args.device, args.greedy and args.candidate_temperature is None,
            temperature=1.0 if args.candidate_temperature is None else args.candidate_temperature,
            reversal_penalty=args.candidate_reversal_penalty,
            take_last_flag=args.candidate_take_last_flag,
        )
    except ValueError as error:
        parser.error(str(error))
    results = []
    for spec in dict.fromkeys(opponents):
        opponent = make_policy(spec, args.device, args.greedy)
        result = evaluate(candidate, opponent, pairs=args.pairs,
                          batch_size=args.batch_size, seed=args.seed,
                          candidate_setup=candidate_setup, opponent_setup=opponent_setup,
                          shared_setup=shared_setup, diagnostics=args.diagnostics)
        if args.candidate_setup or args.opponent_setup:
            result["candidate_setup"] = str(args.candidate_setup) if args.candidate_setup else None
            result["opponent_setup"] = str(args.opponent_setup) if args.opponent_setup else None
        if args.shared_setup:
            result["shared_setup"] = str(args.shared_setup)
        result["checkpoint_sampling"] = "argmax" if args.greedy else "categorical"
        if isinstance(candidate, CheckpointPolicy) and (
            args.candidate_temperature is not None or args.candidate_reversal_penalty or
            args.candidate_take_last_flag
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
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
