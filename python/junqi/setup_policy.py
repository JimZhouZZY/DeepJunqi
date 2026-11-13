"""Masked deployment policy trained with terminal team returns."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import KINDS, LAYOUT_SIZE, RULESET, SEATS, Kind, board, deployment_mask, judge

FORMAT = "junqi-setup-v1"


def load_setup_policy(path, device="cpu"):
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("format") == FORMAT:
            return SetupPolicy.from_data(data)
        from .human_layouts import HumanLayoutPolicy

        return HumanLayoutPolicy.from_data(data)
    from .ataraxos_setup import AtaraxosSetupPolicy

    return AtaraxosSetupPolicy.load(path, device=device)


@lru_cache(maxsize=1)
def _geometry():
    # Deployment slots are rotation-invariant and stay in seat-local order.
    cells = board()["deployment_cells"][0].astype(np.int64)
    rows, cols = np.divmod(cells, 5)
    slots = {int(cell): i for i, cell in enumerate(cells)}
    mirror = np.array([slots[5 * r + 4 - c] for r, c in zip(rows, cols)])
    return rows, cols, mirror


@lru_cache(maxsize=1)
def _choices():
    masks = np.arange(1 << KINDS)[:, None]
    return (masks & (1 << np.arange(KINDS))) != 0


def _probabilities(logits, choices):
    legal = np.where(choices, logits, -np.inf)
    weights = np.exp(legal - legal.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


class SetupPolicy:
    """Independent masked logits at each slot, with a random left/right reflection.

    The mask conditions each draw on the complete prefix and guarantees that the
    remainder can be filled. The same seat-local policy is used at all four seats.
    """

    def __init__(self, logits):
        logits = np.array(logits, dtype=np.float64, copy=True)
        if logits.shape != (LAYOUT_SIZE, KINDS) or not np.isfinite(logits).all():
            raise ValueError("expected finite [25, 12] deployment logits")
        self.logits = logits

    @classmethod
    def prior(cls):
        """A soft defensive prior, symmetrized by the sampler."""
        row, col, _ = _geometry()
        rear = row >= 4
        flank = col == 4
        front = row == 0
        hq = (row == 5) & ((col == 1) | (col == 3))
        logits = np.zeros((LAYOUT_SIZE, KINDS))
        logits[:, Kind.FLAG] = np.where(col == 3, 4.0, -4.0)
        # Guard the flag with mines. The unused headquarters can hold a mine
        # or a small piece, leaving mobile higher ranks outside it.
        logits[:, Kind.MINE] = np.where(rear & (col >= 2), 1.25, -0.4)
        logits[:, Kind.MINE] += np.where((row == 5) & flank, 1.0, 0.0)
        logits[:, Kind.MINE] -= np.where((row == 5) & (col == 3), 5.0, 0.0)
        logits[:, Kind.MINE] -= np.where(row == 4, 0.55, 0.0)
        logits[:, :Kind.MINE] -= 3.0 * hq[:, None]
        logits[:, Kind.PLATOON] += 2.0 * hq
        logits[:, Kind.COMPANY] += 1.6 * hq
        logits[:, Kind.BOMB] = np.where((row >= 1) & (row <= 3), 0.8, -1.0)
        logits[:, Kind.BOMB] -= 2.0 * hq
        logits[:, Kind.ENGINEER] += np.where((row >= 1) & (row <= 3), 0.6, -0.6)
        logits[:, Kind.MARSHAL] += np.where(front, 1.5, np.where(rear, -1.5, 0.2))
        logits[:, Kind.ARMY] += np.where(front | (row == 1), 0.8, -0.4)
        return cls(logits)

    def _draw(self, rng, count):
        if count < 0:
            raise ValueError("layout count must be nonnegative")
        draws = np.empty((count, LAYOUT_SIZE), dtype=np.uint8)
        masks = np.empty((count, LAYOUT_SIZE), dtype=np.uint16)
        _, _, mirror = _geometry()
        lookup = _choices()
        # A Gumbel-max draw avoids rescanning a normalizing denominator.
        noise = rng.gumbel(size=(count, LAYOUT_SIZE, KINDS))
        for i in range(count):
            prefix = []
            for slot in range(LAYOUT_SIZE):
                mask = deployment_mask(0, prefix)
                kind = int(np.where(lookup[mask], self.logits[slot] + noise[i, slot],
                                    -np.inf).argmax())
                masks[i, slot] = mask
                draws[i, slot] = kind
                prefix.append(kind)
        reflected = rng.integers(2, size=count, dtype=np.uint8).astype(bool)
        layouts = draws.copy()
        layouts[reflected] = draws[reflected][:, mirror]
        return layouts, draws, masks

    def sample(self, rng, count=None):
        """Sample one seat-local layout or an array of shape [count, 25]."""
        layouts, _, _ = self._draw(rng, 1 if count is None else count)
        return layouts[0] if count is None else layouts

    def sample_layouts(self, rng, count):
        """Sample one independent deployment per seat in each game."""
        return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({
            "format": FORMAT, "ruleset": RULESET, "logits": self.logits.tolist(),
        }, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        return cls.from_data(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_data(cls, data):
        if (not isinstance(data, dict) or data.get("format") != FORMAT
                or data.get("ruleset") != RULESET):
            raise ValueError("incompatible deployment policy format or ruleset")
        return cls(data.get("logits"))


def _reinforce_step(policy, sampled, masks, scores, lr, initial):
    # Each pair outcome belongs to the team, so both sampled layouts receive
    # the same advantage. Compute the gradient under the exact sampled masks.
    advantages = (scores - scores.mean()) / max(scores.std(), 0.1)
    weights = np.repeat(advantages, 2)[:, None, None]
    probabilities = _probabilities(policy.logits, _choices()[masks])
    indicators = np.eye(KINDS)[sampled]
    gradient = ((indicators - probabilities) * weights).mean(axis=0)
    # Keep exploration when a small outcome sample moves a probability sharply.
    policy.logits += lr * (gradient - 0.015 * (policy.logits - initial))


def _sample_games(candidate, opponent, policy, pairs, batch_size, rng):
    from .evaluation import _play_leg

    sampled_layouts, sampled_kinds, masks = policy._draw(rng, pairs * 2)
    sampled_layouts = sampled_layouts.reshape(pairs, 2, LAYOUT_SIZE)
    seeds = rng.integers(np.iinfo(np.int64).max, size=pairs)
    outcomes = np.empty((pairs, 2), dtype=np.int8)
    plies = 0
    for begin in range(0, pairs, batch_size):
        end = min(pairs, begin + batch_size)
        layouts = np.asarray([judge.random_layouts(int(seed)) for seed in seeds[begin:end]])
        layouts[:, ::2] = sampled_layouts[begin:end]
        for side in range(2):
            leg = np.roll(layouts, side, axis=1)
            outcomes[begin:end, side], lengths = _play_leg(candidate, opponent, leg, side, rng)
            plies += int(lengths.sum())
    return sampled_kinds, masks, outcomes, plies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", help="frozen move policy checkpoint (or named heuristic)")
    parser.add_argument("--opponent", default="strategic")
    parser.add_argument("--initial", type=Path, help="existing setup policy to continue")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--lr", type=float, default=2.0)
    args = parser.parse_args()
    if args.iterations < 0 or args.pairs < 1 or args.batch_size < 1 or not 0 < args.lr < np.inf:
        parser.error("require nonnegative iterations, positive batch and pairs, and finite positive lr")
    if args.iterations and not args.checkpoint:
        parser.error("--checkpoint is required when training")
    policy = SetupPolicy.load(args.initial) if args.initial else SetupPolicy.prior()
    initial = policy.logits.copy()
    policy.save(args.output)
    if not args.iterations:
        return

    from .evaluation import make_policy

    candidate = make_policy(args.checkpoint, device=args.device)
    opponent = make_policy(args.opponent, device=args.device)
    rng = np.random.default_rng(args.seed)
    for iteration in range(1, args.iterations + 1):
        start = perf_counter()
        sampled, masks, outcomes, plies = _sample_games(
            candidate, opponent, policy, args.pairs, args.batch_size, rng,
        )
        score = (outcomes.mean(axis=1) + 1) / 2
        _reinforce_step(policy, sampled, masks, score, args.lr, initial)
        policy.save(args.output)
        print(json.dumps({
            "iteration": iteration, "wins": int((outcomes > 0).sum()),
            "draws": int((outcomes == 0).sum()), "losses": int((outcomes < 0).sum()),
            "score": float(score.mean()), "plies": plies, "seconds": perf_counter() - start,
        }), flush=True)


if __name__ == "__main__":
    main()
