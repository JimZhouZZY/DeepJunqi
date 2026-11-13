"""Synchronous PPO and imitation on complete four-dark games."""

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from junqi import Batch, CELLS, NO_ACTION, RULESET, SEATS, judge
from junqi.heuristics import HEURISTICS, choose_heuristic
from junqi.policy import PolicyValueNet, pad_legal, sample_actions, tensor_observation


CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class Config:
    envs: int = 64
    width: int = 48
    history_limit: int = 16
    seed: int = 0
    greedy_fraction: float = 0.5
    imitation_updates: int = 0
    teacher: str = "greedy"
    opponent: str = "greedy"
    minibatch: int = 256
    epochs: int = 2
    lr: float = 3e-4
    clip: float = 0.2
    entropy: float = 0.01
    damping: float = 0.0
    damping_updates: int = 0
    target_kl: float = 0.0
    lr_end: float = 3e-4
    lr_decay_updates: int = 0
    setup_policy: str = ""


class TimeBudgetReached(Exception):
    """The current complete-game update did not fit the requested time budget."""


class Workers:
    """Small collective operations around complete, rank-local trajectories."""

    def __init__(self, device):
        self.size = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA requested but not available")
            if self.size > 1:
                self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.device.index if self.device.index is not None else 0)

    def reduce(self, values, op, dtype=torch.float64):
        if self.size == 1:
            return list(values)
        array = torch.tensor(values, dtype=dtype, device=self.device)
        dist.all_reduce(array, op=op)
        return array.tolist()

    def gather(self, value):
        if self.size == 1:
            return [value]
        output = [None] * self.size if self.rank == 0 else None
        dist.gather_object(value, output, dst=0)
        return output

    def initialize(self):
        if self.size > 1:
            dist.init_process_group(backend="nccl" if self.device.type == "cuda" else "gloo")

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()


def subset_legal(ids, offsets, rows):
    counts = offsets[rows + 1] - offsets[rows]
    compact_offsets = np.concatenate(([0], np.cumsum(counts)))
    positions = np.arange(compact_offsets[-1]) + np.repeat(offsets[rows] - compact_offsets[:-1], counts)
    return ids[positions], compact_offsets


def subset_observation(obs, rows):
    return {name: values[rows] for name, values in obs.items()}


def team_targets(absolute_winner, environment, absolute_seat):
    winners = absolute_winner[environment]
    return np.where(winners < 0, 0.0, np.where(winners == absolute_seat % 2, 1.0, -1.0)).astype(np.float32)


class Rollout:
    """Host-side game data. Store legal action IDs ragged until the model call."""

    def __init__(self):
        self.chunks = []

    def add(self, obs, ids, offsets, environment, seats, local_indices, logprobs, behavior=None):
        self.chunks.append((obs, ids, np.diff(offsets), environment, seats, local_indices, logprobs,
                            behavior))

    def finish(self, absolute_winner):
        obs, ids, lengths, environments, seats, indices, logprobs, behavior = zip(*self.chunks)
        self.obs = {key: np.concatenate([chunk[key] for chunk in obs]) for key in obs[0]}
        self.ids = np.concatenate(ids)
        self.offsets = np.concatenate(([0], np.cumsum(np.concatenate(lengths))))
        self.indices = np.concatenate(indices)
        self.logprobs = np.concatenate(logprobs)
        self.behavior = np.concatenate(behavior) if behavior[0] is not None else None
        self.targets = team_targets(absolute_winner, np.concatenate(environments), np.concatenate(seats))
        self.chunks.clear()

    def __len__(self):
        return len(self.indices)

    def inputs(self, rows, device):
        obs = tensor_observation(subset_observation(self.obs, rows), device)
        ids, offsets = subset_legal(self.ids, self.offsets, rows)
        legal = torch.from_numpy(pad_legal(ids, offsets)).to(device)
        return obs, legal


def check_deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeBudgetReached


def collect(model, config, rng, device, imitation=False, deadline=None,
            opponent=None, setup=None):
    """Freeze one policy for one batch of complete games, with no mid-episode resets."""
    batch = Batch(config.envs, seed=int(rng.integers(2**63, dtype=np.int64)))
    if setup is not None:
        judge.reset_layouts(batch, setup.sample_layouts(rng, config.envs))
    first = np.arange(config.envs) % SEATS
    # -1 means both teams use the learner. Otherwise only the other team learns.
    opponent_team = np.full(config.envs, -1)
    opponents = rng.permutation(config.envs)[:round(config.envs * config.greedy_fraction)]
    opponent_team[opponents] = (np.arange(len(opponents)) + rng.integers(2)) % 2
    rollout = Rollout()
    plies = 0
    model.eval()

    with torch.inference_mode():
        while True:
            check_deadline(deadline)
            history_limit = max(config.history_limit, getattr(opponent, "history_length", 0))
            obs = batch.observe(history_limit=history_limit, canonical=True)
            global_features = obs["global"]
            active = global_features[:, 4] == 0
            if not active.any():
                relative_winner = global_features[:, 5]
                winner = np.where(relative_winner >= 0, (relative_winner + first) % 2, -1)
                break
            # Canonical observations rotate the acting seat to 0 and rotate the first seat too.
            seats = (first - global_features[:, 11]) % SEATS
            learner_rows = np.flatnonzero(active & ((opponent_team != seats % 2) | imitation))
            opponent_rows = np.flatnonzero(active & (opponent_team == seats % 2) & (not imitation))
            ids, offsets = batch.legal_actions(canonical=True)
            actions = np.full(config.envs, NO_ACTION, dtype=np.int32)

            if len(opponent_rows):
                opponent_obs = subset_observation(obs, opponent_rows)
                opponent_ids, opponent_offsets = subset_legal(ids, offsets, opponent_rows)
                actions[opponent_rows] = (opponent(opponent_obs, opponent_ids, opponent_offsets, rng)
                                          if opponent is not None else choose_heuristic(
                                              config.opponent, opponent_obs, opponent_ids,
                                              opponent_offsets, rng
                                          ))

            if len(learner_rows):
                learner_obs = subset_observation(obs, learner_rows)
                if history_limit != config.history_limit:
                    start = history_limit - config.history_limit
                    learner_obs["history"] = learner_obs["history"][:, start:].copy()
                    learner_obs["global"][:, 10] = np.minimum(
                        learner_obs["global"][:, 10], config.history_limit
                    )
                learner_ids, learner_offsets = subset_legal(ids, offsets, learner_rows)
                legal = pad_legal(learner_ids, learner_offsets)
                behavior = None
                if imitation:
                    selected = choose_heuristic(config.teacher, learner_obs, learner_ids, learner_offsets, rng)
                    indices = np.argmax(legal == selected[:, None], axis=1)
                    logprobs = np.zeros(len(indices), dtype=np.float32)
                else:
                    inputs = tensor_observation(learner_obs, device)
                    legal_tensor = torch.from_numpy(legal).to(device)
                    logits, _ = model(inputs, legal_tensor)
                    moves, local, log_prob = sample_actions(logits, legal_tensor)
                    selected = moves.cpu().numpy()
                    indices = local.cpu().numpy()
                    logprobs = log_prob.cpu().numpy()
                    if config.target_kl > 0:
                        behavior = F.log_softmax(logits, dim=1)[legal_tensor >= 0].cpu().numpy()
                actions[learner_rows] = selected
                rollout.add(learner_obs, learner_ids, learner_offsets, learner_rows,
                            seats[learner_rows], indices, logprobs, behavior)
            batch.step(actions, canonical=True)
            plies += int(active.sum())

    rollout.finish(winner)
    stats = {
        "games": config.envs,
        "plies": plies,
        "samples": len(rollout),
        "draws": int(np.count_nonzero(winner < 0)),
    }
    if len(opponents) and not imitation:
        versus_opponent = winner[opponents]
        stats["opponent"] = config.opponent
        stats["opponent_games"] = len(opponents)
        stats["opponent_wins"] = int(np.count_nonzero((versus_opponent >= 0) &
                                                   (versus_opponent != opponent_team[opponents])))
        stats["opponent_draws"] = int(np.count_nonzero(versus_opponent < 0))
    return rollout, stats


def estimate_advantages(model, rollout, minibatch, device, workers):
    # Monte Carlo terminal returns retain credit after a player's elimination.
    # At each own decision subtract a frozen baseline from the same observation.
    values = np.empty(len(rollout), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(rollout), minibatch):
            rows = np.arange(start, min(start + minibatch, len(rollout)))
            obs, legal = rollout.inputs(rows, device)
            _, value = model(obs, legal)
            values[rows] = value.cpu().numpy()
    advantages = rollout.targets - values
    if workers.size == 1:
        return (advantages - advantages.mean()) / max(advantages.std(), 1e-6)
    total, squared, count = workers.reduce(
        (advantages.sum(dtype=np.float64), np.square(advantages, dtype=np.float64).sum(),
         len(advantages)), dist.ReduceOp.SUM
    )
    mean = total / count
    std = math.sqrt(max(squared / count - mean * mean, 0.0))
    return (advantages - mean) / max(std, 1e-6)


def source_uniform_log_prior(legal, dtype):
    # Equal probability for each movable piece, then uniform over its legal destinations.
    valid = legal >= 0
    sources = legal.clamp_min(0).long() // CELLS
    counts = torch.zeros((len(legal), CELLS), device=legal.device, dtype=dtype)
    counts.scatter_add_(1, sources, valid.to(dtype))
    return -(counts > 0).sum(1, keepdim=True).clamp_min(1).log() - counts.gather(
        1, sources
    ).clamp_min(1).log()


def behavior_logprobs(rollout, rows, legal, device):
    packed, offsets = subset_legal(rollout.behavior, rollout.offsets, rows)
    columns = np.arange(len(packed)) - np.repeat(offsets[:-1], np.diff(offsets))
    result = np.zeros(legal.shape, dtype=np.float32)
    result[np.repeat(np.arange(len(rows)), np.diff(offsets)), columns] = packed
    return torch.from_numpy(result).to(device)


def anneal(initial, final, horizon, update):
    return initial + (final - initial) * min((update - 1) / horizon, 1.0) if horizon else initial


def optimize(model, learner, optimizer, rollout, config, rng, workers, update, imitation=False,
             deadline=None):
    device = workers.device
    common_samples, = workers.reduce((len(rollout),), dist.ReduceOp.MIN, torch.int64)
    damping = anneal(config.damping, 0.0, config.damping_updates, update)
    lr = anneal(config.lr, config.lr_end, config.lr_decay_updates, update)
    for group in optimizer.param_groups:
        group["lr"] = lr
    if not imitation:
        advantages = estimate_advantages(model, rollout, config.minibatch, device, workers)
    learner.train()
    losses = []
    for _ in range(config.epochs):
        # A rank with extra games contributes a uniform subset each epoch so
        # every rank executes the same number and size of optimizer batches.
        indices = rng.permutation(len(rollout))[:common_samples]
        for start in range(0, len(indices), config.minibatch):
            check_deadline(deadline)
            rows = indices[start:start + config.minibatch]
            obs, legal = rollout.inputs(rows, device)
            actions = torch.from_numpy(rollout.indices[rows]).long().to(device)
            target = torch.from_numpy(rollout.targets[rows]).to(device)
            logits, values = learner(obs, legal)
            logprobs = F.log_softmax(logits, dim=-1)
            selected = logprobs.gather(1, actions[:, None]).squeeze(1)
            probs = logprobs.exp()
            finite_logprobs = logprobs.masked_fill(legal < 0, 0)
            entropy = -(probs * finite_logprobs).sum(1).mean()
            kl_behavior = selected.new_zeros(())
            if imitation:
                policy_loss = -selected.mean()
                divergence = selected.new_zeros(())
            else:
                advantage = torch.from_numpy(advantages[rows]).to(device)
                old = torch.from_numpy(rollout.logprobs[rows]).to(device)
                log_ratio = selected - old
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - config.clip, 1 + config.clip)
                policy_loss = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                divergence = ((ratio - 1) - log_ratio).mean()
                if config.target_kl > 0:
                    behavior = behavior_logprobs(rollout, rows, legal, device)
                    kl_behavior = (probs * (finite_logprobs - behavior)).sum(1).mean()
            value_loss = F.mse_loss(values, target)
            # Preserve the teacher's actor-only objective. The zero multiple
            # keeps DDP's value-head hooks active in this stage.
            loss = policy_loss - config.entropy * entropy
            if imitation:
                if workers.size > 1:
                    loss = loss + 0.0 * value_loss
            else:
                loss = loss + 0.5 * value_loss + config.target_kl * kl_behavior
                if damping > 0:
                    log_prior = source_uniform_log_prior(legal, probs.dtype)
                    loss = loss + damping * (probs * (finite_logprobs - log_prior)).sum(1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            losses.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach(),
                                      divergence.detach(), kl_behavior.detach())))

    average = torch.stack(losses).mean(0).cpu().tolist()
    total = workers.reduce(average, dist.ReduceOp.SUM)
    metrics = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "behavior_kl"),
                       (value / workers.size for value in total)))
    return {**metrics, "used_samples": common_samples * workers.size, "lr": lr,
            "damping": damping}


def atomic_save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def checkpoint_state(model, optimizer, config, rng, workers, update, plies):
    states = workers.gather({
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(workers.device) if workers.device.type == "cuda" else None,
    })
    if workers.rank != 0:
        return None
    return {
        "version": CHECKPOINT_VERSION,
        "ruleset": RULESET,
        "update": update,
        "plies": plies,
        "config": asdict(config),
        "model_config": {"width": config.width, "history_length": config.history_limit},
        "history_limit": config.history_limit,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "world_size": workers.size,
        "rank_rng": states,
    }


def validate_config(config, args):
    if config.envs < 1 or config.width < 8 or config.history_limit < 0:
        raise ValueError("envs, width and history-limit must be at least 1, 8 and 0 respectively")
    if config.history_limit > 256:
        raise ValueError("history-limit is capped at 256 for the short-run trainer")
    if not 0 <= config.greedy_fraction <= 1 or config.imitation_updates < 0:
        raise ValueError("invalid greedy fraction or number of imitation updates")
    if config.teacher not in HEURISTICS:
        raise ValueError("unknown heuristic teacher")
    if config.opponent not in HEURISTICS and not Path(config.opponent).is_file():
        raise ValueError(f"unknown opponent or checkpoint: {config.opponent}")
    if config.setup_policy and not Path(config.setup_policy).is_file():
        raise ValueError(f"setup policy checkpoint not found: {config.setup_policy}")
    if config.minibatch < 1 or config.epochs < 1 or config.seed < 0:
        raise ValueError("minibatch and epochs must be positive, and seed nonnegative")
    if config.lr <= 0 or not 0 < config.clip < 1 or config.entropy < 0:
        raise ValueError("invalid optimizer hyperparameters")
    if not all(math.isfinite(value) and value >= 0 for value in (config.damping, config.target_kl)):
        raise ValueError("damping and target-kl must be finite and nonnegative")
    if min(config.damping_updates, config.lr_decay_updates) < 0 or config.lr_end <= 0:
        raise ValueError("invalid annealing schedule")
    if args.updates < 1 or args.checkpoint_every < 1 or args.threads < 1:
        raise ValueError("updates, checkpoint-every and threads must be positive")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        raise ValueError("max-seconds must be finite and positive")


def resolved_config(args, saved, warm=None):
    settings = asdict(Config())
    if saved is not None:
        settings.update(saved["config"])
    elif warm is not None:
        settings.update(width=warm["model_config"]["width"],
                        history_limit=warm["model_config"]["history_length"])
    for field in fields(Config):
        override = getattr(args, field.name, None)
        if override is None:
            continue
        if saved is not None and override != settings[field.name]:
            raise ValueError(f"resume would change {field.name}")
        settings[field.name] = override
    fork_opponent = getattr(args, "fork_opponent", None)
    if fork_opponent is not None:
        if saved is None or saved["update"] < settings["imitation_updates"]:
            raise ValueError("fork-opponent requires a checkpoint at or after the end of imitation")
        settings["opponent"] = fork_opponent
    config = Config(**settings)
    validate_config(config, args)
    return config


def read_checkpoint(path):
    if not path:
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != CHECKPOINT_VERSION or saved["ruleset"] != RULESET:
        raise ValueError("incompatible checkpoint format or ruleset")
    return saved


def run(args):
    workers = Workers(args.device)
    workers.initialize()
    try:
        run_workers(args, workers)
    finally:
        workers.close()


def run_workers(args, workers):
    saved = read_checkpoint(args.resume)
    warm_path = getattr(args, "warm_start", None)
    warm = read_checkpoint(warm_path)
    if saved is not None and warm is not None:
        raise ValueError("resume and warm-start are mutually exclusive")
    if saved is not None and saved.get("world_size", 1) != workers.size:
        raise ValueError("resume requires the original number of workers; use warm-start")
    config = resolved_config(args, saved, warm)
    device = workers.device

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    # All ranks check the same existing checkpoint before rank 0 can write.
    had_latest = latest.exists()
    fork_opponent = getattr(args, "fork_opponent", None)
    if fork_opponent is not None and any(output.iterdir()):
        raise ValueError("fork-opponent requires a new empty output directory")
    if had_latest and (not args.resume or Path(args.resume).resolve() != latest.resolve()):
        raise ValueError("output contains a checkpoint; resume latest.pt or choose a new output directory")

    torch.set_num_threads(args.threads)
    seed = config.seed if workers.rank == 0 else int(
        np.random.SeedSequence([config.seed, workers.rank]).generate_state(1)[0]
    )
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = PolicyValueNet(width=config.width, history_length=config.history_limit).to(device)
    if saved is not None or warm is not None:
        model.load_state_dict((saved if saved is not None else warm)["model"])
    learner = (DistributedDataParallel(
                   model, device_ids=[device.index] if device.type == "cuda" else None,
                   broadcast_buffers=False, find_unused_parameters=config.history_limit == 0,
               )
               if workers.size > 1 else model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    update, plies = 0, 0
    opponent, setup = None, None
    if config.opponent not in HEURISTICS:
        from junqi.evaluation import make_policy

        opponent = make_policy(config.opponent, device=device)
    if config.setup_policy:
        from junqi.setup_policy import SetupPolicy

        setup = SetupPolicy.load(config.setup_policy)

    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        update, plies = saved["update"], saved["plies"]
        saved_rng = saved["rank_rng"][workers.rank] if "rank_rng" in saved else saved
        rng.bit_generator.state = saved_rng["numpy_rng"]
        torch.set_rng_state(saved_rng["torch_rng"])
        if device.type == "cuda" and saved_rng["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved_rng["cuda_rng"], device)

    if not had_latest:
        state = checkpoint_state(model, optimizer, config, rng, workers, update, plies)
        if workers.rank == 0:
            if saved is None:
                atomic_save(state, output / "initial.pt")
            atomic_save(state, latest)
            if warm is not None:
                (output / "warm-start.json").write_text(json.dumps({
                    "source": str(Path(warm_path)),
                    "source_update": warm["update"], "source_plies": warm["plies"],
                }, indent=2) + "\n", encoding="utf-8")

    if workers.rank == 0 and fork_opponent is not None:
        (output / "fork.json").write_text(json.dumps({
            "source": str(Path(args.resume)),
            "update": update,
            "total_plies": plies,
            "previous_opponent": saved["config"]["opponent"],
            "opponent": config.opponent,
        }, indent=2) + "\n", encoding="utf-8")

    deadline = None if args.max_seconds is None else time.monotonic() + args.max_seconds
    for index in range(update + 1, update + args.updates + 1):
        imitation = index <= config.imitation_updates
        started = time.monotonic()
        if workers.size > 1:
            # A rank may reach its collection deadline before its peers. Agree
            # collectively before entering DDP backward or checkpoint gathers.
            expired = 0
            try:
                rollout, stats = collect(model, config, rng, device, imitation, deadline,
                                         opponent, setup)
            except TimeBudgetReached:
                expired = 1
            if workers.reduce((expired,), dist.ReduceOp.MAX, torch.int64)[0]:
                if workers.rank == 0:
                    print(json.dumps({"status": "time_budget", "last_update": index - 1}), flush=True)
                break
            sampled = time.monotonic()
            metrics = optimize(model, learner, optimizer, rollout, config, rng, workers, index,
                               imitation)
        else:
            try:
                rollout, stats = collect(model, config, rng, device, imitation, deadline,
                                         opponent, setup)
                sampled = time.monotonic()
                metrics = optimize(model, learner, optimizer, rollout, config, rng, workers, index,
                                   imitation, deadline)
            except TimeBudgetReached:
                print(json.dumps({"status": "time_budget", "last_update": index - 1}), flush=True)
                break
        finished = time.monotonic()
        elapsed, collection = workers.reduce((finished - started, sampled - started),
                                             dist.ReduceOp.MAX)
        keys = [key for key, value in stats.items() if isinstance(value, int)]
        stats.update(zip(keys, workers.reduce([stats[key] for key in keys], dist.ReduceOp.SUM,
                                              torch.int64)))
        plies += stats["plies"]
        state = checkpoint_state(model, optimizer, config, rng, workers, index, plies)
        if workers.rank == 0:
            atomic_save(state, latest)
            if index % args.checkpoint_every == 0:
                atomic_save(state, output / f"checkpoint_{index:04d}.pt")
            row = {"update": index, "stage": "imitation" if imitation else "ppo",
                   "world_size": workers.size, "total_plies": plies, **stats, **metrics,
                   "rollout_seconds": collection, "optimize_seconds": elapsed - collection,
                   "plies_per_second": stats["plies"] / elapsed}
            line = json.dumps(row, allow_nan=False)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            print(line, flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", help="restore all optimizer, rollout RNG and training state")
    source.add_argument("--warm-start", help="initialize model weights from a checkpoint")
    parser.add_argument("--fork-opponent", choices=HEURISTICS,
                        help="change only the PPO opponent in a new run from --resume")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--updates", type=int, default=8, help="additional complete-game updates")
    parser.add_argument("--max-seconds", type=float, help="soft wall-clock cap")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    defaults = Config()
    for field in fields(Config):
        default = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(default),
                            help=f"fresh-run default {default}; inherited on resume")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
