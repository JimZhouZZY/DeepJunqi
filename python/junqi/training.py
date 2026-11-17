"""Synchronous PPO and imitation on complete four-dark games."""

import argparse
from dataclasses import asdict, dataclass, fields
from itertools import count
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
from junqi.policy import make_move_network, pad_legal, sample_actions, tensor_observation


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
    damping_end: float = 0.0
    damping_updates: int = 0
    target_kl: float = 0.0
    lr_end: float = 3e-4
    lr_decay_updates: int = 0
    setup_policy: str = ""
    architecture: str = "graph"
    transformer_depth: int = 8
    transformer_heads: int = 8
    advantage_quantile: float = 0.75
    random_setup_fraction: float = 0.0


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

    def add(self, obs, ids, offsets, environment, seats, local_indices, logprobs, behavior=None,
            outcome_probs=None):
        self.chunks.append((obs, ids, np.diff(offsets), environment, seats, local_indices, logprobs,
                            behavior, outcome_probs))

    def finish(self, absolute_winner):
        obs, ids, lengths, environments, seats, indices, logprobs, behavior, outcomes = zip(*self.chunks)
        self.obs = {key: np.concatenate([chunk[key] for chunk in obs]) for key in obs[0]}
        self.ids = np.concatenate(ids)
        self.offsets = np.concatenate(([0], np.cumsum(np.concatenate(lengths))))
        self.indices = np.concatenate(indices)
        self.logprobs = np.concatenate(logprobs)
        self.behavior = np.concatenate(behavior) if behavior[0] is not None else None
        env, seat = np.concatenate(environments), np.concatenate(seats)
        self.targets = team_targets(absolute_winner, env, seat)
        self.outcome_probs = np.concatenate(outcomes) if outcomes[0] is not None else None
        if self.outcome_probs is not None:
            self.trajectories = env * SEATS + seat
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


class RolloutProfile:
    """Sequential wall-clock stages, with explicit CUDA boundaries when enabled."""

    def __init__(self, device, envs):
        self.device = device
        self.clock = "cuda_synchronized_wall" if device.type == "cuda" else "cpu_wall"
        self.stages = dict.fromkeys((
            "setup_reset", "observe", "observation_packing", "legal_generation", "legal_packing",
            "h2d", "learner_forward", "learner_sample", "d2h", "teacher_or_opponent",
            "batch_step", "record", "other",
        ), 0.0)
        self.active_ticks = [0] * (envs + 1)
        self.collective_seconds = 0.0
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        self.started = self.previous = time.perf_counter()

    def mark(self, stage, synchronize=False):
        if synchronize and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.stages[stage] += now - self.previous
        self.previous = now

    def result(self, rank, plies):
        return {
            "rank": rank, "plies": plies,
            "collect_seconds": self.previous - self.started,
            "post_collective_seconds": self.collective_seconds,
            "stage_seconds": self.stages,
            "ticks_by_active_games": {str(active): ticks for active, ticks in enumerate(self.active_ticks)
                                      if ticks},
        }


def _sample_rollout(logits, legal_tensor, legal, outcome_logits, track_behavior, profile=None):
    outcome = F.softmax(outcome_logits, dim=1) if outcome_logits is not None else None
    moves, local, log_prob = sample_actions(logits, legal_tensor)
    behavior = F.log_softmax(logits, dim=1) if track_behavior else None
    if not logits.is_cuda:
        result = (moves.cpu().numpy(), local.cpu().numpy(), log_prob.cpu().numpy(),
                  None if behavior is None else behavior[legal_tensor >= 0].cpu().numpy(),
                  None if outcome is None else outcome.cpu().numpy())
        if profile is not None:
            profile.mark("learner_sample")
        return result

    # One host transfer per tick. Float32 exactly represents every action ID and local index.
    # Compact the padded behavior distribution on the host to avoid a CUDA nonzero operation.
    dtype = torch.promote_types(log_prob.dtype, torch.float32)
    columns = [moves[:, None].to(dtype), local[:, None].to(dtype), log_prob[:, None]]
    if outcome is not None:
        columns.append(outcome)
    behavior_start = 3 if outcome is None else 3 + outcome.shape[1]
    if behavior is not None:
        columns.append(behavior)
    payload = torch.cat(columns, dim=1)
    if profile is not None:
        profile.mark("learner_sample", synchronize=True)
    packed = payload.cpu().numpy()
    if profile is not None:
        profile.mark("d2h")
    selected = packed[:, 0].astype(np.int32)
    indices = packed[:, 1].astype(np.int64)
    logprobs = packed[:, 2].copy()
    outcome_probs = packed[:, 3:behavior_start].copy() if outcome is not None else None
    behavior = packed[:, behavior_start:][legal >= 0] if behavior is not None else None
    return selected, indices, logprobs, behavior, outcome_probs


def collect(model, config, rng, device, imitation=False, deadline=None,
            opponent=None, setup=None, teacher=None, profile=None):
    """Freeze one policy for one batch of complete games, with no mid-episode resets."""
    batch = Batch(config.envs, seed=int(rng.integers(2**63, dtype=np.int64)))
    if setup is not None:
        layouts = setup.sample_layouts(rng, config.envs)
        if config.random_setup_fraction:
            random_games = round(config.envs * config.random_setup_fraction)
            for index in rng.choice(config.envs, random_games, replace=False):
                layouts[index] = judge.random_layouts(int(rng.integers(2**63, dtype=np.int64)))
        judge.reset_layouts(batch, layouts)
    first = np.arange(config.envs) % SEATS
    # -1 means both teams use the learner. Otherwise only the other team learns.
    opponent_team = np.full(config.envs, -1)
    opponents = rng.permutation(config.envs)[:round(config.envs * config.greedy_fraction)]
    opponent_team[opponents] = (np.arange(len(opponents)) + rng.integers(2)) % 2
    rollout = Rollout()
    plies = 0
    actions = np.empty(config.envs, dtype=np.int32)
    model.eval()
    if profile is not None:
        profile.mark("setup_reset")

    with torch.inference_mode():
        other = teacher if imitation else opponent
        history_limit = max(config.history_limit, getattr(other, "history_length", 0))
        while True:
            check_deadline(deadline)
            if profile is not None:
                profile.mark("other")
            obs = batch.observe(history_limit=history_limit, canonical=True)
            if profile is not None:
                profile.mark("observe")
            if config.architecture == "ataraxos" and "piece_support" not in obs:
                raise RuntimeError("Ataraxos training requires the rebuilt Junqi engine with piece_support")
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
            if profile is not None:
                profile.mark("other")
            ids, offsets = batch.legal_actions(canonical=True)
            if profile is not None:
                profile.mark("legal_generation")
            actions.fill(NO_ACTION)

            if len(opponent_rows):
                opponent_obs = subset_observation(obs, opponent_rows)
                if profile is not None:
                    profile.mark("observation_packing")
                opponent_ids, opponent_offsets = subset_legal(ids, offsets, opponent_rows)
                if profile is not None:
                    profile.mark("legal_packing")
                actions[opponent_rows] = (opponent(opponent_obs, opponent_ids, opponent_offsets, rng)
                                          if opponent is not None else choose_heuristic(
                                              config.opponent, opponent_obs, opponent_ids,
                                              opponent_offsets, rng
                                          ))
                if profile is not None:
                    profile.mark("teacher_or_opponent")

            if len(learner_rows):
                all_learner = len(learner_rows) == config.envs
                learner_obs = (obs if all_learner and history_limit == config.history_limit
                               else subset_observation(obs, learner_rows))
                if history_limit != config.history_limit:
                    start = history_limit - config.history_limit
                    learner_obs["history"] = learner_obs["history"][:, start:].copy()
                    learner_obs["global"][:, 10] = np.minimum(
                        learner_obs["global"][:, 10], config.history_limit
                    )
                if profile is not None:
                    profile.mark("observation_packing")
                learner_ids, learner_offsets = ((ids, offsets) if all_learner
                                                else subset_legal(ids, offsets, learner_rows))
                legal = pad_legal(learner_ids, learner_offsets)
                if profile is not None:
                    profile.mark("legal_packing")
                behavior = None
                outcome_probs = None
                if imitation:
                    if teacher is None:
                        selected = choose_heuristic(config.teacher, learner_obs, learner_ids, learner_offsets, rng)
                    else:
                        teacher_obs = (subset_observation(obs, learner_rows)
                                       if history_limit != config.history_limit else learner_obs)
                        selected = teacher(teacher_obs, learner_ids, learner_offsets, rng)
                    indices = np.argmax(legal == selected[:, None], axis=1)
                    logprobs = np.zeros(len(indices), dtype=np.float32)
                    if profile is not None:
                        profile.mark("teacher_or_opponent")
                else:
                    host_inputs = tensor_observation(learner_obs, "cpu")
                    host_legal = torch.from_numpy(legal)
                    if profile is not None:
                        profile.mark("observation_packing")
                    inputs = {key: value.to(device, non_blocking=True)
                              for key, value in host_inputs.items()}
                    legal_tensor = host_legal.to(device, non_blocking=True)
                    if profile is not None:
                        profile.mark("h2d" if device.type == "cuda" else "observation_packing",
                                     synchronize=True)
                    outcome_logits = None
                    if config.architecture == "ataraxos":
                        logits, outcome_logits = model(inputs, legal_tensor, return_outcome_logits=True)
                    else:
                        logits, _ = model(inputs, legal_tensor)
                    if profile is not None:
                        profile.mark("learner_forward", synchronize=True)
                    selected, indices, logprobs, behavior, outcome_probs = _sample_rollout(
                        logits, legal_tensor, legal, outcome_logits, config.target_kl > 0, profile
                    )
                actions[learner_rows] = selected
                rollout.add(learner_obs, learner_ids, learner_offsets, learner_rows,
                            seats[learner_rows], indices, logprobs, behavior, outcome_probs)
                if profile is not None:
                    profile.mark("record")
            if profile is not None:
                profile.mark("other")
            batch.step(actions, canonical=True)
            if profile is not None:
                profile.mark("batch_step")
            advanced = int(active.sum())
            plies += advanced
            if profile is not None:
                profile.active_ticks[advanced] += 1

    if profile is not None:
        profile.mark("other")
    rollout.finish(winner)
    if profile is not None:
        profile.mark("record")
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
    if profile is not None:
        profile.mark("other")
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


def ataraxos_returns(rollout):
    """Bootstrap from the next decision of the same seat, or the terminal team outcome."""
    terminal = np.eye(3, dtype=np.float32)[rollout.targets.astype(np.intp) + 1]
    value_target = np.empty_like(terminal)
    advantages = np.empty(len(terminal), dtype=np.float32)
    size = int(rollout.trajectories.max()) + 1
    next_index = np.full(size, -1, dtype=np.intp)
    scalar_return = np.empty_like(advantages)
    predicted = rollout.outcome_probs[:, 2] - rollout.outcome_probs[:, 0]
    for row in range(len(terminal) - 1, -1, -1):
        trajectory = rollout.trajectories[row]
        successor = next_index[trajectory]
        if successor < 0:
            value_target[row] = terminal[row]
            scalar_return[row] = rollout.targets[row]
        else:
            value_target[row] = .2 * rollout.outcome_probs[successor] + .8 * value_target[successor]
            scalar_return[row] = .5 * (predicted[successor] + scalar_return[successor])
        advantages[row] = scalar_return[row] - predicted[row]
        next_index[trajectory] = row
    return advantages, value_target


def ataraxos_training_rows(advantages, quantile, workers):
    magnitudes = np.abs(advantages)
    if workers.size == 1:
        threshold = float(np.quantile(magnitudes, quantile))
    else:
        size, = workers.reduce((len(magnitudes),), dist.ReduceOp.MAX, torch.int64)
        padded = torch.full((size,), -1.0, device=workers.device, dtype=torch.float32)
        padded[:len(magnitudes)] = torch.from_numpy(magnitudes).to(workers.device)
        gathered = [torch.empty_like(padded) for _ in range(workers.size)]
        dist.all_gather(gathered, padded)
        samples = torch.cat(gathered)
        threshold = float(torch.quantile(samples[samples >= 0], quantile))
    return np.flatnonzero(magnitudes >= max(.01, threshold))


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
    categorical = config.architecture == "ataraxos"
    rows_for_training = np.arange(len(rollout))
    damping = anneal(config.damping, config.damping_end, config.damping_updates, update)
    lr = anneal(config.lr, config.lr_end, config.lr_decay_updates, update)
    for group in optimizer.param_groups:
        group["lr"] = lr
    if not imitation:
        if categorical:
            advantages, value_target = ataraxos_returns(rollout)
            rows_for_training = ataraxos_training_rows(advantages, config.advantage_quantile, workers)
        else:
            advantages = estimate_advantages(model, rollout, config.minibatch, device, workers)
    common_samples, = workers.reduce((len(rows_for_training),), dist.ReduceOp.MIN, torch.int64)
    stats = {"used_samples": common_samples * workers.size, "lr": lr, "damping": damping}
    if not common_samples:
        return {**stats, "skipped_update": True}
    learner.train()
    losses = []
    for _ in range(config.epochs):
        # A rank with extra games contributes a uniform subset each epoch so
        # every rank executes the same number and size of optimizer batches.
        indices = rng.permutation(rows_for_training)[:common_samples]
        for start in range(0, len(indices), config.minibatch):
            check_deadline(deadline)
            rows = indices[start:start + config.minibatch]
            obs, legal = rollout.inputs(rows, device)
            actions = torch.from_numpy(rollout.indices[rows]).long().to(device)
            if categorical:
                logits, values = learner(obs, legal, return_outcome_logits=True)
                if imitation:
                    target = F.one_hot(torch.from_numpy(rollout.targets[rows]).long().to(device) + 1, 3)
                else:
                    target = torch.from_numpy(value_target[rows]).to(device)
                value_loss = -(target * F.log_softmax(values, dim=1)).sum(dim=1).mean()
            else:
                target = torch.from_numpy(rollout.targets[rows]).to(device)
                logits, values = learner(obs, legal)
                value_loss = F.mse_loss(values, target)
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
            # Legacy imitation is actor-only, but its value head still needs
            # a gradient hook when DDP synchronizes the model.
            loss = policy_loss - config.entropy * entropy
            if imitation:
                if categorical:
                    loss = loss + 0.5 * value_loss
                elif workers.size > 1:
                    loss = loss + 0.0 * value_loss
            else:
                loss = loss + (1.0 if categorical else 0.5) * value_loss + config.target_kl * kl_behavior
                if damping > 0:
                    log_prior = source_uniform_log_prior(legal, probs.dtype)
                    loss = loss + damping * (probs * (finite_logprobs - log_prior)).sum(1).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=.267 if categorical else 1.0)
            optimizer.step()
            losses.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach(),
                                      divergence.detach(), kl_behavior.detach())))

    average = torch.stack(losses).mean(0).cpu().tolist()
    total = workers.reduce(average, dist.ReduceOp.SUM)
    metrics = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "behavior_kl"),
                       (value / workers.size for value in total)))
    return {**metrics, **stats}


def atomic_save(state, path):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def save_progress(model, optimizer, config, rng, workers, update, plies, latest, snapshot=None,
                  snapshot_weights_only=False):
    state = checkpoint_state(model, optimizer, config, rng, workers, update, plies)
    if workers.rank == 0:
        atomic_save(state, latest)
        if snapshot is not None and not snapshot.exists():
            if snapshot_weights_only:
                inference = {key: value for key, value in state.items()
                             if key not in ("optimizer", "rank_rng")}
                atomic_save(inference, snapshot)
            else:
                # Atomic replacement of latest leaves this snapshot intact.
                os.link(latest, snapshot)


def reconcile_metrics(path, update):
    """Discard metric rows beyond the model update restored from disk."""
    if not path.exists():
        return
    with path.open("r+b") as handle:
        while line := handle.readline():
            row_start = handle.tell() - len(line)
            try:
                row = json.loads(line)
            except ValueError:
                # A crash during append can leave the final row incomplete.
                if handle.readline():
                    raise
                handle.truncate(row_start)
                break
            if row["update"] > update:
                handle.truncate(row_start)
                break


def move_config(config):
    settings = {"width": config.width, "history_length": config.history_limit}
    if config.architecture == "ataraxos":
        settings.update(architecture="ataraxos", depth=config.transformer_depth,
                        heads=config.transformer_heads)
    return settings


def rng_state(rng, device):
    return {
        "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, rng, device):
    rng.bit_generator.state = state["numpy_rng"]
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)


def checkpoint_state(model, optimizer, config, rng, workers, update, plies):
    states = workers.gather(rng_state(rng, workers.device))
    if workers.rank != 0:
        return None
    return {
        "version": CHECKPOINT_VERSION,
        "ruleset": RULESET,
        "update": update,
        "plies": plies,
        "config": asdict(config),
        "model_config": move_config(config),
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
    if config.architecture not in ("graph", "ataraxos"):
        raise ValueError("architecture must be graph or ataraxos")
    if config.architecture == "ataraxos" and (
        config.transformer_depth < 1 or config.transformer_heads < 1
        or config.width % config.transformer_heads or not config.history_limit
    ):
        raise ValueError("ataraxos requires positive depth, heads and history, and width divisible by heads")
    if not 0 <= config.advantage_quantile < 1 or not 0 <= config.random_setup_fraction <= 1:
        raise ValueError("advantage quantile and random setup fraction are outside their valid ranges")
    if not 0 <= config.greedy_fraction <= 1 or config.imitation_updates < 0:
        raise ValueError("invalid frozen-opponent fraction or number of imitation updates")
    if config.teacher not in HEURISTICS and not Path(config.teacher).is_file():
        raise ValueError(f"unknown teacher or checkpoint: {config.teacher}")
    if config.opponent not in HEURISTICS and not Path(config.opponent).is_file():
        raise ValueError(f"unknown opponent or checkpoint: {config.opponent}")
    if config.setup_policy and not Path(config.setup_policy).is_file():
        raise ValueError(f"setup policy checkpoint not found: {config.setup_policy}")
    if config.minibatch < 1 or config.epochs < 1 or config.seed < 0:
        raise ValueError("minibatch and epochs must be positive, and seed nonnegative")
    if (not math.isfinite(config.lr) or config.lr <= 0 or not 0 < config.clip < 1
            or not math.isfinite(config.entropy) or config.entropy < 0):
        raise ValueError("invalid optimizer hyperparameters")
    if not all(math.isfinite(value) and value >= 0
               for value in (config.damping, config.damping_end, config.target_kl)):
        raise ValueError("damping, damping-end and target-kl must be finite and nonnegative")
    if (min(config.damping_updates, config.lr_decay_updates) < 0 or
            not math.isfinite(config.lr_end) or config.lr_end <= 0):
        raise ValueError("invalid annealing schedule")
    if args.updates < 0:
        raise ValueError("updates must be nonnegative")
    if min(getattr(args, "profile_rollout_updates", 0), getattr(args, "profile_rollout_skip", 0)) < 0:
        raise ValueError("profile rollout updates and skip must be nonnegative")
    if args.checkpoint_every < 1 or getattr(args, "latest_every", 1) < 1 or args.threads < 1:
        raise ValueError("checkpoint-every, latest-every and threads must be positive")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        raise ValueError("max-seconds must be finite and positive")


def resolved_config(args, saved, warm=None):
    settings = asdict(Config())
    source_architecture = (warm["model_config"].get("architecture", "graph") if warm is not None
                           else getattr(args, "architecture", None))
    if saved is None and source_architecture == "ataraxos":
        settings.update(width=384, history_limit=32, minibatch=64, epochs=1, lr=1e-4,
                        lr_end=5e-6, entropy=0.0, target_kl=.1, damping=.05)
    if saved is not None:
        settings.update(saved["config"])
    elif warm is not None:
        model = warm["model_config"]
        settings.update(width=model["width"], history_limit=model["history_length"],
                        architecture=model.get("architecture", "graph"),
                        transformer_depth=model.get("depth", 8), transformer_heads=model.get("heads", 8))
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
    if warm is not None and move_config(config) != warm["model_config"]:
        raise ValueError("warm-start architecture must match the source checkpoint")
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
    if saved is not None and "optimizer" not in saved:
        raise ValueError("weights-only snapshots support --warm-start; resume from latest.pt instead")
    if saved is not None and saved.get("world_size", 1) != workers.size:
        raise ValueError("resume requires the original number of workers; use warm-start")
    config = resolved_config(args, saved, warm)
    device = workers.device

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    latest = output / "latest.pt"
    metrics_path = output / "metrics.jsonl"
    latest_every = getattr(args, "latest_every", 1)
    snapshot_weights_only = getattr(args, "snapshot_weights_only", False)
    stop_arg = getattr(args, "stop_file", None)
    stop_file = Path(stop_arg) if stop_arg is not None else None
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
    model = make_move_network(**move_config(config)).to(device)
    if saved is not None or warm is not None:
        model.load_state_dict((saved if saved is not None else warm)["model"])
    learner = (DistributedDataParallel(
                   model, device_ids=[device.index] if device.type == "cuda" else None,
                   broadcast_buffers=False, find_unused_parameters=config.history_limit == 0,
                   gradient_as_bucket_view=config.architecture == "ataraxos",
               )
               if workers.size > 1 else model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    update, plies = 0, 0
    opponent, setup, teacher = None, None, None
    if config.opponent not in HEURISTICS or config.teacher not in HEURISTICS:
        from junqi.evaluation import make_policy

        if config.opponent not in HEURISTICS:
            opponent = make_policy(config.opponent, device=device)
        if config.teacher not in HEURISTICS:
            teacher = make_policy(config.teacher, device=device)
    if config.setup_policy:
        from junqi.setup_policy import load_setup_policy

        setup = load_setup_policy(config.setup_policy, device)

    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        update, plies = saved["update"], saved["plies"]
        saved_rng = saved["rank_rng"][workers.rank] if "rank_rng" in saved else saved
        restore_rng(saved_rng, rng, device)
        if workers.rank == 0:
            reconcile_metrics(metrics_path, update)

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

    last_saved = update
    limit = update + args.updates if args.updates else None
    deadline = None if args.max_seconds is None else time.monotonic() + args.max_seconds
    profile_start = update + 1 + getattr(args, "profile_rollout_skip", 0)
    profile_end = profile_start + getattr(args, "profile_rollout_updates", 0)
    for index in count(update + 1):
        if limit is not None and index > limit:
            break
        if stop_file is not None:
            stop_requested = workers.rank == 0 and stop_file.exists()
            if workers.reduce((int(stop_requested),), dist.ReduceOp.MAX, torch.int64)[0]:
                if workers.rank == 0:
                    print(json.dumps({"status": "stop_requested", "last_update": update}), flush=True)
                break
        imitation = index <= config.imitation_updates
        started = time.monotonic()
        before_rollout = rng_state(rng, device) if deadline is not None and update != last_saved else None
        profile = RolloutProfile(device, config.envs) if profile_start <= index < profile_end else None
        if workers.size > 1:
            # A rank may reach its collection deadline before its peers. Agree
            # collectively before entering DDP backward or checkpoint gathers.
            expired = 0
            try:
                rollout, stats = collect(model, config, rng, device, imitation, deadline,
                                         opponent, setup, teacher, profile)
            except TimeBudgetReached:
                expired = 1
            if profile is not None:
                before_collective = time.monotonic()
            if workers.reduce((expired,), dist.ReduceOp.MAX, torch.int64)[0]:
                if before_rollout is not None:
                    restore_rng(before_rollout, rng, device)
                if workers.rank == 0:
                    print(json.dumps({"status": "time_budget", "last_update": index - 1}), flush=True)
                break
            sampled = time.monotonic()
            if profile is not None:
                profile.collective_seconds = sampled - before_collective
            metrics = optimize(model, learner, optimizer, rollout, config, rng, workers, index,
                               imitation)
        else:
            try:
                rollout, stats = collect(model, config, rng, device, imitation, deadline,
                                         opponent, setup, teacher, profile)
                sampled = time.monotonic()
                # A complete update must be checkpointable even if optimization
                # finishes slightly past the rollout time budget.
                metrics = optimize(model, learner, optimizer, rollout, config, rng, workers, index,
                                   imitation)
            except TimeBudgetReached:
                if before_rollout is not None:
                    restore_rng(before_rollout, rng, device)
                print(json.dumps({"status": "time_budget", "last_update": index - 1}), flush=True)
                break
        finished = time.monotonic()
        elapsed, collection = workers.reduce((finished - started, sampled - started),
                                             dist.ReduceOp.MAX)
        if profile is not None:
            rank_profiles = workers.gather(profile.result(workers.rank, stats["plies"]))
        keys = [key for key, value in stats.items() if isinstance(value, int)]
        stats.update(zip(keys, workers.reduce([stats[key] for key in keys], dist.ReduceOp.SUM,
                                              torch.int64)))
        plies += stats["plies"]
        update = index
        snapshot = output / f"checkpoint_{index:04d}.pt" if index % args.checkpoint_every == 0 else None
        if workers.rank == 0:
            row = {"update": index, "stage": "imitation" if imitation else "ppo",
                   "world_size": workers.size, "total_plies": plies, **stats, **metrics,
                   "rollout_seconds": collection, "optimize_seconds": elapsed - collection,
                   "plies_per_second": stats["plies"] / elapsed}
            if profile is not None:
                row["rollout_profile"] = {"clock": profile.clock, "ranks": rank_profiles}
            line = json.dumps(row, allow_nan=False)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        if snapshot is not None or index % latest_every == 0 or index == limit:
            save_progress(model, optimizer, config, rng, workers, update, plies, latest, snapshot,
                          snapshot_weights_only)
            last_saved = update
        if workers.rank == 0:
            print(line, flush=True)

    if update != last_saved:
        save_progress(model, optimizer, config, rng, workers, update, plies, latest)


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
    parser.add_argument("--updates", type=int, default=8, help="additional complete-game updates, 0 for unlimited")
    parser.add_argument("--max-seconds", type=float, help="soft wall-clock cap")
    parser.add_argument("--profile-rollout-updates", type=int, default=0,
                        help="add per-rank rollout stages to metrics, synchronizing CUDA in profiled updates")
    parser.add_argument("--profile-rollout-skip", type=int, default=0,
                        help="complete this many updates before starting rollout profiling")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--latest-every", type=int, default=1, help="refresh the resumable checkpoint every N updates")
    parser.add_argument("--snapshot-weights-only", action="store_true",
                        help="omit optimizer and RNG from numbered snapshots; latest.pt remains resumable")
    parser.add_argument("--stop-file", type=Path, help="stop cleanly after the current update when this file exists")
    defaults = Config()
    for field in fields(Config):
        default = getattr(defaults, field.name)
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(default),
                            help=f"fresh-run default {default}; inherited on resume")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
