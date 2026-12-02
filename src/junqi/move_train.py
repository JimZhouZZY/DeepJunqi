"""完整四暗对局上的同步 PPO、模仿学习与分布式训练。"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields
from itertools import count
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from junqi import CELLS, LAYOUT_SIZE, MAX_HISTORY, NO_ACTION, SEATS, Batch, judge
from junqi.agent import (
  make_move_network,
  make_policy,
  pad_legal,
  sample_actions,
  subset_legal,
  subset_observation,
  tensor_observation,
)
from junqi.checkpoint import (
  atomic_save,
  checkpoint_state,
  move_config,
  read_checkpoint,
  reconcile_metrics,
  restore_rng,
  rng_state,
  save_progress,
)
from junqi.heuristics import HEURISTICS
from junqi.networks import DEFAULT_ATARAXOS_HISTORY, _AtaraxosQuietDrawNet

INITIAL_PIECES = SEATS * LAYOUT_SIZE
QUIET_LIMIT = 70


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
  opponent_pool: tuple[str, ...] = ()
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
  use_capture_counts: bool = False
  advantage_quantile: float = 0.75
  random_setup_fraction: float = 0.0
  precision: str = "fp32"
  cuda_judge_library: str = ""
  fused_adam: bool = False
  quiet_draw_penalty: float = 0.0
  quiet_draw_collision_limit: int = 10
  quiet_draw_penalty_basis: str = "collisions"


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

  # 每个 rank 采集自己的完整对局，仅优化时同步梯度。
  def initialize(self):
    if self.size > 1:
      dist.init_process_group(backend="nccl" if self.device.type == "cuda" else "gloo")

  def close(self):
    if self.size > 1:
      dist.destroy_process_group()


def team_targets(absolute_winner, environment, absolute_seat):
  winners = absolute_winner[environment]
  return np.where(winners < 0, 0.0, np.where(winners == absolute_seat % 2, 1.0, -1.0)).astype(
    np.float32
  )


class Rollout:
  """Host-side game data. Store legal action IDs ragged until the model call."""

  def __init__(self):
    self.chunks = []

  def add(
    self,
    obs,
    ids,
    offsets,
    environment,
    seats,
    local_indices,
    logprobs,
    behavior=None,
    outcome_probs=None,
  ):
    self.chunks.append(
      (
        obs,
        ids,
        np.diff(offsets),
        environment,
        seats,
        local_indices,
        logprobs,
        behavior,
        outcome_probs,
      )
    )

  # 终局后拼接轨迹，为已经淘汰的席位也保留本队最终回报。
  def finish(self, absolute_winner, quiet_draw_fraction=None):
    obs, ids, lengths, environments, seats, indices, logprobs, behavior, outcomes = zip(
      *self.chunks
    )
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
      self.frame_lengths = [len(frame) for frame in environments]
    if quiet_draw_fraction is not None:
      self.quiet_draw_fraction = quiet_draw_fraction[env]
      self.quiet_draw_prediction = self.outcome_probs[:, 3].copy()
      self.outcome_probs = self.outcome_probs[:, :3].copy()
    self.chunks.clear()

  def __len__(self):
    return len(self.indices)

  def inputs(self, rows, device):
    selected = subset_observation(self.obs, rows)
    obs = tensor_observation(selected, device)
    if "quiet_draw_cap" in selected:
      obs["quiet_draw_cap"] = torch.from_numpy(selected["quiet_draw_cap"]).to(device)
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
    self.stages = dict.fromkeys(
      (
        "setup_reset",
        "observe",
        "observation_packing",
        "legal_generation",
        "legal_packing",
        "h2d",
        "learner_forward",
        "learner_sample",
        "d2h",
        "teacher_or_opponent",
        "batch_step",
        "record",
        "other",
      ),
      0.0,
    )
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
      "rank": rank,
      "plies": plies,
      "collect_seconds": self.previous - self.started,
      "post_collective_seconds": self.collective_seconds,
      "stage_seconds": self.stages,
      "ticks_by_active_games": {
        str(active): ticks for active, ticks in enumerate(self.active_ticks) if ticks
      },
    }


def _sample_rollout(
  logits,
  legal_tensor,
  legal,
  outcome_logits,
  track_behavior,
  quiet_draw_prediction=None,
  *,
  profile=None,
):
  outcome = F.softmax(outcome_logits, dim=1) if outcome_logits is not None else None
  if quiet_draw_prediction is not None:
    outcome = torch.cat((outcome, quiet_draw_prediction[:, None]), dim=1)
  moves, local, log_prob = sample_actions(logits, legal_tensor)
  behavior = F.log_softmax(logits, dim=1) if track_behavior else None
  if not logits.is_cuda:
    result = (
      moves.cpu().numpy(),
      local.cpu().numpy(),
      log_prob.cpu().numpy(),
      None if behavior is None else behavior[legal_tensor >= 0].cpu().numpy(),
      None if outcome is None else outcome.cpu().numpy(),
    )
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


def assign_opponents(config, rng):
  opponents = rng.permutation(config.envs)[: round(config.envs * config.greedy_fraction)]
  slots = np.arange(len(opponents))
  teams = np.full(config.envs, -1)
  teams[opponents] = (slots + rng.integers(2)) % 2
  pool_slots = np.full(config.envs, -1)
  if config.opponent_pool:
    pool_slots[opponents] = (slots // 2) % len(config.opponent_pool)
  return opponents, teams, pool_slots


def training_forward(model, observation, legal, config, **kwargs):
  if config.precision == "fp32":
    return model(observation, legal, **kwargs)
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    outputs = model(observation, legal, **kwargs)
  return tuple(output.float() for output in outputs)


def collect(
  model,
  config,
  rng,
  device,
  imitation=False,
  deadline=None,
  opponent=None,
  setup=None,
  teacher=None,
  profile=None,
  opponent_pool=(),
):
  """Freeze one policy for one batch of complete games, with no mid-episode resets."""
  if config.cuda_judge_library:
    from junqi.gpu_collection import collect_gpu

    return collect_gpu(model, config, rng, device, deadline, setup, sys.modules[__name__])

  opponent = opponent if opponent is not None else make_policy(config.opponent, device=device)
  if imitation and teacher is None:
    teacher = make_policy(config.teacher, device=device)
  # 一轮固定采样策略，整批棋局结束后再更新网络。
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
  opponents, opponent_team, pool_slots = assign_opponents(config, rng)
  policies = opponent_pool or (opponent,)
  rollout = Rollout()
  collisions = np.zeros(config.envs, dtype=np.int32) if config.quiet_draw_penalty else None
  environments = np.arange(config.envs)
  use_remaining_pieces = config.quiet_draw_penalty_basis == "remaining-pieces"
  plies = 0
  actions = np.empty(config.envs, dtype=np.int32)
  model.eval()
  if profile is not None:
    profile.mark("setup_reset")

  with torch.inference_mode():
    others = (teacher,) if imitation else policies
    history_limit = max(
      config.history_limit, *(getattr(other, "history_length", 0) for other in others)
    )
    while True:
      check_deadline(deadline)
      if profile is not None:
        profile.mark("other")
      obs = batch.observe(history_limit=history_limit, canonical=True)
      if profile is not None:
        profile.mark("observe")
      if config.architecture == "ataraxos" and "piece_support" not in obs:
        raise RuntimeError("Ataraxos training requires the rebuilt Junqi engine with piece_support")
      if config.use_capture_counts and "capture_counts" not in obs:
        raise RuntimeError(
          "Ataraxos training requires the rebuilt Junqi engine with capture_counts"
        )
      global_features = obs["global"]
      active = global_features[:, 4] == 0
      if collisions is not None:
        if use_remaining_pieces:
          pieces = np.count_nonzero(obs["cells"][:, :, 1] >= 0, axis=1)
          cap = pieces.astype(np.float32) / INITIAL_PIECES
        else:
          limit = config.quiet_draw_collision_limit
          cap = (np.maximum(limit - collisions, 0) / limit).astype(np.float32)
        obs["quiet_draw_cap"] = cap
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

      for index, policy in enumerate(policies) if len(opponent_rows) else ():
        rows = opponent_rows[pool_slots[opponent_rows] == index] if opponent_pool else opponent_rows
        if not len(rows):
          continue
        opponent_obs = subset_observation(obs, rows)
        if profile is not None:
          profile.mark("observation_packing")
        opponent_ids, opponent_offsets = subset_legal(ids, offsets, rows)
        if profile is not None:
          profile.mark("legal_packing")
        actions[rows] = policy(opponent_obs, opponent_ids, opponent_offsets, rng)
        if profile is not None:
          profile.mark("teacher_or_opponent")

      if len(learner_rows):
        all_learner = len(learner_rows) == config.envs
        learner_obs = (
          obs
          if all_learner and history_limit == config.history_limit
          else subset_observation(obs, learner_rows)
        )
        if history_limit != config.history_limit:
          start = history_limit - config.history_limit
          learner_obs["history"] = learner_obs["history"][:, start:].copy()
          learner_obs["global"][:, 10] = np.minimum(
            learner_obs["global"][:, 10], config.history_limit
          )
        if profile is not None:
          profile.mark("observation_packing")
        learner_ids, learner_offsets = (
          (ids, offsets) if all_learner else subset_legal(ids, offsets, learner_rows)
        )
        legal = pad_legal(learner_ids, learner_offsets)
        if profile is not None:
          profile.mark("legal_packing")
        behavior = None
        outcome_probs = None
        if imitation:
          teacher_obs = (
            subset_observation(obs, learner_rows)
            if history_limit != config.history_limit
            else learner_obs
          )
          selected = teacher(teacher_obs, learner_ids, learner_offsets, rng)
          indices = np.argmax(legal == selected[:, None], axis=1)
          logprobs = np.zeros(len(indices), dtype=np.float32)
          if profile is not None:
            profile.mark("teacher_or_opponent")
        else:
          host_inputs = tensor_observation(
            learner_obs, "cpu", include_capture_counts=config.use_capture_counts
          )
          host_legal = torch.from_numpy(legal)
          if profile is not None:
            profile.mark("observation_packing")
          inputs = {key: value.to(device, non_blocking=True) for key, value in host_inputs.items()}
          legal_tensor = host_legal.to(device, non_blocking=True)
          if collisions is not None:
            inputs["quiet_draw_cap"] = torch.from_numpy(learner_obs["quiet_draw_cap"]).to(device)
          if profile is not None:
            profile.mark(
              "h2d" if device.type == "cuda" else "observation_packing",
              synchronize=True,
            )
          outcome_logits = None
          quiet_prediction = None
          if collisions is not None:
            logits, outcome_logits, quiet_value = training_forward(
              model, inputs, legal_tensor, config, return_quiet_draw_value=True
            )
            quiet_prediction = quiet_value.clamp_min(0).minimum(inputs["quiet_draw_cap"])
          elif config.architecture == "ataraxos":
            logits, outcome_logits = training_forward(
              model, inputs, legal_tensor, config, return_outcome_logits=True
            )
          else:
            logits, _ = training_forward(model, inputs, legal_tensor, config)
          if profile is not None:
            profile.mark("learner_forward", synchronize=True)
          selected, indices, logprobs, behavior, outcome_probs = _sample_rollout(
            logits,
            legal_tensor,
            legal,
            outcome_logits,
            config.target_kl > 0,
            quiet_prediction,
            profile=profile,
          )
        actions[learner_rows] = selected
        if not config.use_capture_counts and "capture_counts" in learner_obs:
          # 教师或冻结对手仍读取完整观测，旧学员只保留自身训练所需的字段。
          learner_obs = {
            key: value for key, value in learner_obs.items() if key != "capture_counts"
          }
        rollout.add(
          learner_obs,
          learner_ids,
          learner_offsets,
          learner_rows,
          seats[learner_rows],
          indices,
          logprobs,
          behavior,
          outcome_probs,
        )
        if profile is not None:
          profile.mark("record")
      if profile is not None:
        profile.mark("other")
      if collisions is not None:
        occupied = obs["cells"][environments, actions % CELLS, 1] >= 0
        collisions += active & (actions >= 0) & occupied
      batch.step(actions, canonical=True)
      if profile is not None:
        profile.mark("batch_step")
      advanced = int(active.sum())
      plies += advanced
      if profile is not None:
        profile.active_ticks[advanced] += 1

  if profile is not None:
    profile.mark("other")
  quiet_fraction = None
  if collisions is not None:
    quiet_draw = (winner < 0) & (global_features[:, 3] == QUIET_LIMIT)
    quiet_fraction = cap * quiet_draw
  rollout.finish(winner, quiet_fraction)
  if profile is not None:
    profile.mark("record")
  stats = {
    "games": config.envs,
    "plies": plies,
    "samples": len(rollout),
    "draws": int(np.count_nonzero(winner < 0)),
  }
  if collisions is not None:
    stats.update(
      collisions=int(collisions.sum()),
      quiet_draws=int(np.count_nonzero(quiet_draw)),
      zero_collision_quiet_draws=int(np.count_nonzero(quiet_draw & (collisions == 0))),
      penalized_quiet_draws=int(np.count_nonzero(quiet_fraction > 0)),
    )
    if use_remaining_pieces:
      stats["quiet_draw_remaining_pieces"] = int(pieces[quiet_draw].sum())
    else:
      limit = config.quiet_draw_collision_limit
      stats["quiet_draw_deficit"] = int(np.maximum(limit - collisions[quiet_draw], 0).sum())
  if len(opponents) and not imitation:
    versus_opponent = winner[opponents]
    stats["opponent"] = "pool" if opponent_pool else config.opponent
    stats["opponent_games"] = len(opponents)
    stats["opponent_wins"] = int(
      np.count_nonzero((versus_opponent >= 0) & (versus_opponent != opponent_team[opponents]))
    )
    stats["opponent_draws"] = int(np.count_nonzero(versus_opponent < 0))
    if opponent_pool:
      stats["opponent_pool"] = list(config.opponent_pool)
      for index in range(len(opponent_pool)):
        rows = pool_slots == index
        results = winner[rows]
        games = len(results)
        wins = int(np.count_nonzero((results >= 0) & (results != opponent_team[rows])))
        draws = int(np.count_nonzero(results < 0))
        stats.update(
          {
            f"opponent_{index}_games": games,
            f"opponent_{index}_wins": wins,
            f"opponent_{index}_draws": draws,
            f"opponent_{index}_losses": games - wins - draws,
          }
        )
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
    (
      advantages.sum(dtype=np.float64),
      np.square(advantages, dtype=np.float64).sum(),
      len(advantages),
    ),
    dist.ReduceOp.SUM,
  )
  mean = total / count
  std = math.sqrt(max(squared / count - mean * mean, 0.0))
  return (advantages - mean) / max(std, 1e-6)


def ataraxos_returns(rollout, quiet_draw_penalty=0.0):
  """Bootstrap from the next decision of the same seat, or the terminal team outcome."""
  value_target = np.eye(3, dtype=np.float32)[rollout.targets.astype(np.intp) + 1]
  size = int(rollout.trajectories.max()) + 1
  next_index = np.full(size, -1, dtype=np.intp)
  predicted = rollout.outcome_probs[:, 2] - rollout.outcome_probs[:, 0]
  scalar_return = rollout.targets.copy()
  quiet_target = None
  if quiet_draw_penalty:
    predicted -= quiet_draw_penalty * rollout.quiet_draw_prediction
    scalar_return -= quiet_draw_penalty * rollout.quiet_draw_fraction
    quiet_target = rollout.quiet_draw_fraction.copy()
    # 保持 NumPy 1 和 2 各自与标量递推一致的运算精度。
    quiet_dtype = (np.float32(0) * 0.2).dtype
  # 每帧内每局至多有一个决策，按帧反向处理仍只查询同席位的后继状态。
  end = len(scalar_return)
  frames = getattr(rollout, "frame_lengths", None)
  if frames is None:
    frames = np.ones(end, dtype=np.intp)
  for length in reversed(frames):
    start = end - length
    trajectories = rollout.trajectories[start:end]
    successor = next_index[trajectories]
    has_successor = successor >= 0
    rows = np.flatnonzero(has_successor) + start
    successor = successor[has_successor]
    value_target[rows] = 0.2 * rollout.outcome_probs[successor] + 0.8 * value_target[successor]
    scalar_return[rows] = 0.5 * (predicted[successor] + scalar_return[successor])
    if quiet_target is not None:
      forecast = rollout.quiet_draw_prediction[successor].astype(quiet_dtype, copy=False)
      future = quiet_target[successor].astype(quiet_dtype, copy=False)
      quiet_target[rows] = 0.2 * forecast + 0.8 * future
    next_index[trajectories] = np.arange(start, end)
    end = start
  advantages = scalar_return - predicted
  if quiet_target is None:
    return advantages, value_target
  return advantages, value_target, quiet_target


def ataraxos_training_rows(advantages, quantile, workers):
  magnitudes = np.abs(advantages)
  if workers.size == 1:
    threshold = float(np.quantile(magnitudes, quantile))
  else:
    (size,) = workers.reduce((len(magnitudes),), dist.ReduceOp.MAX, torch.int64)
    padded = torch.full((size,), -1.0, device=workers.device, dtype=torch.float32)
    padded[: len(magnitudes)] = torch.from_numpy(magnitudes).to(workers.device)
    gathered = [torch.empty_like(padded) for _ in range(workers.size)]
    dist.all_gather(gathered, padded)
    samples = torch.cat(gathered)
    threshold = float(torch.quantile(samples[samples >= 0], quantile))
  return np.flatnonzero(magnitudes >= max(0.01, threshold))


def source_uniform_log_prior(legal, dtype):
  # Equal probability for each movable piece, then uniform over its legal destinations.
  valid = legal >= 0
  sources = legal.clamp_min(0).long() // CELLS
  counts = torch.zeros((len(legal), CELLS), device=legal.device, dtype=dtype)
  counts.scatter_add_(1, sources, valid.to(dtype))
  return (
    -(counts > 0).sum(1, keepdim=True).clamp_min(1).log()
    - counts.gather(1, sources).clamp_min(1).log()
  )


def behavior_logprobs(rollout, rows, legal, device):
  packed, offsets = subset_legal(rollout.behavior, rollout.offsets, rows)
  columns = np.arange(len(packed)) - np.repeat(offsets[:-1], np.diff(offsets))
  result = np.zeros(legal.shape, dtype=np.float32)
  result[np.repeat(np.arange(len(rows)), np.diff(offsets)), columns] = packed
  return torch.from_numpy(result).to(device)


def anneal(initial, final, horizon, update):
  return initial + (final - initial) * min((update - 1) / horizon, 1.0) if horizon else initial


def optimize(
  model, learner, optimizer, rollout, config, rng, workers, update, imitation=False, deadline=None
):
  device = workers.device
  categorical = config.architecture == "ataraxos"
  rows_for_training = np.arange(len(rollout))
  damping = anneal(config.damping, config.damping_end, config.damping_updates, update)
  lr = anneal(config.lr, config.lr_end, config.lr_decay_updates, update)
  for group in optimizer.param_groups:
    group["lr"] = lr
  if not imitation:
    if categorical:
      returns = ataraxos_returns(rollout, config.quiet_draw_penalty)
      advantages, value_target = returns[:2]
      quiet_target = returns[2] if config.quiet_draw_penalty else None
      rows_for_training = ataraxos_training_rows(advantages, config.advantage_quantile, workers)
    else:
      advantages = estimate_advantages(model, rollout, config.minibatch, device, workers)
  (common_samples,) = workers.reduce((len(rows_for_training),), dist.ReduceOp.MIN, torch.int64)
  stats = {"used_samples": common_samples * workers.size, "lr": lr, "damping": damping}
  if not common_samples:
    return {**stats, "skipped_update": True}
  # 各 rank 使用相同样本数和优化批次数，保证 DDP 集合通信顺序一致。
  learner.train()
  losses = []
  for _ in range(config.epochs):
    # A rank with extra games contributes a uniform subset each epoch so
    # every rank executes the same number and size of optimizer batches.
    indices = rng.permutation(rows_for_training)[:common_samples]
    for start in range(0, len(indices), config.minibatch):
      check_deadline(deadline)
      rows = indices[start : start + config.minibatch]
      obs, legal = rollout.inputs(rows, device)
      actions = torch.from_numpy(rollout.indices[rows]).long().to(device)
      if categorical:
        if config.quiet_draw_penalty:
          logits, values, quiet_value = training_forward(
            learner, obs, legal, config, return_quiet_draw_value=True
          )
          quiet_loss = F.mse_loss(quiet_value, torch.from_numpy(quiet_target[rows]).to(device))
        else:
          logits, values = training_forward(learner, obs, legal, config, return_outcome_logits=True)
        if imitation:
          target = F.one_hot(torch.from_numpy(rollout.targets[rows]).long().to(device) + 1, 3)
        else:
          target = torch.from_numpy(value_target[rows]).to(device)
        value_loss = -(target * F.log_softmax(values, dim=1)).sum(dim=1).mean()
      else:
        target = torch.from_numpy(rollout.targets[rows]).to(device)
        logits, values = training_forward(learner, obs, legal, config)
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
        if config.quiet_draw_penalty:
          loss = loss + quiet_loss
        if damping > 0:
          log_prior = source_uniform_log_prior(legal, probs.dtype)
          loss = loss + damping * (probs * (finite_logprobs - log_prior)).sum(1).mean()
      if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.267 if categorical else 1.0)
      optimizer.step()
      losses.append(
        torch.stack(
          (
            policy_loss.detach(),
            value_loss.detach(),
            entropy.detach(),
            divergence.detach(),
            kl_behavior.detach(),
          )
        )
      )

  average = torch.stack(losses).mean(0).cpu().tolist()
  total = workers.reduce(average, dist.ReduceOp.SUM)
  metrics = dict(
    zip(
      ("policy_loss", "value_loss", "entropy", "approx_kl", "behavior_kl"),
      (value / workers.size for value in total),
    )
  )
  return {**metrics, **stats}


def validate_config(config, args):
  device = torch.device(getattr(args, "device", "cpu"))
  if config.precision not in ("fp32", "bf16"):
    raise ValueError("precision must be fp32 or bf16")
  if config.precision == "bf16" and (
    config.architecture != "ataraxos"
    or device.type != "cuda"
    or not torch.cuda.is_bf16_supported(including_emulation=False)
  ):
    raise ValueError("bf16 requires Ataraxos on a CUDA GPU with native BF16 support")
  if config.fused_adam and device.type != "cuda":
    raise ValueError("fused Adam requires CUDA")
  if type(config.use_capture_counts) is not bool:
    raise ValueError("use_capture_counts must be a boolean")
  if config.use_capture_counts and config.architecture != "ataraxos":
    raise ValueError("capture counts require the Ataraxos move network")
  if config.quiet_draw_penalty_basis not in ("collisions", "remaining-pieces"):
    raise ValueError("quiet-draw penalty basis must be collisions or remaining-pieces")
  if not 0 <= config.quiet_draw_penalty <= 1 or config.quiet_draw_collision_limit < 1:
    raise ValueError("quiet-draw penalty must be in [0, 1] and collision limit must be positive")
  if config.quiet_draw_penalty and (config.architecture != "ataraxos" or config.imitation_updates):
    raise ValueError("quiet-draw penalty requires Ataraxos PPO without imitation")
  if config.cuda_judge_library and (
    device.type != "cuda"
    or not config.setup_policy
    or config.random_setup_fraction
    or config.greedy_fraction
    or config.imitation_updates
    or config.architecture != "ataraxos"
    or config.quiet_draw_penalty_basis != "remaining-pieces"
    or not config.quiet_draw_penalty
  ):
    raise ValueError("CUDA judge requires human setups and pure Ataraxos self-play")
  if config.cuda_judge_library and not Path(config.cuda_judge_library).is_file():
    raise ValueError(f"CUDA judge library not found: {config.cuda_judge_library}")
  if config.cuda_judge_library and getattr(args, "profile_rollout_updates", 0):
    raise ValueError("rollout stage profiling currently requires the CPU judge")
  if config.envs < 1 or config.width < 8 or config.history_limit < 0:
    raise ValueError("envs, width and history-limit must be at least 1, 8 and 0 respectively")
  if config.history_limit > MAX_HISTORY:
    raise ValueError(f"history-limit is capped at {MAX_HISTORY}")
  if config.architecture not in ("graph", "ataraxos"):
    raise ValueError("architecture must be graph or ataraxos")
  if config.architecture == "ataraxos" and (
    config.transformer_depth < 1
    or config.transformer_heads < 1
    or config.width % config.transformer_heads
    or not config.history_limit
  ):
    raise ValueError(
      "ataraxos requires positive depth, heads and history, and width divisible by heads"
    )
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
  if config.opponent_pool:
    if config.opponent != Config.opponent:
      raise ValueError("use either --opponent or --opponent-pool")
    paths = [Path(path).resolve() for path in config.opponent_pool]
    if len(set(paths)) != len(paths) or any(not path.is_file() for path in paths):
      raise ValueError("opponent pool must contain distinct existing checkpoints")
    games = round(config.envs * config.greedy_fraction)
    if not games or games % (2 * len(paths)):
      raise ValueError("frozen games per worker must divide evenly across pool members and teams")
  if config.minibatch < 1 or config.epochs < 1 or config.seed < 0:
    raise ValueError("minibatch and epochs must be positive, and seed nonnegative")
  if (
    not math.isfinite(config.lr)
    or config.lr <= 0
    or not 0 < config.clip < 1
    or not math.isfinite(config.entropy)
    or config.entropy < 0
  ):
    raise ValueError("invalid optimizer hyperparameters")
  if not all(
    math.isfinite(value) and value >= 0
    for value in (config.damping, config.damping_end, config.target_kl)
  ):
    raise ValueError("damping, damping-end and target-kl must be finite and nonnegative")
  if (
    min(config.damping_updates, config.lr_decay_updates) < 0
    or not math.isfinite(config.lr_end)
    or config.lr_end <= 0
  ):
    raise ValueError("invalid annealing schedule")
  if args.updates < 0:
    raise ValueError("updates must be nonnegative")
  if min(getattr(args, "profile_rollout_updates", 0), getattr(args, "profile_rollout_skip", 0)) < 0:
    raise ValueError("profile rollout updates and skip must be nonnegative")
  if args.checkpoint_every < 1 or getattr(args, "latest_every", 1) < 1 or args.threads < 1:
    raise ValueError("checkpoint-every, latest-every and threads must be positive")
  if args.max_seconds is not None and (
    not math.isfinite(args.max_seconds) or args.max_seconds <= 0
  ):
    raise ValueError("max-seconds must be finite and positive")


def resolved_config(args, saved, warm=None):
  settings = asdict(Config())
  source_architecture = (
    warm["model_config"].get("architecture", "graph")
    if warm is not None
    else getattr(args, "architecture", None)
  )
  if saved is None and source_architecture == "ataraxos":
    settings.update(
      width=384,
      history_limit=DEFAULT_ATARAXOS_HISTORY,
      minibatch=64,
      epochs=1,
      lr=1e-4,
      lr_end=5e-6,
      entropy=0.0,
      target_kl=0.1,
      damping=0.05,
      use_capture_counts=True,
    )
  if saved is not None:
    settings.update(saved["config"])
    if settings["use_capture_counts"] != saved["model_config"].get("use_capture_counts", False):
      raise ValueError("resume has inconsistent capture-count configuration")
  elif warm is not None:
    model = warm["model_config"]
    settings.update(
      width=model["width"],
      history_limit=model["history_length"],
      architecture=model.get("architecture", "graph"),
      transformer_depth=model.get("depth", 8),
      transformer_heads=model.get("heads", 8),
      use_capture_counts=model.get("use_capture_counts", False),
    )
  for field in fields(Config):
    override = getattr(args, field.name, None)
    if override is None:
      continue
    if field.name == "opponent_pool":
      override = tuple(override)
    retuned = getattr(args, "retune_batches", False) and field.name in (
      "envs",
      "minibatch",
      "cuda_judge_library",
    )
    if saved is not None and override != settings[field.name] and not retuned:
      raise ValueError(f"resume would change {field.name}")
    settings[field.name] = override
  fork_opponent = getattr(args, "fork_opponent", None)
  if fork_opponent is not None:
    if saved is None or saved["update"] < settings["imitation_updates"]:
      raise ValueError("fork-opponent requires a checkpoint at or after the end of imitation")
    settings["opponent"] = fork_opponent
    settings["opponent_pool"] = ()
  config = Config(**settings)
  validate_config(config, args)
  if warm is not None:
    source_model = dict(warm["model_config"])
    target_model = move_config(config)
    source_counts = source_model.pop("use_capture_counts", False)
    target_model.pop("use_capture_counts", None)
    if source_model != target_model or (source_counts and not config.use_capture_counts):
      raise ValueError("warm-start architecture must match the source checkpoint")
  return config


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
    raise ValueError(
      "output contains a checkpoint; resume latest.pt or choose a new output directory"
    )

  torch.set_num_threads(args.threads)
  seed = (
    config.seed
    if workers.rank == 0
    else int(np.random.SeedSequence([config.seed, workers.rank]).generate_state(1)[0])
  )
  rng = np.random.default_rng(seed)
  torch.manual_seed(seed)
  network = move_config(config)
  if config.quiet_draw_penalty:
    network.pop("architecture")
    model = _AtaraxosQuietDrawNet(**network).to(device)
  else:
    model = make_move_network(**network).to(device)
  if saved is not None:
    model.load_state_dict(saved["model"])
  elif warm is not None:
    weights = warm["model"]
    if config.use_capture_counts and not warm["model_config"].get("use_capture_counts", False):
      # 保留旧网络所有参数，只为新增投影补上模型构造时的零权重。
      projection = "capture_count_projection.weight"
      if projection in weights:
        raise ValueError("warm-start checkpoint has inconsistent capture-count weights")
      weights = {**weights, projection: model.capture_count_projection.weight.detach()}
    model.load_state_dict(weights)
  if config.quiet_draw_penalty:
    model.quiet_draw_value = torch.nn.Linear(config.width + 1, 1, device=device)
    torch.nn.init.zeros_(model.quiet_draw_value.weight)
    torch.nn.init.zeros_(model.quiet_draw_value.bias)
    if saved is not None:
      model.quiet_draw_value.load_state_dict(saved["quiet_draw_value"])
  learner = (
    DistributedDataParallel(
      model,
      device_ids=[device.index] if device.type == "cuda" else None,
      broadcast_buffers=False,
      find_unused_parameters=config.history_limit == 0,
      gradient_as_bucket_view=config.architecture == "ataraxos",
    )
    if workers.size > 1
    else model
  )
  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, fused=config.fused_adam or None)
  update, plies = 0, 0
  # 教师和对手均使用统一接口，由策略自身声明历史长度。
  opponent = make_policy(config.opponent, device=device)
  opponent_pool = tuple(make_policy(path, device=device) for path in config.opponent_pool)
  teacher = make_policy(config.teacher, device=device) if config.imitation_updates else None
  setup = None
  if config.setup_policy:
    from junqi.agent import load_setup_policy

    setup = load_setup_policy(config.setup_policy, device)

  # 恢复延续 Adam、更新编号和每个 rank 的随机序列。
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
        (output / "warm-start.json").write_text(
          json.dumps(
            {
              "source": str(Path(warm_path)),
              "source_update": warm["update"],
              "source_plies": warm["plies"],
            },
            indent=2,
          )
          + "\n",
          encoding="utf-8",
        )

  if workers.rank == 0 and fork_opponent is not None:
    (output / "fork.json").write_text(
      json.dumps(
        {
          "source": str(Path(args.resume)),
          "update": update,
          "total_plies": plies,
          "previous_opponent": saved["config"]["opponent"],
          "opponent": config.opponent,
        },
        indent=2,
      )
      + "\n",
      encoding="utf-8",
    )

  last_saved = update
  limit = update + args.updates if args.updates else None
  deadline = None if args.max_seconds is None else time.monotonic() + args.max_seconds
  # 性能分析会同步 CUDA，只在指定轮次启用。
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
    before_rollout = (
      rng_state(rng, device) if deadline is not None and update != last_saved else None
    )
    profile = RolloutProfile(device, config.envs) if profile_start <= index < profile_end else None
    if workers.size > 1:
      # A rank may reach its collection deadline before its peers. Agree
      # collectively before entering DDP backward or checkpoint gathers.
      expired = 0
      try:
        rollout, stats = collect(
          model,
          config,
          rng,
          device,
          imitation,
          deadline,
          opponent,
          setup,
          teacher,
          profile,
          opponent_pool,
        )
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
      metrics = optimize(model, learner, optimizer, rollout, config, rng, workers, index, imitation)
    else:
      try:
        rollout, stats = collect(
          model,
          config,
          rng,
          device,
          imitation,
          deadline,
          opponent,
          setup,
          teacher,
          profile,
          opponent_pool,
        )
        sampled = time.monotonic()
        # A complete update must be checkpointable even if optimization
        # finishes slightly past the rollout time budget.
        metrics = optimize(
          model, learner, optimizer, rollout, config, rng, workers, index, imitation
        )
      except TimeBudgetReached:
        if before_rollout is not None:
          restore_rng(before_rollout, rng, device)
        print(json.dumps({"status": "time_budget", "last_update": index - 1}), flush=True)
        break
    finished = time.monotonic()
    elapsed, collection = workers.reduce((finished - started, sampled - started), dist.ReduceOp.MAX)
    if profile is not None:
      rank_profiles = workers.gather(profile.result(workers.rank, stats["plies"]))
    keys = [key for key, value in stats.items() if isinstance(value, int)]
    stats.update(
      zip(keys, workers.reduce([stats[key] for key in keys], dist.ReduceOp.SUM, torch.int64))
    )
    if config.quiet_draw_penalty:
      if config.quiet_draw_penalty_basis == "remaining-pieces":
        fraction = stats["quiet_draw_remaining_pieces"] / INITIAL_PIECES
      else:
        stats["quiet_draw_collision_limit"] = config.quiet_draw_collision_limit
        fraction = stats["quiet_draw_deficit"] / config.quiet_draw_collision_limit
      stats.update(
        quiet_draw_penalty=config.quiet_draw_penalty,
        quiet_draw_penalty_basis=config.quiet_draw_penalty_basis,
        quiet_draw_penalty_sum=config.quiet_draw_penalty * fraction,
      )
    plies += stats["plies"]
    update = index
    snapshot = output / f"checkpoint_{index:04d}.pt" if index % args.checkpoint_every == 0 else None
    if workers.rank == 0:
      row = {
        "update": index,
        "stage": "imitation" if imitation else "ppo",
        "world_size": workers.size,
        "total_plies": plies,
        **stats,
        **metrics,
        "rollout_seconds": collection,
        "optimize_seconds": elapsed - collection,
        "plies_per_second": stats["plies"] / elapsed,
      }
      if profile is not None:
        row["rollout_profile"] = {"clock": profile.clock, "ranks": rank_profiles}
      line = json.dumps(row, allow_nan=False)
      with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    if snapshot is not None or index % latest_every == 0 or index == limit:
      save_progress(
        model,
        optimizer,
        config,
        rng,
        workers,
        update,
        plies,
        latest,
        snapshot,
        snapshot_weights_only,
      )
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
  parser.add_argument(
    "--fork-opponent",
    choices=HEURISTICS,
    help="change only the PPO opponent in a new run from --resume",
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--retune-batches",
    action="store_true",
    help="allow changing rollout batch, PPO minibatch and judge on resume",
  )
  parser.add_argument("--threads", type=int, default=2)
  parser.add_argument(
    "--updates", type=int, default=8, help="additional complete-game updates, 0 for unlimited"
  )
  parser.add_argument("--max-seconds", type=float, help="soft wall-clock cap")
  parser.add_argument(
    "--profile-rollout-updates",
    type=int,
    default=0,
    help="add per-rank rollout stages to metrics, synchronizing CUDA in profiled updates",
  )
  parser.add_argument(
    "--profile-rollout-skip",
    type=int,
    default=0,
    help="complete this many updates before starting rollout profiling",
  )
  parser.add_argument("--checkpoint-every", type=int, default=1)
  parser.add_argument(
    "--latest-every",
    type=int,
    default=1,
    help="refresh the resumable checkpoint every N updates",
  )
  parser.add_argument(
    "--snapshot-weights-only",
    action="store_true",
    help="omit optimizer and RNG from numbered snapshots; latest.pt remains resumable",
  )
  parser.add_argument(
    "--stop-file", type=Path, help="stop cleanly after the current update when this file exists"
  )
  defaults = Config()
  for field in fields(Config):
    if field.name == "opponent_pool":
      parser.add_argument(
        "--opponent-pool",
        nargs="+",
        metavar="CHECKPOINT",
        help="evenly assign frozen games across checkpoints and teams",
      )
      continue
    if field.name == "fused_adam":
      parser.add_argument("--fused-adam", action=argparse.BooleanOptionalAction, default=None)
      continue
    if field.name == "use_capture_counts":
      parser.add_argument(
        "--capture-counts",
        dest=field.name,
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use per-piece capture counts (default on for new Ataraxos training)",
      )
      continue
    default = getattr(defaults, field.name)
    default_help = (
      f"{default} (graph) or {DEFAULT_ATARAXOS_HISTORY} (Ataraxos, up to {MAX_HISTORY})"
      if field.name == "history_limit"
      else default
    )
    parser.add_argument(
      f"--{field.name.replace('_', '-')}",
      type=type(default),
      help=f"fresh-run default {default_help}. Inherited on resume.",
    )
  return parser.parse_args()


if __name__ == "__main__":
  run(parse_args())
