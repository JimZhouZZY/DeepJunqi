"""Ataraxos/PPO self-play trainer for the GPU-resident two-dark engine."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from utils.cuda_two_rollout import CudaTwoBatch

from .two_dark import CELLS, random_layouts
from .two_dark_networks import AtaraxosTwoMoveNet


@dataclass(frozen=True)
class Config:
  envs: int = 128
  max_plies: int = 1000
  train_every_per_player: int = 101
  history_limit: int = 32
  width: int = 384
  depth: int = 8
  heads: int = 8
  minibatch: int = 384
  epochs: int = 1
  lr_coef: float = 0.5
  lr_ceil: float = 1e-4
  lr_decay_power: float = 1.1
  lr_floor: float = 5e-6
  entropy: float = 0.0
  clip: float = 0.2
  value_weight: float = 1.0
  kl_coef: float = 0.1
  temperature_coef: float = 0.05
  temperature_ceil: float = 0.1
  temperature_decay: float = 0.3
  temperature_floor: float = 0.001
  td_lambda: float = 0.8
  gae_lambda: float = 0.5
  advantage_quantile: float = 0.75
  advantage_threshold: float = 0.01
  grad_clip: float = 0.267
  ema_decay: float = 0.999
  uniform_magnet: bool = True
  opponent_checkpoint: str | None = None
  opponent_fraction: float = 0.5
  seed: int = 20261121
  layout_library: str | None = None


def _device():
  local_rank = int(os.environ.get("LOCAL_RANK", 0))
  torch.cuda.set_device(local_rank)
  return torch.device("cuda", local_rank)


def _load_library(path):
  if path is None:
    return None
  data = np.load(path, allow_pickle=False)
  layouts = np.asarray(data["layouts"], dtype=np.uint8)
  if layouts.ndim != 3 or layouts.shape[1:] != (2, 25) or not len(layouts):
    raise ValueError("layout library must contain layouts shaped [N, 2, 25]")
  return layouts


def _layouts(config, rank, library, update, count=None, salt=0):
  count = config.envs if count is None else int(count)
  rng = np.random.default_rng(config.seed + rank * 100003 + update * 1000003 + salt)
  if library is None:
    return np.asarray([random_layouts(int(rng.integers(1 << 62))) for _ in range(count)], dtype=np.uint8)
  rows = rng.integers(len(library), size=count)
  return library[rows].copy()


def _assign_opponents(config, rank, update, count, indices=None):
  indices = np.arange(count, dtype=np.int32) if indices is None else np.asarray(indices, dtype=np.int32)
  result = np.full(len(indices), -1, dtype=np.int32)
  if config.opponent_checkpoint is None or config.opponent_fraction <= 0:
    return result
  rng = np.random.default_rng(config.seed + rank * 100003 + update * 1000003 + 17)
  selected = rng.permutation(len(indices))[: round(len(indices) * config.opponent_fraction)]
  result[selected] = (np.arange(len(selected), dtype=np.int32) + int(rng.integers(2))) % 2
  return result


def _anneal(initial, final, horizon, update):
  if not horizon:
    return initial
  return initial + (final - initial) * min((update - 1) / horizon, 1.0)


def _power_schedule(coef, update, decay, ceiling, floor):
  value = coef / (max(1, update) ** decay)
  return min(max(value, floor), ceiling)


def _uniform_log_prior(legal, dtype):
  """Ataraxos' uniform magnet over the currently legal actions."""
  valid = legal >= 0
  count = valid.sum(1, keepdim=True).to(dtype).clamp_min(1)
  return -count.log().expand_as(legal)


def _source_uniform_log_prior(legal, dtype):
  """Junqi adaptation with equal mass per movable source and destination."""
  valid = legal >= 0
  sources = legal.clamp_min(0).long() // CELLS
  counts = torch.zeros((len(legal), CELLS), device=legal.device, dtype=dtype)
  counts.scatter_add_(1, sources, valid.to(dtype))
  return (
    -(counts > 0).sum(1, keepdim=True).clamp_min(1).log()
    - counts.gather(1, sources).clamp_min(1).log()
  )


def _td_lambda_gae(outcomes, outcome_probs, trajectories, game_done, td_lambda, gae_lambda):
  """Reproduce Ataraxos' categorical TD(lambda) and scalar GAE targets.

  Rows arrive in rollout order, so the same-seat transitions are interleaved.
  Sorting by trajectory makes the recurrence a short vectorized scan over
  trajectories instead of a Python-style loop over every stored transition.
  """
  if not torch.is_tensor(trajectories):
    trajectories = torch.as_tensor(trajectories, device=outcomes.device, dtype=torch.long)
  else:
    trajectories = trajectories.to(device=outcomes.device, dtype=torch.long)
  size = len(outcomes)
  if size == 0:
    return outcomes, outcome_probs
  order = torch.argsort(trajectories, stable=True)
  sorted_trajectories = trajectories[order]
  sorted_outcomes = outcomes[order]
  sorted_probs = outcome_probs[order]
  sorted_done = game_done[order]
  starts_mask = torch.ones(size, dtype=torch.bool, device=outcomes.device)
  if size > 1:
    starts_mask[1:] = sorted_trajectories[1:] != sorted_trajectories[:-1]
  starts = torch.nonzero(starts_mask, as_tuple=False).flatten()
  ends = torch.cat((starts[1:], starts.new_tensor([size])))
  lengths = ends - starts
  trajectory_ids = torch.repeat_interleave(torch.arange(len(starts), device=outcomes.device), lengths)
  positions = torch.arange(size, device=outcomes.device) - torch.repeat_interleave(starts, lengths)
  max_length = int(lengths.max().item())
  has_successor = positions + 1 < lengths[trajectory_ids]
  sorted_positions = torch.arange(size, device=outcomes.device)
  successor_positions = torch.where(has_successor, sorted_positions + 1, sorted_positions)
  successor_probs = sorted_probs[successor_positions]
  terminal_targets = F.one_hot((sorted_outcomes + 1).long(), num_classes=3).to(sorted_probs.dtype)
  target_sorted = torch.where(
    sorted_done[:, None],
    terminal_targets,
    torch.where(has_successor[:, None], successor_probs, sorted_probs),
  )

  trajectory_count = len(starts)
  valid_grid = torch.arange(max_length, device=outcomes.device)[:, None] < lengths[None, :]
  values_grid = torch.zeros((max_length, trajectory_count, 3), dtype=sorted_probs.dtype, device=outcomes.device)
  targets_grid = torch.zeros_like(values_grid)
  terminal_grid = torch.zeros((max_length, trajectory_count), dtype=torch.bool, device=outcomes.device)
  values_grid[positions, trajectory_ids] = sorted_probs
  targets_grid[positions, trajectory_ids] = target_sorted
  terminal_grid[positions, trajectory_ids] = sorted_done
  scalar_values = values_grid[..., 2] - values_grid[..., 0]
  scalar_targets = targets_grid[..., 2] - targets_grid[..., 0]
  scalar_delta = scalar_targets - scalar_values
  has_next_grid = valid_grid & (torch.arange(max_length, device=outcomes.device)[:, None] + 1 < lengths[None, :])
  advantages_grid = torch.zeros_like(scalar_delta)
  returns_grid = torch.zeros_like(values_grid)
  td_lambda = sorted_probs.new_tensor(td_lambda)
  gae_lambda = sorted_probs.new_tensor(gae_lambda)
  for position in range(max_length - 1, -1, -1):
    if position + 1 < max_length:
      next_advantages = advantages_grid[position + 1]
      next_returns = returns_grid[position + 1]
      next_values = values_grid[position + 1]
    else:
      next_advantages = torch.zeros_like(advantages_grid[position])
      next_returns = torch.zeros_like(returns_grid[position])
      next_values = torch.zeros_like(values_grid[position])
    continuation = has_next_grid[position] & ~terminal_grid[position]
    advantages_grid[position] = scalar_delta[position] + gae_lambda * next_advantages * continuation
    returns_grid[position] = targets_grid[position] + td_lambda * (next_returns - next_values) * continuation[:, None]
  advantages_sorted = advantages_grid[positions, trajectory_ids]
  returns_sorted = returns_grid[positions, trajectory_ids]
  advantages = torch.empty_like(advantages_sorted)
  returns = torch.empty_like(returns_sorted)
  advantages[order] = advantages_sorted
  returns[order] = returns_sorted
  return advantages, returns


def _select_advantage_rows(advantages, quantile, minimum, device):
  magnitudes = advantages.abs()
  local_size = torch.tensor([len(magnitudes)], device=device, dtype=torch.int64)
  dist.all_reduce(local_size, op=dist.ReduceOp.MAX)
  padded = torch.full((int(local_size.item()),), -1.0, device=device)
  padded[: len(magnitudes)] = magnitudes
  gathered = [torch.empty_like(padded) for _ in range(dist.get_world_size())]
  dist.all_gather(gathered, padded)
  values = torch.cat(gathered)
  threshold = torch.quantile(values[values >= 0], quantile)
  selected = torch.nonzero(
    magnitudes >= torch.maximum(threshold, magnitudes.new_tensor(minimum))
  ).flatten()
  minimum_count = max(1, int((1.0 - quantile) * len(magnitudes) + 0.999999))
  if len(selected) < minimum_count:
    selected = torch.unique(
      torch.cat((selected, torch.topk(magnitudes, k=minimum_count).indices))
    )
  return selected


def _terminal_outcomes(winner, done, relative_first):
  relative_winner = torch.remainder(winner + relative_first, 2)
  undecided = ~done | (winner < 0)
  outcomes = torch.where(
    undecided,
    torch.zeros_like(winner, dtype=torch.float32),
    torch.where(
      relative_winner == 0,
      torch.ones_like(winner, dtype=torch.float32),
      -torch.ones_like(winner, dtype=torch.float32),
    ),
  )
  return outcomes


def _policy_step(model, observation, legal, counts, mask, device):
  """Sample a masked subset and return actions plus Ataraxos behavior data."""
  selected = torch.zeros(mask.shape[0], dtype=torch.long, device=device)
  logprob = torch.zeros(mask.shape[0], dtype=torch.float32, device=device)
  outcome_probs = torch.zeros((mask.shape[0], 3), dtype=torch.float32, device=device)
  behavior = torch.zeros_like(legal, dtype=torch.float32)
  if not bool(mask.any()):
    return selected, logprob, outcome_probs, behavior
  subset_observation = {key: value[mask] for key, value in observation.items()}
  with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits, outcome = model(subset_observation, legal[mask], return_outcome_logits=True)
  logits = logits.float()
  outcome = outcome.float()
  valid = torch.arange(legal.shape[1], device=device)[None, :] < counts[mask, None]
  safe_logits = logits.masked_fill(~valid, -torch.inf)
  safe_logits[:, 0] = torch.where(
    counts[mask] > 0, safe_logits[:, 0], torch.zeros_like(safe_logits[:, 0])
  )
  distribution = torch.distributions.Categorical(logits=safe_logits)
  subset_selected = distribution.sample()
  subset_logprob = distribution.log_prob(subset_selected)
  subset_behavior = safe_logits.log_softmax(-1).masked_fill(~valid, 0.0)
  selected[mask] = subset_selected
  logprob[mask] = subset_logprob
  outcome_probs[mask] = outcome.softmax(-1)
  behavior[mask] = subset_behavior
  return selected, logprob, outcome_probs, behavior


def _rollout(model, opponent_model, batch, config, device, first, opponent_team, update):
  model.eval()
  if opponent_model is not None:
    opponent_model.eval()
  observations, legal_rows, action_rows = [], [], []
  old_logprob_rows, outcome_prob_rows, behavior_rows = [], [], []
  trajectory_rows, terminal_relative_rows, rollout_groups = [], [], []
  total_steps = 0
  pending_read = None
  rollout_limit = min(config.max_plies, 2 * config.train_every_per_player)
  terminal_action_flags = torch.zeros(
    batch.size * rollout_limit,
    dtype=torch.bool,
    device=device,
  )
  previous_learner_row = torch.full((batch.size,), -1, dtype=torch.long, device=device)
  last_learner_row = torch.full((batch.size,), -1, dtype=torch.long, device=device)
  logged_rows = 0
  with torch.inference_mode():
    for rollout_step in range(rollout_limit):
      if pending_read is None:
        observation, legal, counts = batch.read()
      else:
        observation, legal, counts = pending_read
        pending_read = None
      active = observation["global"][:, 4] == 0
      if not bool(active.any()):
        break
      acting_seat = (
        torch.as_tensor(first, device=device, dtype=torch.int32)
        + observation["global"][:, 2]
      ) % 2
      if opponent_model is None:
        learner_mask = active
      else:
        learner_mask = active & ((opponent_team < 0) | (acting_seat != opponent_team))
      opponent_mask = active & ~learner_mask
      selected, action_logprob, probabilities, behavior = _policy_step(
        model, observation, legal, counts, learner_mask, device
      )
      if opponent_model is not None:
        opponent_selected, _, _, _ = _policy_step(
          opponent_model, observation, legal, counts, opponent_mask, device
        )
        selected[opponent_mask] = opponent_selected[opponent_mask]
      if bool(learner_mask.any()):
        row_environment = torch.arange(batch.size, device=device, dtype=torch.int64)[learner_mask]
        row_ids = torch.arange(logged_rows, logged_rows + len(row_environment), device=device)
        previous_learner_row[row_environment] = last_learner_row[row_environment]
        last_learner_row[row_environment] = row_ids
        observations.append({key: value[learner_mask].clone() for key, value in observation.items()})
        legal_rows.append(legal[learner_mask].clone())
        action_rows.append(selected[learner_mask].clone())
        old_logprob_rows.append(action_logprob[learner_mask].clone())
        outcome_prob_rows.append(probabilities[learner_mask].clone())
        behavior_rows.append(behavior[learner_mask].clone())
        trajectory_rows.append(
          (
            row_environment * 2
            + acting_seat.to(torch.int64)[learner_mask]
          )
        )
        terminal_relative_rows.append(observation["global"][learner_mask, 11].clone())
        rollout_groups.append(torch.full((len(row_environment),), rollout_step, dtype=torch.long, device=device))
        logged_rows += len(row_environment)
      actions = legal.gather(1, selected[:, None]).squeeze(1)
      actions = torch.where(active, actions, torch.full_like(actions, -1))
      batch.step(actions)
      next_observation, next_legal, next_counts = batch.read()
      pending_read = (next_observation, next_legal, next_counts)
      newly_done = next_observation["global"][:, 4] != 0
      done_rows = last_learner_row[newly_done]
      done_rows = done_rows[done_rows >= 0]
      if len(done_rows):
        terminal_action_flags[done_rows] = True
      previous_done_rows = previous_learner_row[newly_done]
      previous_done_rows = previous_done_rows[previous_done_rows >= 0]
      if len(previous_done_rows):
        # Match Ataraxos' solipsistic terminal handling. Each player's last
        # recorded action receives a terminal target from that player's view.
        terminal_action_flags[previous_done_rows] = True
      total_steps += int(active.sum())
  batch.check()
  if not observations:
    final_observation = pending_read[0] if pending_read is not None else batch.read()[0]
    return None, total_steps, 0, {"opponent_games": 0, "opponent_wins": 0, "opponent_draws": 0}, final_observation["global"].clone()
  final_observation = pending_read[0] if pending_read is not None else batch.read()[0]
  batch.check()
  observations = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
  legal_rows = torch.cat(legal_rows)
  action_rows = torch.cat(action_rows)
  old_logprob_rows = torch.cat(old_logprob_rows)
  outcome_prob_rows = torch.cat(outcome_prob_rows)
  behavior_rows = torch.cat(behavior_rows)
  trajectory_rows = torch.cat(trajectory_rows)
  terminal_relative_rows = torch.cat(terminal_relative_rows)
  rollout_groups = torch.cat(rollout_groups)
  terminal_action_rows = terminal_action_flags[:logged_rows]
  final_global = final_observation["global"].clone()
  terminal_games = (final_global[:, 4] != 0) & (final_global[:, 5] >= 0)
  opponent_games = opponent_team >= 0
  opponent_relative = torch.remainder(opponent_team + torch.as_tensor(first, device=device, dtype=torch.int32), 2)
  opponent_wins = opponent_games & terminal_games & (final_global[:, 5] == opponent_relative)
  opponent_draws = opponent_games & (final_global[:, 5] < 0)
  opponent_stats = {
    "opponent_games": int(opponent_games.sum()),
    "opponent_wins": int(opponent_wins.sum()),
    "opponent_draws": int(opponent_draws.sum()),
  }
  return {
    "observation": observations,
    "legal": legal_rows,
    "actions": action_rows,
    "old_logprob": old_logprob_rows,
    "outcome_probs": outcome_prob_rows,
    "behavior": behavior_rows,
    "trajectories": trajectory_rows,
    "environment": trajectory_rows // 2,
    "terminal_relative": terminal_relative_rows,
    "groups": rollout_groups,
    "game_done": terminal_action_rows,
    "final_done": final_global[:, 4].clone() != 0,
    "final_winner": final_global[:, 5].clone(),
    "update": update,
  }, total_steps, int(terminal_games.sum()), opponent_stats, final_global


def _join_rollouts(segments, final_global, update):
  """Join target data while keeping the trainable segment in its native layout."""
  if not segments:
    return None
  train_index = len(segments) - 2 if len(segments) >= 2 else len(segments) - 1
  train_offset = sum(len(segment["actions"]) for segment in segments[:train_index])
  rollout = {
    "observation": segments[train_index]["observation"],
    "legal": segments[train_index]["legal"],
    "actions": segments[train_index]["actions"],
    "old_logprob": segments[train_index]["old_logprob"],
    "behavior": segments[train_index]["behavior"],
    "td_train_offset": train_offset,
    "td_outcome_probs": torch.cat([segment["outcome_probs"] for segment in segments]),
    "td_trajectories": torch.cat([segment["trajectories"] for segment in segments]),
    "td_environment": torch.cat([segment["environment"] for segment in segments]),
    "td_terminal_relative": torch.cat([segment["terminal_relative"] for segment in segments]),
    "td_groups": torch.cat([segment["groups"] + i * 10000 for i, segment in enumerate(segments)]),
    "td_game_done": torch.cat([segment["game_done"] for segment in segments]),
    "update": update,
  }
  done = rollout["td_game_done"]
  winner = torch.cat([
    segment["final_winner"][segment["environment"]]
    for segment in segments
  ])
  rollout["outcomes"] = _terminal_outcomes(
    winner,
    done,
    rollout["td_terminal_relative"],
  )
  return rollout


def _normalize_advantages(advantages, device):
  local_sum = advantages.sum(dtype=torch.float64)
  local_sq = torch.square(advantages).sum(dtype=torch.float64)
  local_count = torch.tensor(len(advantages), device=device, dtype=torch.float64)
  stats = torch.stack((local_sum, local_sq, local_count))
  dist.all_reduce(stats, op=dist.ReduceOp.SUM)
  mean = stats[0] / stats[2].clamp_min(1.0)
  variance = (stats[1] / stats[2].clamp_min(1.0) - mean * mean).clamp_min(0.0)
  return (advantages - mean.float()) / variance.sqrt().float().clamp_min(1e-6)


def _optimize(model, optimizer, rollout, config, device, train_rows=None):
  if rollout is None:
    return {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0, "entropy": 0.0, "samples": 0}
  observation, legal = rollout["observation"], rollout["legal"]
  actions, old_logprob = rollout["actions"], rollout["old_logprob"]
  outcomes = rollout["outcomes"]
  advantages, value_target = _td_lambda_gae(
    outcomes,
    rollout["td_outcome_probs"],
    rollout["td_trajectories"],
    rollout["td_game_done"],
    config.td_lambda,
    config.gae_lambda,
  )
  if train_rows is None:
    train_rows = np.arange(len(actions), dtype=np.int64)
  train_rows = np.asarray(train_rows, dtype=np.int64)
  if len(train_rows) == 0:
    return {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0, "entropy": 0.0, "samples": 0, "used_samples": 0}
  local_train_rows = torch.as_tensor(train_rows, device=device, dtype=torch.long)
  target_train_rows = local_train_rows + int(rollout["td_train_offset"])
  selected_local = _select_advantage_rows(
    advantages[target_train_rows],
    config.advantage_quantile,
    config.advantage_threshold,
    device,
  )
  rows_for_training = local_train_rows[selected_local]
  selected_advantages = advantages[target_train_rows][selected_local]
  local_samples = len(train_rows)
  selected_count = torch.tensor(len(rows_for_training), device=device, dtype=torch.int64)
  dist.all_reduce(selected_count, op=dist.ReduceOp.MIN)
  common_samples = int(selected_count.item())
  if not common_samples:
    return {
      "loss": 0.0,
      "value_loss": 0.0,
      "policy_loss": 0.0,
      "entropy": 0.0,
      "samples": local_samples,
      "used_samples": 0,
      "adv_abs_mean": 0.0,
      "adv_abs_max": 0.0,
      "adv_mean": 0.0,
      "grad_norm": 0.0,
    }
  selected_groups = rollout["td_groups"][target_train_rows][selected_local]
  unique_groups = torch.unique(selected_groups, sorted=True)
  group_count = torch.tensor(len(unique_groups), device=device, dtype=torch.int64)
  dist.all_reduce(group_count, op=dist.ReduceOp.MIN)
  common_groups = int(group_count.item())
  if not common_groups:
    return {"loss": 0.0, "value_loss": 0.0, "policy_loss": 0.0, "entropy": 0.0, "samples": local_samples, "used_samples": 0}
  update = int(rollout["update"])
  lr = _power_schedule(config.lr_coef, update, config.lr_decay_power, config.lr_ceil, config.lr_floor)
  damping = _power_schedule(
    config.temperature_coef,
    update,
    config.temperature_decay,
    config.temperature_ceil,
    config.temperature_floor,
  )
  for group in optimizer.param_groups:
    group["lr"] = lr
  losses, policy_losses, value_losses, entropies = [], [], [], []
  behavior_kls, approx_kls = [], []
  grad_norms = []
  model.train()
  for _ in range(config.epochs):
    for group in unique_groups[:common_groups]:
      rows = rows_for_training[selected_groups == group]
      target_rows = rows + int(rollout["td_train_offset"])
      with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits, outcome = model(
          {key: value[rows] for key, value in observation.items()},
          legal[rows],
          return_outcome_logits=True,
        )
      logits = logits.float()
      outcome = outcome.float()
      valid = legal[rows] >= 0
      safe_logits = logits.masked_fill(~valid, -1e9)
      log_distribution = safe_logits.log_softmax(-1)
      logprob = log_distribution.gather(1, actions[rows, None]).squeeze(1)
      ratio = torch.exp(logprob - old_logprob[rows])
      clipped = ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
      policy_terms = -torch.minimum(ratio * advantages[target_rows], clipped * advantages[target_rows])
      value_terms = -(value_target[target_rows] * F.log_softmax(outcome, dim=1)).sum(dim=1)
      probability = safe_logits.softmax(-1)
      finite_log_distribution = log_distribution.masked_fill(~valid, 0.0)
      entropy = -(probability * finite_log_distribution).sum(-1)
      behavior_kl = (
        probability * (finite_log_distribution - rollout["behavior"][rows])
      ).sum(-1)
      approx_kl = ((ratio - 1) - (logprob - old_logprob[rows]))
      prior = (
        _uniform_log_prior(legal[rows], probability.dtype)
        if config.uniform_magnet
        else _source_uniform_log_prior(legal[rows], probability.dtype)
      )
      prior_kl = (probability * (finite_log_distribution - prior)).sum(-1)
      policy_loss = policy_terms.mean()
      value_loss = value_terms.mean()
      entropy = entropy.mean()
      behavior_kl = behavior_kl.mean()
      approx_kl = approx_kl.mean()
      prior_kl = prior_kl.mean()
      loss = (
        policy_loss
        + config.value_weight * value_loss
        + config.kl_coef * behavior_kl
        + damping * prior_kl
        - config.entropy * entropy
      )
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
      optimizer.step()
      losses.append(loss.detach())
      policy_losses.append(policy_loss.detach())
      value_losses.append(value_loss.detach())
      entropies.append(entropy.detach())
      behavior_kls.append(behavior_kl.detach())
      approx_kls.append(approx_kl.detach())
      grad_norms.append(float(grad_norm.detach().cpu()))
  return {
    "loss": float(torch.stack(losses).mean().cpu()),
    "policy_loss": float(torch.stack(policy_losses).mean().cpu()),
    "value_loss": float(torch.stack(value_losses).mean().cpu()),
    "entropy": float(torch.stack(entropies).mean().cpu()),
    "behavior_kl": float(torch.stack(behavior_kls).mean().cpu()),
    "approx_kl": float(torch.stack(approx_kls).mean().cpu()),
    "samples": local_samples,
    "used_samples": common_samples,
    "adv_abs_mean": float(selected_advantages.abs().mean().cpu()),
    "adv_abs_max": float(selected_advantages.abs().max().cpu()),
    "adv_mean": float(selected_advantages.mean().cpu()),
    "grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
    "lr": lr,
    "damping": damping,
  }


def _atomic_save(payload, path):
  temporary = path.with_name(f".{path.name}.tmp")
  torch.save(payload, temporary)
  os.replace(temporary, path)


def _load_policy_checkpoint(path, config, device):
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  if checkpoint.get("format") not in ("two-dark-ataraxos-v1", "two-dark-ataraxos-v2"):
    raise ValueError(f"unsupported two-dark opponent checkpoint format: {path}")
  source = checkpoint.get("config", {})
  expected = (config.width, config.history_limit, config.depth, config.heads)
  actual = (
    int(source.get("width", -1)),
    int(source.get("history_limit", -1)),
    int(source.get("depth", -1)),
    int(source.get("heads", -1)),
  )
  if actual != expected:
    raise ValueError(f"opponent checkpoint architecture {actual} does not match {expected}")
  policy = AtaraxosTwoMoveNet(
    width=config.width,
    history_length=config.history_limit,
    depth=config.depth,
    heads=config.heads,
  ).to(device)
  policy.load_state_dict(checkpoint["model"])
  policy.eval()
  for parameter in policy.parameters():
    parameter.requires_grad_(False)
  return policy


def _update_ema(ema_model, model, decay):
  with torch.no_grad():
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters(), strict=True):
      ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=True):
      ema_buffer.copy_(buffer)


def _capture_rng_state(device):
  return {
    "torch": torch.get_rng_state(),
    "cuda": torch.cuda.get_rng_state(device),
  }


def _restore_rng_state(state, device):
  if state is None:
    return
  torch.set_rng_state(state["torch"].cpu())
  torch.cuda.set_rng_state(state["cuda"].cpu(), device=device)


def run(args):
  dist.init_process_group("nccl")
  rank = dist.get_rank()
  device = _device()
  torch.set_float32_matmul_precision("high")
  library = _load_library(args.layout_library)
  checkpoint = None
  if args.resume and args.warm_start:
    raise ValueError("resume and warm-start are mutually exclusive")
  if args.resume or args.warm_start:
    source_path = args.resume or args.warm_start
    checkpoint = torch.load(source_path, map_location=device, weights_only=False)
    if checkpoint.get("format") not in ("two-dark-ataraxos-v1", "two-dark-ataraxos-v2"):
      raise ValueError("unsupported two-dark checkpoint format")
    source = checkpoint.get("config", {})
  else:
    source = {}
  restoring = args.resume is not None
  dimensions = {
    "history_limit": int(source.get("history_limit", args.history_limit)),
    "width": int(source.get("width", args.width)),
    "depth": int(source.get("depth", args.depth)),
    "heads": int(source.get("heads", args.heads)),
  }
  def setting(name):
    if restoring and not args.resume_override_config:
      if name == "kl_coef":
        return source.get(name, source.get("target_kl", getattr(args, name)))
      return source.get(name, getattr(args, name))
    return getattr(args, name)

  config = Config(
    envs=args.envs,
    max_plies=args.max_plies,
    train_every_per_player=setting("train_every_per_player"),
    history_limit=dimensions["history_limit"],
    width=dimensions["width"],
    depth=dimensions["depth"],
    heads=dimensions["heads"],
    minibatch=setting("minibatch"),
    epochs=setting("epochs"),
    lr_coef=setting("lr_coef"),
    lr_ceil=setting("lr_ceil"),
    lr_decay_power=setting("lr_decay_power"),
    lr_floor=setting("lr_floor"),
    entropy=setting("entropy"),
    clip=setting("clip"),
    value_weight=setting("value_weight"),
    kl_coef=setting("kl_coef"),
    temperature_coef=setting("temperature_coef"),
    temperature_ceil=setting("temperature_ceil"),
    temperature_decay=setting("temperature_decay"),
    temperature_floor=setting("temperature_floor"),
    td_lambda=setting("td_lambda"),
    gae_lambda=setting("gae_lambda"),
    advantage_quantile=setting("advantage_quantile"),
    advantage_threshold=setting("advantage_threshold"),
    grad_clip=setting("grad_clip"),
    ema_decay=setting("ema_decay"),
    uniform_magnet=setting("uniform_magnet"),
    opponent_checkpoint=setting("opponent_checkpoint"),
    opponent_fraction=setting("opponent_fraction"),
    seed=args.seed,
    layout_library=args.layout_library,
  )
  if config.width % config.heads:
    raise ValueError("width must be divisible by heads")
  if (
    config.minibatch < 1
    or config.epochs < 1
    or config.train_every_per_player < 1
    or config.lr_coef <= 0
    or config.lr_ceil <= 0
    or config.lr_decay_power < 0
    or config.lr_floor <= 0
    or config.temperature_coef < 0
    or config.temperature_ceil < 0
    or config.temperature_decay < 0
    or config.temperature_floor < 0
    or config.kl_coef < 0
    or not 0 <= config.td_lambda <= 1
    or not 0 <= config.gae_lambda <= 1
    or config.grad_clip <= 0
    or not 0 <= config.ema_decay < 1
    or not 0 <= config.advantage_quantile < 1
    or config.advantage_threshold < 0
    or not 0 <= config.opponent_fraction <= 1
  ):
    raise ValueError("invalid Ataraxos training hyperparameters")
  torch.manual_seed(config.seed + rank)
  model = AtaraxosTwoMoveNet(width=config.width, history_length=config.history_limit, depth=config.depth, heads=config.heads).to(device)
  learner = DistributedDataParallel(model, device_ids=[device.index])
  optimizer = torch.optim.Adam(learner.parameters(), lr=config.lr_ceil)
  ema_model = AtaraxosTwoMoveNet(
    width=config.width,
    history_length=config.history_limit,
    depth=config.depth,
    heads=config.heads,
  ).to(device)
  update = 1
  env_steps_total = 0
  if checkpoint is not None:
    model.load_state_dict(checkpoint["model"])
    ema_model.load_state_dict(checkpoint.get("ema_model", checkpoint["model"]))
    if restoring:
      if not args.reset_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])
      update = int(checkpoint["update"]) + 1
      env_steps_total = int(checkpoint.get("env_steps_total", args.initial_env_steps))
      rng_states = checkpoint.get("rng_states")
      if rng_states is not None and rank < len(rng_states):
        _restore_rng_state(rng_states[rank], device)
    else:
      env_steps_total = int(args.initial_env_steps)
  else:
    env_steps_total = int(args.initial_env_steps)
    ema_model.load_state_dict(model.state_dict())
  ema_model.eval()
  for parameter in ema_model.parameters():
    parameter.requires_grad_(False)
  opponent_model = None
  if config.opponent_checkpoint:
    opponent_model = _load_policy_checkpoint(config.opponent_checkpoint, config, device)
  output = Path(args.output_dir)
  if rank == 0:
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
  dist.barrier()
  first = np.arange(config.envs, dtype=np.uint8) % 2
  layouts = _layouts(config, rank, library, update)
  batch = CudaTwoBatch(layouts, first=first, history_limit=config.history_limit, legal_width=512, device=device)
  opponent_team = _assign_opponents(config, rank, update, config.envs)
  segments = []
  buffer_segments = max(
    2,
    (config.max_plies // 2 + config.train_every_per_player + config.train_every_per_player - 1)
    // config.train_every_per_player
    + 1,
  )
  final_global = None
  while args.updates == 0 or update <= args.updates:
    began = time.perf_counter()
    if final_global is not None:
      done_indices = np.flatnonzero(final_global[:, 4].detach().cpu().numpy() != 0).astype(np.int32)
      if len(done_indices):
        reset_first = ((np.arange(len(done_indices), dtype=np.int32) + update + rank) % 2).astype(np.uint8)
        reset_layouts = _layouts(config, rank, library, update, len(done_indices), salt=31)
        batch.reset_at(done_indices, reset_layouts, reset_first)
        first[done_indices] = reset_first
        opponent_team[done_indices] = _assign_opponents(config, rank, update + 31, len(done_indices))
    rollout, steps, decisive, opponent_stats, final_global = _rollout(
      learner,
      opponent_model,
      batch,
      config,
      device,
      first,
      torch.as_tensor(opponent_team, device=device, dtype=torch.int32),
      update,
    )
    metrics_rollout = None
    train_rows = None
    if rollout is not None:
      segments.append(rollout)
      if len(segments) > buffer_segments:
        segments.pop(0)
      metrics_rollout = _join_rollouts(segments, final_global, update) if len(segments) >= 2 else None
      if len(segments) >= 2:
        previous_length = len(segments[-2]["actions"])
        train_rows = np.arange(previous_length, dtype=np.int64)
    metrics = _optimize(learner, optimizer, metrics_rollout, config, device, train_rows)
    _update_ema(ema_model, model, config.ema_decay)
    row = {"update": update, "rank": rank, "envs": config.envs, "steps": steps, "decisive": decisive, "seconds": time.perf_counter() - began, **opponent_stats, **metrics}
    gathered = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(row, gathered, dst=0)
    current_rng = _capture_rng_state(device)
    gathered_rng = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(current_rng, gathered_rng, dst=0)
    if rank == 0:
      global_steps = sum(int(item["steps"]) for item in gathered)
      env_steps_total += global_steps
      record = {"update": update, "env_steps_total": env_steps_total, "ranks": gathered}
      with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
      _atomic_save({"format": "two-dark-ataraxos-v2", "phase": "ppo", "config": asdict(config), "update": update, "env_steps_total": env_steps_total, "model": model.state_dict(), "ema_model": ema_model.state_dict(), "optimizer": optimizer.state_dict(), "rng_states": gathered_rng}, output / "latest.pt")
      print(json.dumps(record), flush=True)
    dist.barrier()
    update += 1
  dist.destroy_process_group()


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--updates", type=int, default=1)
  source = parser.add_mutually_exclusive_group()
  source.add_argument("--resume")
  source.add_argument("--warm-start")
  parser.add_argument("--resume-override-config", action="store_true")
  parser.add_argument("--reset-optimizer", action="store_true")
  parser.add_argument("--layout-library")
  parser.add_argument("--envs", type=int, default=128)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--train-every-per-player", type=int, default=101)
  parser.add_argument("--history-limit", type=int, default=32)
  parser.add_argument("--width", type=int, default=384)
  parser.add_argument("--depth", type=int, default=8)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--minibatch", type=int, default=384)
  parser.add_argument("--epochs", type=int, default=1)
  parser.add_argument("--lr-coef", type=float, default=0.5)
  parser.add_argument("--lr-ceil", type=float, default=1e-4)
  parser.add_argument("--lr-decay-power", type=float, default=1.1)
  parser.add_argument("--lr-floor", type=float, default=5e-6)
  parser.add_argument("--entropy", type=float, default=0.0)
  parser.add_argument("--clip", type=float, default=0.2)
  parser.add_argument("--value-weight", type=float, default=1.0)
  parser.add_argument("--kl-coef", "--target-kl", dest="kl_coef", type=float, default=0.1)
  parser.add_argument("--temperature-coef", type=float, default=0.05)
  parser.add_argument("--temperature-ceil", type=float, default=0.1)
  parser.add_argument("--temperature-decay", type=float, default=0.3)
  parser.add_argument("--temperature-floor", type=float, default=0.001)
  parser.add_argument("--damping-decay-power", type=float, default=0.3)
  parser.add_argument("--damping-floor", type=float, default=0.001)
  parser.add_argument("--td-lambda", type=float, default=0.8)
  parser.add_argument("--gae-lambda", type=float, default=0.5)
  parser.add_argument("--advantage-quantile", type=float, default=0.75)
  parser.add_argument("--advantage-threshold", type=float, default=0.01)
  parser.add_argument("--grad-clip", type=float, default=0.267)
  parser.add_argument("--ema-decay", type=float, default=0.999)
  parser.add_argument("--uniform-magnet", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument("--opponent-checkpoint")
  parser.add_argument("--opponent-fraction", type=float, default=0.5)
  parser.add_argument("--seed", type=int, default=20261121)
  parser.add_argument("--initial-env-steps", type=int, default=0)
  run(parser.parse_args())
