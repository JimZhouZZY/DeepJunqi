"""Capture a fixed replay bank and measure raw move-policy drift and gradients."""

from __future__ import annotations

import argparse
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch

from junqi import judge
from junqi.agent import load_move_model
from junqi.arena import checkpoint_setups
from junqi.checkpoint import atomic_save
from junqi.move_train import (
  SegmentConfig,
  _power_schedule,
  _td_lambda_gae,
  collect_segment,
  join_segments,
  segment_loss_terms,
)
from junqi.setup_train import canonical_to_engine_layouts
from junqi.two_dark_coordinates import BOARD_XY, LEGACY_ZERO


def load_policy(path, device, coordinate_format):
  return load_move_model(
    path, device, ruleset=judge.two_dark.RULESET, coordinate_format=coordinate_format
  )[:2]


def segment_config(saved):
  return SegmentConfig(**{f.name: saved[f.name] for f in fields(SegmentConfig) if f.name in saved})


def capture(args):
  if args.bank.exists():
    raise FileExistsError(args.bank)
  device = torch.device(args.device or "cuda:0")
  torch.manual_seed(args.seed)
  model, checkpoint = load_policy(args.checkpoint, device, args.coordinate_format)
  saved = checkpoint["config"]
  config = replace(segment_config(saved), envs=args.envs)
  setups = checkpoint_setups(checkpoint, 2 * args.envs, device, args.seed, args.layout_library)
  layouts = canonical_to_engine_layouts(setups.reshape(args.envs, 2, -1))
  first = np.arange(args.envs) % 2
  batch = judge.CudaBatch(
    layouts,
    first=first,
    ruleset=judge.two_dark.RULESET,
    device=device,
    history_limit=config.history_limit,
    repetition_rule=saved.get("repetition_rule", "threefold"),
    no_combat_limit=saved.get("no_combat_limit", 200),
    ply_limit=config.max_plies,
  )
  opponents = torch.full((args.envs,), -1, device=device)
  segments = []
  for update in (1, 2):
    rollout, _, _, _, final = collect_segment(
      model, None, batch, config, device, first, opponents, update
    )
    segments.append(rollout)
  joined = join_segments(segments, final, update)
  advantages, value = _td_lambda_gae(
    joined["outcomes"],
    joined["td_outcome_probs"],
    joined["td_trajectories"],
    joined["td_game_done"],
    config.td_lambda,
    config.gae_lambda,
    remaining_pieces=joined["td_remaining_pieces"],
    draw_penalty=config.draw_penalty,
    draw_material_beta=config.draw_material_beta,
  )
  legal_rows = torch.where(joined["legal"][:, 1] >= 0)[0].cpu().numpy()
  if len(legal_rows) < args.positions:
    raise ValueError(f"only {len(legal_rows)} eligible positions; increase --envs")
  indices = torch.as_tensor(
    np.sort(np.random.default_rng(args.seed).choice(legal_rows, args.positions, replace=False)),
    device=device,
  )
  observation = {key: value[indices].cpu() for key, value in joined["observation"].items()}
  bank = {
    key: joined[key][indices].cpu() for key in ("legal", "actions", "old_logprob", "behavior")
  }
  bank.update(
    observation=observation,
    advantage=advantages[indices].cpu(),
    target=value[indices].cpu(),
    reference_update=int(checkpoint["update"]),
    seed=args.seed,
  )
  # Store the full-precision reference distribution used for KL. Rollout
  # behavior stays separate for the actor objective.
  with torch.inference_mode():
    bank["reference_logprob"] = torch.cat(
      [
        model(
          {key: value[at : at + args.batch_size].to(device) for key, value in observation.items()},
          bank["legal"][at : at + args.batch_size].to(device),
        )[0]
        .float()
        .log_softmax(dim=-1)
        .cpu()
        for at in range(0, len(indices), args.batch_size)
      ]
    )
  atomic_save(bank, args.bank)
  return {
    "reference_update": bank["reference_update"],
    "positions": len(indices),
    "bank": str(args.bank),
  }


def measure(args):
  device = torch.device(args.device or "cpu")
  model, checkpoint = load_policy(args.checkpoint, device, args.coordinate_format)
  bank = torch.load(args.bank, map_location=device, weights_only=True)
  if model.history_length != bank["observation"]["history"].shape[1]:
    raise ValueError("checkpoint and probe bank have different history lengths")
  config = segment_config(checkpoint["config"])
  update = int(checkpoint["update"])
  damping = _power_schedule(
    config.temperature_coef,
    update,
    config.temperature_decay,
    config.temperature_ceil,
    config.temperature_floor,
  )
  parameters = tuple(model.parameters())
  gradients = [[torch.zeros_like(p) for p in parameters] for _ in range(2)]
  size = len(bank["legal"])
  kl_total = entropy_total = 0.0
  for start in range(0, size, args.batch_size):
    rows = slice(start, start + args.batch_size)
    legal = bank["legal"][rows]
    logits, outcome = model(
      {key: value[rows] for key, value in bank["observation"].items()},
      legal,
      return_outcome_logits=True,
    )
    policy, value, entropy, reverse_kl, _, prior_kl, logged = segment_loss_terms(
      logits,
      outcome,
      legal,
      bank["actions"][rows],
      bank["old_logprob"][rows],
      bank["advantage"][rows],
      bank["target"][rows],
      bank["behavior"][rows],
      config,
    )
    actor = policy + config.kl_coef * reverse_kl + damping * prior_kl - config.entropy * entropy
    for index, loss in enumerate((actor.sum(), config.value_weight * value.sum())):
      partial = torch.autograd.grad(
        loss / size, parameters, retain_graph=index == 0, allow_unused=True
      )
      for total, grad in zip(gradients[index], partial, strict=True):
        if grad is not None:
          total.add_(grad)
    with torch.no_grad():
      reference = bank["reference_logprob"][rows]
      difference = (reference - logged).masked_fill(legal < 0, 0.0)
      kl_total += (reference.exp() * difference).sum().item()
      entropy_total += entropy.sum().item()
  actor_norm, critic_norm = [
    torch.stack([grad.square().sum() for grad in values]).sum().sqrt().item()
    for values in gradients
  ]
  return {
    "target_update": update,
    "reference_update": bank["reference_update"],
    "positions": size,
    "fixed_policy_kl": max(0.0, kl_total / size),
    "fixed_entropy": entropy_total / size,
    "actor_grad_norm": actor_norm,
    "critic_grad_norm": critic_norm,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("operation", choices=("capture", "measure"))
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--bank", type=Path, required=True)
  parser.add_argument("--coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument("--device")
  parser.add_argument("--layout-library", type=Path)
  parser.add_argument("--positions", type=int, default=96)
  parser.add_argument("--envs", type=int, default=48)
  parser.add_argument("--batch-size", type=int, default=24)
  parser.add_argument("--seed", type=int, default=1729)
  args = parser.parse_args()
  if min(args.envs, args.positions, args.batch_size) < 1:
    parser.error("envs, positions and batch size must be positive")
  report = capture(args) if args.operation == "capture" else measure(args)
  print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
  main()
