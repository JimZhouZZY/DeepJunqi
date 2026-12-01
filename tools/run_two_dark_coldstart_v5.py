"""Train two-dark setup and move policies against each other on CUDA."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from junqi import LAYOUT_SIZE
from junqi.networks import AtaraxosSetupNet
from junqi.two_dark_networks import AtaraxosTwoMoveNet
from junqi.two_dark_setup import (
  SetupSamples,
  canonical_to_engine_layouts,
  sample_setup_pool,
  setup_loss,
)
from junqi.two_dark_train import (
  Config,
  _capture_rng_state,
  _join_rollouts,
  _optimize,
  _restore_rng_state,
  _rollout,
  _update_ema,
)
from utils.cuda_two_rollout import CudaTwoBatch


def device_for_rank():
  local_rank = int(os.environ.get("LOCAL_RANK", 0))
  torch.cuda.set_device(local_rank)
  return torch.device("cuda", local_rank)


def _subset_setup_samples(samples: SetupSamples, env_indices: np.ndarray, device):
  flat = (env_indices[:, None] * 2 + np.arange(2, dtype=np.int64)[None, :]).reshape(-1)
  return SetupSamples(
    layouts=samples.layouts[flat].copy(),
    selected_log_probs=samples.selected_log_probs[flat].detach(),
    behavior_log_probs=samples.behavior_log_probs[flat].detach(),
    legal_masks=samples.legal_masks[flat].detach(),
    outcome_logits=samples.outcome_logits[flat].detach(),
    entropy=samples.entropy[flat].detach(),
    policy_entropy=None if samples.policy_entropy is None else samples.policy_entropy[flat].detach(),
  )


def _replace_setup_samples(target: SetupSamples, indices: np.ndarray, replacement: SetupSamples):
  flat = torch.as_tensor(
    (indices[:, None] * 2 + np.arange(2, dtype=np.int64)[None, :]).reshape(-1),
    device=target.selected_log_probs.device,
    dtype=torch.long,
  )
  target.layouts[(indices[:, None] * 2 + np.arange(2)[None, :]).reshape(-1)] = replacement.layouts
  target.selected_log_probs[flat] = replacement.selected_log_probs
  target.behavior_log_probs[flat] = replacement.behavior_log_probs
  target.legal_masks[flat] = replacement.legal_masks
  target.outcome_logits[flat] = replacement.outcome_logits
  target.entropy[flat] = replacement.entropy
  if target.policy_entropy is not None and replacement.policy_entropy is not None:
    target.policy_entropy[flat] = replacement.policy_entropy


def _setup_outcomes(final_global, first, device):
  winner = final_global[:, 5].to(torch.int64)
  terminal = final_global[:, 4] != 0
  first_tensor = torch.as_tensor(first, device=device, dtype=torch.int64)
  red_outcome = torch.where((winner + first_tensor) % 2 == 0, 1.0, -1.0)
  red_outcome = torch.where(terminal & (winner >= 0), red_outcome, 0.0)
  return terminal, torch.stack((red_outcome, -red_outcome), dim=1)


def _cat_setup_records(records, device):
  if not records:
    return None
  policy_entropies = []
  for item in records:
    if item.policy_entropy is None:
      log_behavior = item.behavior_log_probs
      policy_entropies.append(
        -(log_behavior.exp() * log_behavior).sum(-1).to(device)
      )
    else:
      policy_entropies.append(item.policy_entropy.to(device))
  return SetupSamples(
    layouts=np.concatenate([item.layouts for item in records], axis=0),
    selected_log_probs=torch.cat([item.selected_log_probs for item in records]).to(device),
    behavior_log_probs=torch.cat([item.behavior_log_probs for item in records]).to(device),
    legal_masks=torch.cat([item.legal_masks for item in records]).to(device),
    outcome_logits=torch.cat([item.outcome_logits for item in records]).to(device),
    entropy=torch.cat([item.entropy for item in records]).to(device),
    policy_entropy=torch.cat(policy_entropies).to(device),
  )


def _sample_setup_records(records, outcomes, max_count, rng, device):
  """Draw a bounded replay minibatch from the persistent setup buffer."""
  if not records or not outcomes:
    return None, torch.empty(0, device=device)
  total = sum(len(item) for item in outcomes)
  count = min(int(max_count), total)
  if count <= 0:
    return None, torch.empty(0, device=device)
  merged = _cat_setup_records(records, device)
  merged_outcomes = torch.cat([item.to(device) for item in outcomes])
  if count < total:
    indices = rng.choice(total, size=count, replace=False)
    index = torch.as_tensor(indices, device=device, dtype=torch.long)
    merged = SetupSamples(
      layouts=merged.layouts[indices].copy(),
      selected_log_probs=merged.selected_log_probs.index_select(0, index),
      behavior_log_probs=merged.behavior_log_probs.index_select(0, index),
      legal_masks=merged.legal_masks.index_select(0, index),
      outcome_logits=merged.outcome_logits.index_select(0, index),
      entropy=merged.entropy.index_select(0, index),
      policy_entropy=merged.policy_entropy.index_select(0, index),
    )
    merged_outcomes = merged_outcomes.index_select(0, index)
  return merged, merged_outcomes


def _trim_setup_replay(records, outcomes, max_count):
  """Drop the oldest setup records while keeping the replay bounded."""
  total = sum(len(item) for item in outcomes)
  while total > int(max_count) and len(outcomes) > 1:
    total -= len(outcomes.pop(0))
    records.pop(0)
  if total > int(max_count) and outcomes:
    keep = int(max_count)
    record = records[0]
    index = torch.arange(total - keep, total, dtype=torch.long)
    records[0] = SetupSamples(
      layouts=record.layouts[index.numpy()].copy(),
      selected_log_probs=record.selected_log_probs.index_select(0, index),
      behavior_log_probs=record.behavior_log_probs.index_select(0, index),
      legal_masks=record.legal_masks.index_select(0, index),
      outcome_logits=record.outcome_logits.index_select(0, index),
      entropy=record.entropy.index_select(0, index),
      policy_entropy=None if record.policy_entropy is None else record.policy_entropy.index_select(0, index),
    )
    outcomes[0] = outcomes[0].index_select(0, index)


def _serialize_setup_replay(records, outcomes):
  if not records or not outcomes:
    return None
  merged = _cat_setup_records(records, torch.device("cpu"))
  return {
    "layouts": merged.layouts,
    "selected_log_probs": merged.selected_log_probs.cpu(),
    "behavior_log_probs": merged.behavior_log_probs.cpu(),
    "legal_masks": merged.legal_masks.cpu(),
    "outcome_logits": merged.outcome_logits.cpu(),
    "entropy": merged.entropy.cpu(),
    "policy_entropy": merged.policy_entropy.cpu(),
    "outcomes": torch.cat([item.cpu() for item in outcomes]),
  }


def _deserialize_setup_replay(payload):
  if not payload:
    return [], []
  return [SetupSamples(
    layouts=np.asarray(payload["layouts"], dtype=np.uint8),
    selected_log_probs=payload["selected_log_probs"].cpu(),
    behavior_log_probs=payload["behavior_log_probs"].cpu(),
    legal_masks=payload["legal_masks"].cpu(),
    outcome_logits=payload["outcome_logits"].cpu(),
    entropy=payload["entropy"].cpu(),
    policy_entropy=payload.get("policy_entropy"),
  )], [payload["outcomes"].cpu()]


def _slice_setup_samples(samples: SetupSamples, indices: torch.Tensor) -> SetupSamples:
  """Select a setup minibatch while preserving behavior-policy statistics."""
  index_cpu = indices.detach().cpu().numpy()
  return SetupSamples(
    layouts=samples.layouts[index_cpu].copy(),
    selected_log_probs=samples.selected_log_probs.index_select(0, indices),
    behavior_log_probs=samples.behavior_log_probs.index_select(0, indices),
    legal_masks=samples.legal_masks.index_select(0, indices),
    outcome_logits=samples.outcome_logits.index_select(0, indices),
    entropy=samples.entropy.index_select(0, indices),
    policy_entropy=None if samples.policy_entropy is None else samples.policy_entropy.index_select(0, indices),
  )


def _setup_update(
    setup_learner,
    setup_optimizer,
    samples,
    outcomes,
    update,
    device,
    epochs,
    minibatch,
  td_lambda=1.0,
  gae_lambda=1.0,
):
  """Run the paper's five-epoch setup PPO update on completed games.

  DDP requires every rank to execute the same number of backwards passes. We
  therefore use the minimum local sample count across ranks and discard only
  the excess local records for this update.
  """
  local_count = torch.tensor(
    [0 if samples is None else len(outcomes)], device=device, dtype=torch.int64
  )
  dist.all_reduce(local_count, op=dist.ReduceOp.MIN)
  common_count = int(local_count.item())
  if common_count == 0:
    return {"setup_samples": 0, "setup_loss": 0.0, "setup_epochs": 0, "setup_batches": 0}
  if samples is None:
    raise RuntimeError("setup samples missing on a rank with completed games")

  outcomes = outcomes.to(device)[:common_count]
  if len(samples.layouts) != len(outcomes):
    samples = _slice_setup_samples(
      samples,
      torch.arange(common_count, device=device, dtype=torch.long),
    )

  setup_learner.train()
  totals = {}
  grad_norms = []
  batches = 0
  for _ in range(int(epochs)):
    order = torch.randperm(common_count, device=device)
    for begin in range(0, common_count, int(minibatch)):
      indices = order[begin : begin + int(minibatch)]
      batch_samples = _slice_setup_samples(samples, indices)
      batch_outcomes = outcomes.index_select(0, indices)
      setup_optimizer.zero_grad(set_to_none=True)
      with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss, stats = setup_loss(
          setup_learner,
          batch_samples,
          batch_outcomes,
          update,
          td_lambda=td_lambda,
          gae_lambda=gae_lambda,
        )
      loss.backward()
      grad_norm = torch.nn.utils.clip_grad_norm_(setup_learner.parameters(), 0.5)
      setup_optimizer.step()
      grad_norms.append(float(grad_norm.detach().cpu()))
      batches += 1
      weight = len(indices)
      for key, value in stats.items():
        if key == "setup_samples":
          continue
        totals[key] = totals.get(key, 0.0) + float(value) * weight

  stats = {
    key: value / common_count / int(epochs)
    for key, value in totals.items()
  }
  stats["setup_samples"] = common_count
  stats["setup_epochs"] = int(epochs)
  stats["setup_batches"] = batches
  stats["setup_grad_norm"] = float(np.mean(grad_norms)) if grad_norms else 0.0
  return stats


def _atomic_torch_save(payload, path: Path) -> None:
  """Publish a complete checkpoint so readers never observe a partial zip."""
  temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
  try:
    torch.save(payload, temporary)
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def _prepare_output(output: Path, checkpoint_update: int) -> None:
  output.mkdir(parents=True, exist_ok=True)
  metrics = output / "metrics.jsonl"
  if not metrics.exists():
    if (output / "latest.pt").exists() and checkpoint_update == 0:
      raise ValueError("output already contains a checkpoint; use --resume or a new directory")
    return
  if checkpoint_update == 0:
    raise ValueError("output already contains training metrics; use --resume or a new directory")
  payload = metrics.read_bytes()
  lines = payload.splitlines(keepends=True)
  if lines and not lines[-1].endswith(b"\n"):
    lines.pop()
  kept = b"".join(line for line in lines if int(json.loads(line)["update"]) <= checkpoint_update)
  if kept != payload:
    temporary = metrics.with_suffix(".tmp")
    temporary.write_bytes(kept)
    temporary.replace(metrics)


def run(args):
  dist.init_process_group("nccl")
  rank = dist.get_rank()
  device = device_for_rank()
  torch.set_float32_matmul_precision("high")
  checkpoint = None
  if args.resume:
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in {"two-dark-ataraxos-v5", "two-dark-ataraxos-v2"}:
      raise ValueError("unsupported two-dark checkpoint format")
    if checkpoint.get("evaluation_only"):
      raise ValueError("evaluation snapshot has no optimizer state; resume from latest.pt")
  seed = int(args.seed) + rank * 100003
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)

  config = Config(
    envs=args.envs,
    max_plies=args.max_plies,
    train_every_per_player=args.train_every_per_player,
    history_limit=args.history_limit,
    width=args.width,
    depth=args.depth,
    heads=args.heads,
    minibatch=args.minibatch,
    epochs=1,
    lr_coef=args.lr_coef,
    lr_ceil=args.lr_ceil,
    lr_decay_power=args.lr_decay_power,
    lr_floor=args.lr_floor,
    entropy=0.0,
    kl_coef=args.kl_coef,
    temperature_coef=args.temperature_coef,
    temperature_ceil=args.temperature_ceil,
    temperature_decay=args.temperature_decay,
    temperature_floor=args.temperature_floor,
    td_lambda=args.td_lambda,
    gae_lambda=args.gae_lambda,
    advantage_quantile=args.advantage_quantile,
    advantage_threshold=args.advantage_threshold,
    grad_clip=args.grad_clip,
    ema_decay=args.ema_decay,
    uniform_magnet=True,
    opponent_fraction=0.0,
    seed=args.seed,
  )
  move = AtaraxosTwoMoveNet(width=args.width, history_length=args.history_limit, depth=args.depth, heads=args.heads).to(device)
  move_learner = DistributedDataParallel(move, device_ids=[device.index])
  move_optimizer = torch.optim.Adam(move_learner.parameters(), lr=args.lr_ceil)
  move_ema = AtaraxosTwoMoveNet(width=args.width, history_length=args.history_limit, depth=args.depth, heads=args.heads).to(device)
  move_ema.load_state_dict(move.state_dict())
  move_ema.eval()
  for p in move_ema.parameters():
    p.requires_grad_(False)

  setup_model = AtaraxosSetupNet(width=args.setup_width, depth=args.setup_depth, heads=args.setup_heads).to(device)
  setup_learner = DistributedDataParallel(setup_model, device_ids=[device.index])
  setup_optimizer = torch.optim.Adam(setup_learner.parameters(), lr=args.setup_lr)
  setup_ema = AtaraxosSetupNet(width=args.setup_width, depth=args.setup_depth, heads=args.setup_heads).to(device)
  setup_ema.load_state_dict(setup_model.state_dict())
  setup_ema.eval()
  for p in setup_ema.parameters():
    p.requires_grad_(False)

  start_update = 1
  env_steps_total = 0
  if checkpoint is not None:
    move.load_state_dict(checkpoint["model"])
    move_ema.load_state_dict(checkpoint.get("ema_model", checkpoint["model"]))
    if "setup_model" in checkpoint:
      setup_model.load_state_dict(checkpoint["setup_model"])
      setup_ema.load_state_dict(checkpoint.get("setup_ema_model", checkpoint["setup_model"]))
    if not args.reset_optimizer:
      if "optimizer" in checkpoint:
        move_optimizer.load_state_dict(checkpoint["optimizer"])
      if "setup_optimizer" in checkpoint:
        setup_optimizer.load_state_dict(checkpoint["setup_optimizer"])
    start_update = int(checkpoint["update"]) + 1
    env_steps_total = int(checkpoint.get("env_steps_total", 0))
    rng_states = checkpoint.get("rng_states")
    if rng_states is not None and rank < len(rng_states):
      _restore_rng_state(rng_states[rank], device)

  setup_samples = sample_setup_pool(setup_learner.module, args.envs * 2, rng, device, args.setup_temperature)
  layouts = canonical_to_engine_layouts(
    setup_samples.layouts.reshape(args.envs, 2, LAYOUT_SIZE)
  )
  first = np.arange(args.envs, dtype=np.uint8) % 2
  batch = CudaTwoBatch(
    layouts,
    first=first,
    history_limit=args.history_limit,
    legal_width=512,
    device=device,
  )
  opponent_team = torch.full((args.envs,), -1, dtype=torch.int32, device=device)
  segments = []
  setup_records, setup_outcomes = _deserialize_setup_replay(checkpoint.get("setup_replay") if checkpoint else None)
  final_global = None
  output = Path(args.output_dir)
  if rank == 0:
    latest = output / "latest.pt"
    if latest.exists() and (not args.resume or latest.resolve() != Path(args.resume).resolve()):
      raise ValueError("existing run must resume from its latest.pt; use a new directory to branch")
    _prepare_output(output, start_update - 1)
    if args.milestone_updates:
      (output / "evaluation-schedule").mkdir(exist_ok=True)
  dist.barrier()

  for update in range(start_update, start_update + args.updates):
    began = time.perf_counter()
    pending_reset_indices = np.empty(0, dtype=np.int32)
    if final_global is not None:
      terminal, outcomes = _setup_outcomes(final_global, first, device)
      terminal_indices = torch.nonzero(terminal, as_tuple=False).flatten().cpu().numpy().astype(np.int32)
      if len(terminal_indices):
        records = _subset_setup_samples(setup_samples, terminal_indices, device)
        setup_records.append(SetupSamples(
          layouts=records.layouts,
          selected_log_probs=records.selected_log_probs.cpu(),
          behavior_log_probs=records.behavior_log_probs.cpu(),
          legal_masks=records.legal_masks.cpu(),
          outcome_logits=records.outcome_logits.cpu(),
          entropy=records.entropy.cpu(),
          policy_entropy=None if records.policy_entropy is None else records.policy_entropy.cpu(),
        ))
        done_tensor = torch.as_tensor(terminal_indices, device=device, dtype=torch.long)
        setup_outcomes.append(outcomes[done_tensor].reshape(-1).detach().cpu())
      pending_reset_indices = terminal_indices

    # The previous collection window is consumed before the next rollout.
    # This keeps terminal environments from sitting idle for one extra
    # window and matches Ataraxos' setup-update -> pool-refresh ordering.
    setup_batch, setup_targets = _sample_setup_records(
      setup_records,
      setup_outcomes,
      args.setup_train_samples,
      rng,
      device,
    )
    setup_stats = _setup_update(
      setup_learner,
      setup_optimizer,
      setup_batch,
      setup_targets,
      update,
      device,
      args.setup_epochs,
      args.setup_minibatch,
      args.setup_td_lambda,
      args.setup_gae_lambda,
    )
    if setup_batch is not None and setup_targets.numel():
      _update_ema(setup_ema, setup_model, args.ema_decay)
    _trim_setup_replay(setup_records, setup_outcomes, args.setup_replay_size)

    pool_samples = sample_setup_pool(
      setup_learner.module,
      args.envs * 2,
      rng,
      device,
      args.setup_temperature,
    )
    if len(pending_reset_indices):
      replacement = _subset_setup_samples(
        pool_samples,
        np.arange(len(pending_reset_indices), dtype=np.int32),
        device,
      )
      reset_first = (
        (np.arange(len(pending_reset_indices), dtype=np.int32) + update + rank) % 2
      ).astype(np.uint8)
      batch.reset_at(
        pending_reset_indices,
        canonical_to_engine_layouts(
          replacement.layouts.reshape(len(pending_reset_indices), 2, LAYOUT_SIZE)
        ),
        reset_first,
      )
      first[pending_reset_indices] = reset_first
      _replace_setup_samples(setup_samples, pending_reset_indices, replacement)

    rollout, steps, decisive, _, final_global = _rollout(
      move_learner,
      None,
      batch,
      config,
      device,
      first,
      opponent_team,
      update,
    )
    move_metrics = {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "samples": 0, "used_samples": 0}
    if rollout is not None:
      segments.append(rollout)
      # Two adjacent rollout windows are sufficient for the TD(lambda) target.
      # Keeping four full CUDA rollouts made long runs retain tens of GiB per
      # rank and eventually caused resume-time OOMs.
      if len(segments) > 2:
        segments.pop(0)
      if len(segments) >= 2:
        previous_length = len(segments[-2]["actions"])
        joined = _join_rollouts(segments, final_global, update)
        move_metrics = _optimize(
          move_learner,
          move_optimizer,
          joined,
          config,
          device,
          np.arange(previous_length, dtype=np.int64),
        )
    _update_ema(move_ema, move, args.ema_decay)
    pool_hash = pool_samples.pool_hash

    row = {
      "update": update,
      "env_steps_total": env_steps_total,
      "rank": rank,
      "envs": args.envs,
      "steps": steps,
      "decisive": decisive,
      "rollout_horizon": 2 * args.train_every_per_player,
      "seconds": time.perf_counter() - began,
      **move_metrics,
      **setup_stats,
      "setup_pool_hash": pool_hash,
      "cuda_allocated_gib": torch.cuda.memory_allocated(device) / (1024 ** 3),
      "cuda_reserved_gib": torch.cuda.memory_reserved(device) / (1024 ** 3),
      "cuda_max_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
    }
    gathered = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(row, gathered, dst=0)
    current_rng = _capture_rng_state(device)
    gathered_rng = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(current_rng, gathered_rng, dst=0)
    if rank == 0:
      env_steps_total += sum(int(item["steps"]) for item in gathered)
      for item in gathered:
        item["env_steps_total"] = env_steps_total
      with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"update": update, "env_steps_total": env_steps_total, "ranks": gathered}) + "\n")
      milestone = args.milestone_updates and update % args.milestone_updates == 0
      save_latest = milestone or update % args.checkpoint_every == 0 or update == start_update + args.updates - 1
      if save_latest:
        weights = {
          "format": "two-dark-ataraxos-v5", "phase": "coldstart-dynamic-setup",
          "config": vars(args), "update": update, "env_steps_total": env_steps_total,
          "model": move.state_dict(), "ema_model": move_ema.state_dict(),
          "setup_model": setup_model.state_dict(), "setup_ema_model": setup_ema.state_dict(),
        }
        if milestone:
          _atomic_torch_save(
            {**weights, "evaluation_only": True},
            output / "evaluation-schedule" / f"checkpoint-update-{update}.pt",
          )
        _atomic_torch_save({
          **weights,
          "optimizer": move_optimizer.state_dict(), "setup_optimizer": setup_optimizer.state_dict(),
          "setup_replay": _serialize_setup_replay(setup_records, setup_outcomes),
          "setup_pool_hash": pool_hash, "rng_states": gathered_rng,
          "resume_semantics": "setup pool and in-flight games are regenerated on resume",
        }, output / "latest.pt")
      print(json.dumps({"update": update, "env_steps_total": env_steps_total, "ranks": gathered}), flush=True)
    dist.barrier()
  dist.destroy_process_group()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--updates", type=int, default=3)
  parser.add_argument("--checkpoint-every", type=int, default=10)
  parser.add_argument("--milestone-updates", type=int, default=50, help="0 disables evaluation snapshots")
  parser.add_argument("--resume")
  parser.add_argument("--reset-optimizer", action="store_true")
  parser.add_argument("--envs", type=int, default=96)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--train-every-per-player", type=int, default=101)
  parser.add_argument("--history-limit", type=int, default=32)
  parser.add_argument("--width", type=int, default=384)
  parser.add_argument("--depth", type=int, default=8)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--minibatch", type=int, default=384)
  parser.add_argument("--lr-coef", type=float, default=0.5)
  parser.add_argument("--lr-ceil", type=float, default=1e-4)
  parser.add_argument("--lr-decay-power", type=float, default=1.1)
  parser.add_argument("--lr-floor", type=float, default=5e-6)
  parser.add_argument("--kl-coef", type=float, default=0.1)
  parser.add_argument("--temperature-coef", type=float, default=0.05)
  parser.add_argument("--temperature-ceil", type=float, default=0.1)
  parser.add_argument("--temperature-decay", type=float, default=0.3)
  parser.add_argument("--temperature-floor", type=float, default=0.001)
  parser.add_argument("--td-lambda", type=float, default=0.8)
  parser.add_argument("--gae-lambda", type=float, default=0.5)
  parser.add_argument("--advantage-quantile", type=float, default=0.75)
  parser.add_argument("--advantage-threshold", type=float, default=0.01)
  parser.add_argument("--grad-clip", type=float, default=0.267)
  parser.add_argument("--ema-decay", type=float, default=0.999)
  parser.add_argument("--setup-width", type=int, default=512)
  parser.add_argument("--setup-depth", type=int, default=4)
  parser.add_argument("--setup-heads", type=int, default=8)
  parser.add_argument("--setup-lr", type=float, default=5e-5)
  parser.add_argument("--setup-epochs", type=int, default=5)
  parser.add_argument("--setup-minibatch", type=int, default=1024)
  parser.add_argument("--setup-replay-size", type=int, default=32768)
  parser.add_argument("--setup-train-samples", type=int, default=8192)
  parser.add_argument("--setup-td-lambda", type=float, default=1.0)
  parser.add_argument("--setup-gae-lambda", type=float, default=1.0)
  parser.add_argument("--setup-temperature", type=float, default=1.0)
  parser.add_argument("--seed", type=int, default=20261123)
  args = parser.parse_args()
  if args.updates < 1 or args.checkpoint_every < 1 or args.milestone_updates < 0:
    parser.error("require positive --updates and --checkpoint-every, and nonnegative --milestone-updates")
  run(args)


if __name__ == "__main__":
  main()
