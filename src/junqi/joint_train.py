"""双暗联合训练：同一批自博弈对局更新行棋策略，并用终局结果更新布阵策略。"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import judge
from .agent import SetupSamples, restore_two_dark_move_weights, sample_two_dark_setup_pool
from .checkpoint import (
  BOARD_XY,
  COORDINATE_FORMAT_KEY,
  LEGACY_ZERO,
  atomic_save,
  device_rng_state,
  reconcile_metrics,
  restore_device_rng,
  training_output,
)
from .judge import CudaBatch, two_dark_setup_layouts
from .move_train import (
  SegmentConfig,
  collect_segment,
  device_for_rank,
  join_segments,
  optimize_segments,
  terminal_outcomes,
  update_ema,
)
from .networks import AtaraxosMoveNet, AtaraxosSetupNet
from .rewards import two_dark_draw_reward
from .setup_train import setup_loss


def _seat_slots(env_indices):
  # 每局占连续两个槽位，红方在前，黑方在后。
  return (env_indices[:, None] * 2 + np.arange(2, dtype=np.int64)).reshape(-1)


@torch.no_grad()
def _subset_setup_samples(samples: SetupSamples, env_indices: np.ndarray):
  return _slice_setup_samples(samples, _seat_slots(env_indices))


@torch.inference_mode()
def _replace_setup_samples(target: SetupSamples, indices: np.ndarray, replacement: SetupSamples):
  slots = _seat_slots(indices)
  flat = torch.as_tensor(slots, device=target.selected_log_probs.device)
  target.layouts[slots] = replacement.layouts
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
  red_outcome = terminal_outcomes(winner, terminal, first_tensor).to(torch.get_default_dtype())
  return terminal, torch.stack((red_outcome, -red_outcome), dim=1)


def _cat_setup_records(records):
  policy_entropies = []
  for item in records:
    if item.policy_entropy is None:
      log_behavior = item.behavior_log_probs
      finite_log = log_behavior.masked_fill(~item.legal_masks, 0.0)
      policy_entropies.append(-(log_behavior.exp() * finite_log).sum(-1))
    else:
      policy_entropies.append(item.policy_entropy)
  return SetupSamples(
    layouts=np.concatenate([item.layouts for item in records]),
    selected_log_probs=torch.cat([item.selected_log_probs for item in records]),
    behavior_log_probs=torch.cat([item.behavior_log_probs for item in records]),
    legal_masks=torch.cat([item.legal_masks for item in records]),
    outcome_logits=torch.cat([item.outcome_logits for item in records]),
    entropy=torch.cat([item.entropy for item in records]),
    policy_entropy=torch.cat(policy_entropies),
  )


def _sample_setup_records(records, outcomes, max_count, rng, device):
  """在 CPU 回放中无放回抽样，按原抽样顺序将本轮样本送入设备。"""
  ends = np.cumsum([len(item) for item in outcomes], dtype=np.int64)
  total = int(ends[-1]) if ends.size else 0
  count = min(max_count, total)
  if count <= 0:
    return None, torch.empty(0, device=device)
  if count == total:
    return _cat_setup_records(records).to(device), torch.cat(outcomes).to(device)

  indices = rng.choice(total, size=count, replace=False)
  order = np.argsort(indices)
  # 按回放块取行，合并后恢复随机顺序，所有字段和终局标签保持配对。
  groups = np.split(order, np.searchsorted(indices[order], ends[:-1]))
  selected = []
  labels = []
  start = 0
  for record, outcome, end, group in zip(records, outcomes, ends, groups):
    if group.size:
      local = indices[group] - start
      selected.append(_slice_setup_samples(record, local))
      labels.append(outcome[local])
    start = end
  restore = np.argsort(order)
  samples = _slice_setup_samples(_cat_setup_records(selected), restore)
  return samples.to(device), torch.cat(labels)[restore].to(device)


def _trim_setup_replay(records, outcomes, max_count):
  """从最早的布阵样本开始裁剪，使回放保持在容量上限内。"""
  total = sum(len(item) for item in outcomes)
  while total > int(max_count) and len(outcomes) > 1:
    total -= len(outcomes.pop(0))
    records.pop(0)
  if total > int(max_count) and outcomes:
    keep = int(max_count)
    index = torch.arange(total - keep, total, dtype=torch.long)
    records[0] = _slice_setup_samples(records[0], index)
    outcomes[0] = outcomes[0].index_select(0, index)


def _serialize_setup_replay(records, outcomes):
  if not records or not outcomes:
    return None
  merged = _cat_setup_records(records)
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
  return [
    SetupSamples(
      layouts=np.asarray(payload["layouts"], dtype=np.uint8),
      selected_log_probs=payload["selected_log_probs"].cpu(),
      behavior_log_probs=payload["behavior_log_probs"].cpu(),
      legal_masks=payload["legal_masks"].cpu(),
      outcome_logits=payload["outcome_logits"].cpu(),
      entropy=payload["entropy"].cpu(),
      policy_entropy=payload.get("policy_entropy"),
    )
  ], [payload["outcomes"].cpu()]


def _slice_setup_samples(samples: SetupSamples, indices: torch.Tensor | np.ndarray) -> SetupSamples:
  """按相同下标取出布阵、合法掩码和采样时的策略统计。"""
  index_cpu = indices.cpu().numpy() if isinstance(indices, torch.Tensor) else indices
  indices = torch.as_tensor(indices, device=samples.selected_log_probs.device, dtype=torch.long)
  return SetupSamples(
    layouts=samples.layouts[index_cpu],
    selected_log_probs=samples.selected_log_probs.index_select(0, indices),
    behavior_log_probs=samples.behavior_log_probs.index_select(0, indices),
    legal_masks=samples.legal_masks.index_select(0, indices),
    outcome_logits=samples.outcome_logits.index_select(0, indices),
    entropy=samples.entropy.index_select(0, indices),
    policy_entropy=None
    if samples.policy_entropy is None
    else samples.policy_entropy.index_select(0, indices),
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
  *,
  draw_penalty=0.0,
  draw_material_beta=0.0,
):
  """各进程按最小可用样本数划分批次，使 DDP 的反向传播次数一致。"""
  local_count = torch.tensor(
    [0 if samples is None else len(outcomes)], device=device, dtype=torch.int64
  )
  if dist.is_initialized():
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
          draw_penalty=draw_penalty,
          draw_material_beta=draw_material_beta,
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

  stats = {key: value / common_count / int(epochs) for key, value in totals.items()}
  stats["setup_samples"] = common_count
  stats["setup_epochs"] = int(epochs)
  stats["setup_batches"] = batches
  stats["setup_grad_norm"] = float(np.mean(grad_norms)) if grad_norms else 0.0
  return stats


def restore_training_config(args, checkpoint, world_size):
  """续训生成新对局，保留训练参数与原先的进程分配。"""
  saved = checkpoint["config"]
  if args.resume and not args.resume_override_config:
    rng_states = checkpoint.get("rng_states")
    saved_world_size = checkpoint.get("world_size", len(rng_states) if rng_states else world_size)
    if saved_world_size != world_size:
      raise ValueError(
        f"checkpoint used {saved_world_size} workers, got {world_size}; "
        "use --resume-override-config to change worker count"
      )
    run_options = {
      "output_dir",
      "updates",
      "checkpoint_every",
      "milestone_updates",
      "retain_every",
      "resume",
      "warm_start",
      "source_coordinate_format",
      "migrate_legacy_coordinates",
      "reset_optimizer",
      "resume_override_config",
    }
    for key in (vars(args).keys() & saved.keys()) - run_options:
      setattr(args, key, saved[key])
    # 旧联合训练在引擎中固定重复规则与无战斗上限，早期断点没有记录。
    if checkpoint.get("format") == "two-dark-ataraxos-v5":
      args.repetition_rule = saved.get("repetition_rule", "threefold")
      args.no_combat_limit = saved.get("no_combat_limit", judge.two_dark.NO_CAPTURE_LIMIT)
      args.draw_penalty = saved.get("draw_penalty", 0.0)
      args.draw_material_beta = saved.get("draw_material_beta", 0.0)

  for key in ("width", "depth", "heads", "history_limit"):
    setattr(args, key, int(saved[key]))
  if "setup_model" in checkpoint:
    for key in ("setup_width", "setup_depth", "setup_heads"):
      setattr(args, key, int(saved[key]))


def gather_checkpoint_replay(records, outcomes, rank, group):
  """在 CPU 收集各 rank 的回放，避免 NCCL 把回放搬入显存。"""
  local = _serialize_setup_replay(records, outcomes)
  if group is None:
    return [local]
  replays = [None] * dist.get_world_size(group) if rank == 0 else None
  dist.gather_object(local, replays, dst=0, group=group)
  return replays


def replay_for_rank(checkpoint, rank):
  if "setup_replay_by_rank" not in checkpoint:
    return checkpoint.get("setup_replay")
  replays = checkpoint["setup_replay_by_rank"]
  return replays[rank] if rank < len(replays) else None


def run(args):
  distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
  if distributed:
    dist.init_process_group("nccl")
  try:
    rank = dist.get_rank() if distributed else 0
    device = device_for_rank()
    replay_group = dist.new_group(backend="gloo") if distributed else None
    output = Path(args.output_dir)
    with training_output(output, args.resume):
      _run(args, rank, device, output, replay_group)
  finally:
    if distributed:
      dist.destroy_process_group()


def _run(args, rank, device, output, replay_group):
  torch.set_float32_matmul_precision("high")
  distributed = dist.is_initialized()
  world_size = dist.get_world_size() if distributed else 1
  checkpoint = None
  source_path = args.resume or args.warm_start
  if source_path:
    checkpoint = torch.load(source_path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in {
      "two-dark-ataraxos-v1",
      "two-dark-ataraxos-v2",
      "two-dark-ataraxos-v5",
    }:
      raise ValueError("unsupported two-dark checkpoint format")
    if args.resume and checkpoint.get("evaluation_only"):
      raise ValueError("evaluation snapshot has no optimizer state; resume from latest.pt")
    restore_training_config(args, checkpoint, world_size)
  seed = int(args.seed) + rank * 100003
  torch.manual_seed(seed)
  rng = np.random.default_rng(seed)

  config = SegmentConfig(
    envs=args.envs,
    draw_penalty=args.draw_penalty,
    draw_material_beta=args.draw_material_beta,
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
  move = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET,
    width=args.width,
    history_length=args.history_limit,
    depth=args.depth,
    heads=args.heads,
  ).to(device)
  move_learner = DistributedDataParallel(move, device_ids=[device.index]) if distributed else move
  move_optimizer = torch.optim.Adam(move_learner.parameters(), lr=args.lr_ceil)
  move_ema = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET,
    width=args.width,
    history_length=args.history_limit,
    depth=args.depth,
    heads=args.heads,
  ).to(device)
  move_ema.load_state_dict(move.state_dict())
  move_ema.eval()
  for p in move_ema.parameters():
    p.requires_grad_(False)

  setup_model = AtaraxosSetupNet(
    width=args.setup_width, depth=args.setup_depth, heads=args.setup_heads
  ).to(device)
  setup_learner = (
    DistributedDataParallel(setup_model, device_ids=[device.index]) if distributed else setup_model
  )
  setup_optimizer = torch.optim.Adam(setup_learner.parameters(), lr=args.setup_lr)
  setup_ema = AtaraxosSetupNet(
    width=args.setup_width, depth=args.setup_depth, heads=args.setup_heads
  ).to(device)
  setup_ema.load_state_dict(setup_model.state_dict())
  setup_ema.eval()
  for p in setup_ema.parameters():
    p.requires_grad_(False)

  start_update = 1
  env_steps_total = 0
  coordinate_format = BOARD_XY
  if checkpoint is not None:
    coordinate_format = restore_two_dark_move_weights(
      checkpoint,
      move,
      move_ema,
      source_format=args.source_coordinate_format,
      migrate=args.migrate_legacy_coordinates,
      keep_optimizer=args.resume and not args.reset_optimizer,
    )
    if "setup_model" in checkpoint:
      setup_model.load_state_dict(checkpoint["setup_model"])
      setup_ema.load_state_dict(checkpoint.get("setup_ema_model", checkpoint["setup_model"]))
    if args.resume and not args.reset_optimizer:
      if "optimizer" in checkpoint:
        move_optimizer.load_state_dict(checkpoint["optimizer"])
      if "setup_optimizer" in checkpoint:
        setup_optimizer.load_state_dict(checkpoint["setup_optimizer"])
    if args.resume:
      start_update = int(checkpoint["update"]) + 1
      env_steps_total = int(checkpoint.get("env_steps_total", 0))
      rng_states = checkpoint.get("rng_states")
      if rng_states is not None and rank < len(rng_states):
        restore_device_rng(rng_states[rank], device)
        if "numpy_rng" in rng_states[rank]:
          rng.bit_generator.state = rng_states[rank]["numpy_rng"]

  setup_samples = sample_two_dark_setup_pool(
    setup_model, args.envs * 2, rng, device, args.setup_temperature
  )
  layouts = two_dark_setup_layouts(
    setup_samples.layouts.reshape(args.envs, 2, len(judge.two_dark.DEPLOYMENT_CELLS))
  )
  first = np.arange(args.envs, dtype=np.uint8) % 2
  batch = CudaBatch(
    layouts,
    ruleset=judge.two_dark.RULESET,
    first=first,
    history_limit=args.history_limit,
    legal_width=512,
    device=device,
    repetition_rule=args.repetition_rule,
    no_combat_limit=args.no_combat_limit,
    ply_limit=args.max_plies,
  )
  opponent_team = torch.full((args.envs,), -1, dtype=torch.int32, device=device)
  segments = []
  setup_records, setup_outcomes = _deserialize_setup_replay(
    replay_for_rank(checkpoint, rank) if args.resume else None
  )
  for index, targets in enumerate(setup_outcomes):
    if targets.ndim == 1:
      targets = torch.stack((targets, torch.full_like(targets, -1)), dim=-1)
    if args.draw_material_beta:
      # Older replays label the outcome but lack terminal material for drawn games.
      known = (targets[:, 0] != 0) | (targets[:, 1] >= 0)
      keep = torch.where(known)[0]
      setup_records[index] = _slice_setup_samples(setup_records[index], keep)
      targets = targets[keep]
    setup_outcomes[index] = targets
  final_global = None
  final_remaining = None
  if rank == 0:
    if args.resume:
      reconcile_metrics(output / "metrics.jsonl", start_update - 1)
    if args.milestone_updates:
      (output / "evaluation-schedule").mkdir(exist_ok=True)
    if args.retain_every:
      (output / "retained").mkdir(exist_ok=True)
  if distributed:
    dist.barrier()

  for update in range(start_update, start_update + args.updates):
    began = time.perf_counter()
    pending_reset_indices = np.empty(0, dtype=np.int32)
    if final_global is not None:
      terminal, outcomes = _setup_outcomes(final_global, first, device)
      terminal_indices = (
        torch.nonzero(terminal, as_tuple=False).flatten().cpu().numpy().astype(np.int32)
      )
      if len(terminal_indices):
        records = _subset_setup_samples(setup_samples, terminal_indices)
        setup_records.append(records.to("cpu"))
        done_tensor = torch.as_tensor(terminal_indices, device=device, dtype=torch.long)
        labels = outcomes[done_tensor].reshape(-1)
        pieces = final_remaining[done_tensor].repeat_interleave(2)
        setup_outcomes.append(torch.stack((labels, pieces), dim=-1).cpu())
      pending_reset_indices = terminal_indices

    # 先消费上个片段已结束的对局，再更新布阵池并重置相应环境。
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
      draw_penalty=args.draw_penalty,
      draw_material_beta=args.draw_material_beta,
    )
    if setup_batch is not None and setup_targets.numel():
      update_ema(setup_ema, setup_model, args.ema_decay)
    _trim_setup_replay(setup_records, setup_outcomes, args.setup_replay_size)

    pool_samples = sample_two_dark_setup_pool(
      setup_model,
      args.envs * 2,
      rng,
      device,
      args.setup_temperature,
    )
    if len(pending_reset_indices):
      replacement = _subset_setup_samples(
        pool_samples,
        np.arange(len(pending_reset_indices), dtype=np.int32),
      )
      reset_first = (
        (np.arange(len(pending_reset_indices), dtype=np.int32) + update + rank) % 2
      ).astype(np.uint8)
      batch.reset_at(
        pending_reset_indices,
        two_dark_setup_layouts(
          replacement.layouts.reshape(
            len(pending_reset_indices), 2, len(judge.two_dark.DEPLOYMENT_CELLS)
          )
        ),
        reset_first,
      )
      first[pending_reset_indices] = reset_first
      _replace_setup_samples(setup_samples, pending_reset_indices, replacement)

    rollout, steps, decisive, _, final_global = collect_segment(
      move_learner,
      None,
      batch,
      config,
      device,
      first,
      opponent_team,
      update,
    )
    final_remaining = rollout["final_remaining"]
    draws = (final_global[:, 4] != 0) & (final_global[:, 5] < 0)
    ply_draws = draws & (final_global[:, 2] >= args.max_plies)
    quiet_draws = draws & ~ply_draws & (final_global[:, 3] >= args.no_combat_limit)
    if not args.no_combat_limit:
      quiet_draws = torch.zeros_like(draws)
    draw_count, ply_count, quiet_count, remaining_sum = torch.stack(
      (draws.sum(), ply_draws.sum(), quiet_draws.sum(), (final_remaining * draws).sum())
    ).tolist()
    mean_remaining = remaining_sum / draw_count if draw_count else None
    move_metrics = {
      "loss": 0.0,
      "policy_loss": 0.0,
      "value_loss": 0.0,
      "entropy": 0.0,
      "samples": 0,
      "used_samples": 0,
    }
    if rollout is not None:
      segments.append(rollout)
      # 保留相邻两个片段，后一段为前一段提供 TD 后继，同时限制显存占用。
      if len(segments) > 2:
        segments.pop(0)
      if len(segments) >= 2:
        previous_length = len(segments[-2]["actions"])
        joined = join_segments(segments, final_global, update)
        move_metrics = optimize_segments(
          move_learner,
          move_optimizer,
          joined,
          config,
          device,
          np.arange(previous_length, dtype=np.int64),
        )
    update_ema(move_ema, move, args.ema_decay)
    pool_hash = pool_samples.pool_hash

    row = {
      "update": update,
      "env_steps_total": env_steps_total,
      "rank": rank,
      "envs": args.envs,
      "steps": steps,
      "decisive": decisive,
      "draws": draw_count,
      "ply_limit_draws": ply_count,
      "no_combat_draws": quiet_count,
      "repetition_draws": draw_count - ply_count - quiet_count,
      "mean_draw_remaining_pieces": mean_remaining,
      "mean_draw_reward": (
        two_dark_draw_reward(args.draw_penalty, args.draw_material_beta, mean_remaining)
        if draw_count
        else None
      ),
      "draw_penalty": args.draw_penalty,
      "draw_material_beta": args.draw_material_beta,
      "repetition_rule": args.repetition_rule,
      "no_combat_limit": args.no_combat_limit,
      "max_plies": args.max_plies,
      "rollout_horizon": 2 * args.train_every_per_player,
      "seconds": time.perf_counter() - began,
      **move_metrics,
      **setup_stats,
      "setup_pool_hash": pool_hash,
      "cuda_allocated_gib": torch.cuda.memory_allocated(device) / (1024**3),
      "cuda_reserved_gib": torch.cuda.memory_reserved(device) / (1024**3),
      "cuda_max_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
    }
    milestone = args.milestone_updates and update % args.milestone_updates == 0
    retain = args.retain_every and update % args.retain_every == 0
    save_latest = (
      milestone
      or retain
      or update % args.checkpoint_every == 0
      or update == start_update + args.updates - 1
    )
    gathered = [row] if not distributed else [None] * world_size if rank == 0 else None
    if distributed:
      dist.gather_object(row, gathered, dst=0)
    if save_latest:
      current_rng = {**device_rng_state(device), "numpy_rng": rng.bit_generator.state}
      gathered_rng = (
        [current_rng] if not distributed else [None] * world_size if rank == 0 else None
      )
      if distributed:
        dist.gather_object(current_rng, gathered_rng, dst=0, group=replay_group)
      setup_replays = gather_checkpoint_replay(setup_records, setup_outcomes, rank, replay_group)
    if rank == 0:
      env_steps_total += sum(int(item["steps"]) for item in gathered)
      for item in gathered:
        item["env_steps_total"] = env_steps_total
      with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(
          json.dumps({"update": update, "env_steps_total": env_steps_total, "ranks": gathered})
          + "\n"
        )
      if save_latest:
        weights = {
          "format": "two-dark-ataraxos-v5",
          "phase": (
            checkpoint.get("phase", "dynamic-setup")
            if args.resume
            else "warmstart-dynamic-setup"
            if args.warm_start
            else "coldstart-dynamic-setup"
          ),
          COORDINATE_FORMAT_KEY: coordinate_format,
          "config": vars(args),
          "update": update,
          "env_steps_total": env_steps_total,
          "model": move.state_dict(),
          "ema_model": move_ema.state_dict(),
          "setup_model": setup_model.state_dict(),
          "setup_ema_model": setup_ema.state_dict(),
        }
        if milestone:
          atomic_save(
            {**weights, "evaluation_only": True},
            output / "evaluation-schedule" / f"checkpoint-update-{update}.pt",
          )
        state = {
          **weights,
          "optimizer": move_optimizer.state_dict(),
          "setup_optimizer": setup_optimizer.state_dict(),
          "setup_replay": setup_replays[0],
          "setup_replay_by_rank": setup_replays,
          "world_size": world_size,
          "setup_pool_hash": pool_hash,
          "rng_states": gathered_rng,
          "resume_semantics": "setup pool and in-flight games are regenerated on resume",
        }
        atomic_save(state, output / "latest.pt")
        if retain:
          atomic_save(state, output / "retained" / f"checkpoint-update-{update}.pt")
      print(
        json.dumps({"update": update, "env_steps_total": env_steps_total, "ranks": gathered}),
        flush=True,
      )
    if distributed:
      dist.barrier()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--updates", type=int, default=3)
  parser.add_argument("--checkpoint-every", type=int, default=10)
  parser.add_argument(
    "--milestone-updates", type=int, default=50, help="0 disables evaluation snapshots"
  )
  parser.add_argument(
    "--retain-every", type=int, default=0, help="archive a full resume snapshot every N updates"
  )
  source = parser.add_mutually_exclusive_group()
  source.add_argument("--resume")
  source.add_argument(
    "--warm-start", help="initialize model weights and start a new training timeline"
  )
  parser.add_argument("--source-coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument(
    "--migrate-legacy-coordinates",
    action="store_true",
    help="convert legacy weights to train on actual coordinates",
  )
  parser.add_argument("--reset-optimizer", action="store_true")
  parser.add_argument(
    "--resume-override-config",
    action="store_true",
    help="use command-line training settings when resuming",
  )
  parser.add_argument("--envs", type=int, default=96)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--no-combat-limit", type=int, default=100)
  parser.add_argument(
    "--repetition-rule", choices=judge.TWO_DARK_REPETITION_MODES, default="two-square"
  )
  parser.add_argument("--draw-penalty", type=float, default=0.02)
  parser.add_argument("--draw-material-beta", type=float, default=0.2)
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
    parser.error(
      "require positive --updates and --checkpoint-every, and nonnegative --milestone-updates"
    )
  if (args.source_coordinate_format or args.migrate_legacy_coordinates) and not (
    args.resume or args.warm_start
  ):
    parser.error("coordinate options require --resume or --warm-start")
  if not 1 <= args.max_plies <= judge.two_dark.MAX_PLY or args.no_combat_limit < 0:
    parser.error("invalid two-dark ply limits")
  if args.retain_every < 0:
    parser.error("--retain-every must be nonnegative")
  if any(not math.isfinite(x) or x < 0 for x in (args.draw_penalty, args.draw_material_beta)):
    parser.error("draw costs must be finite and nonnegative")
  if args.draw_penalty + args.draw_material_beta >= 1:
    parser.error("the maximum draw penalty must remain smaller than a loss")
  run(args)


if __name__ == "__main__":
  main()
