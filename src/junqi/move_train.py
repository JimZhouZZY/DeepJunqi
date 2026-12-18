"""行棋训练入口：完整对局、分段 PPO 与启发式教师模仿。"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, fields
from functools import cached_property, lru_cache
from itertools import count
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from . import (
  CELLS,
  MAX_HISTORY,
  NO_ACTION,
  PASS_ACTION,
  PASS_LIMIT,
  QUIET_LIMIT,
  SEATS,
  Batch,
  judge,
  rewards,
)
from .agent import (
  load_move_weights,
  make_move_network,
  make_policy,
  masked_action_logits,
  mirror_four_dark_openings,
  pad_legal,
  restore_two_dark_move_weights,
  sample_actions,
  subset_legal,
  subset_observation,
  tensor_observation,
)
from .checkpoint import (
  BOARD_XY,
  COORDINATE_FORMAT_KEY,
  LEGACY_ZERO,
  atomic_save,
  checkpoint_state,
  device_rng_state,
  move_checkpoint_weights,
  move_config,
  read_checkpoint,
  reconcile_metrics,
  restore_device_rng,
  restore_rng,
  rng_state,
  save_progress,
  training_output,
  write_json,
)
from .heuristics import HEURISTICS, HiddenMacV7Teacher
from .judge import CudaBatch
from .networks import DEFAULT_ATARAXOS_HISTORY, AtaraxosMoveNet, _AtaraxosQuietDrawNet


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
  max_plies: int = 0
  length_penalty_start: int = 500
  length_penalty: float = 0.0
  terminal_material: float = 0.0
  headquarters_material: float = 1.0
  replay_start_library: str = ""
  replay_start_fraction: float = 0.0
  opening_plies: int = 0
  opening_weight: float = 1.0
  allow_pass: bool = False

  @property
  def reward_penalty_scale(self):
    return self.quiet_draw_penalty or (1.0 if self.max_plies else 0.0)


class TimeBudgetReached(Exception):
  """The current complete-game update did not fit the requested time budget."""


def visible_device_index(local_rank):
  """本地序号落在哪张卡上。卡比 rank 少时按可见卡数取模，几个 rank 共用一张。

  集群上同事要用卡时，把 CUDA_VISIBLE_DEVICES 收窄就能接着跑：rank 数不动，
  world_size 不动，断点照常精确恢复；每个 rank 的 envs 也不动，所以每轮的局数
  和代数轴的含义都不受影响，只是慢，并且每张卡要吃下多个 rank 的显存。
  """
  count = torch.cuda.device_count()
  if count <= 0:
    raise ValueError("CUDA requested but no device is visible")
  return local_rank % count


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
        self.device = torch.device("cuda", visible_device_index(self.local_rank))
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
    if self.size <= 1:
      return
    # NCCL 不许两个 rank 落在同一张卡上（"Duplicate GPU detected"），所以卡被收窄、
    # 几个 rank 共用一张时改走 gloo。梯度同步会经过主机内存，但这里一次更新的时间
    # 由自对弈采集主导，换来的是 world_size 不变、断点照常精确恢复。
    shared = self.device.type == "cuda" and self.size > torch.cuda.device_count()
    backend = "gloo" if shared or self.device.type != "cuda" else "nccl"
    dist.init_process_group(backend=backend)

  def close(self):
    if self.size > 1:
      dist.destroy_process_group()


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
    material=None,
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
        material,
      )
    )

  # 终局后拼接轨迹，为已经淘汰的席位也保留本队最终回报。
  def finish(self, absolute_winner, quiet_draw_fraction=None, *, finish_plies=None, config=None):
    obs, ids, lengths, environments, seats, indices, logprobs, behavior, outcomes, material = zip(
      *self.chunks
    )
    self.obs = {key: np.concatenate([chunk[key] for chunk in obs]) for key in obs[0]}
    self.ids = np.concatenate(ids)
    self.offsets = np.concatenate(([0], np.cumsum(np.concatenate(lengths))))
    self.indices = np.concatenate(indices)
    self.logprobs = np.concatenate(logprobs)
    self.behavior = np.concatenate(behavior) if behavior[0] is not None else None
    env, seat = np.concatenate(environments), np.concatenate(seats)
    self.targets = rewards.four_dark_outcomes(absolute_winner[env], seat)
    # 这一席决策时两队的子力差，按本席所属队计正负；采样器各席轮到时各记一次。
    self.material = np.concatenate(material) if material[0] is not None else None
    self.outcome_probs = np.concatenate(outcomes) if outcomes[0] is not None else None
    if self.outcome_probs is not None:
      self.trajectories = env * SEATS + seat
      self.frame_lengths = [len(frame) for frame in environments]
    if quiet_draw_fraction is not None:
      # 按队计分时每席扣的是对家还剩多少，所以取与本席相反的那一列。
      self.quiet_draw_fraction = (
        quiet_draw_fraction[env]
        if quiet_draw_fraction.ndim == 1
        else quiet_draw_fraction[env, 1 - seat % 2]
      )
      self.quiet_draw_prediction = self.outcome_probs[:, 3].copy()
      self.outcome_probs = self.outcome_probs[:, :3].copy()
    if config is not None and config.max_plies:
      self.terminal_returns = rewards.four_dark_terminal_reward(
        self.targets,
        self.quiet_draw_fraction,
        config.quiet_draw_penalty,
        plies=finish_plies[env],
        length_penalty_start=config.length_penalty_start,
        max_plies=config.max_plies,
        length_penalty=config.length_penalty,
      )
    self.chunks.clear()

  def __len__(self):
    return len(self.indices)

  def inputs(self, rows, device, spans=None):
    """`spans` 分开记主机取数和搬运等待：前者不随 GPU 变快而缩短，后者会。"""
    mark = time.perf_counter()
    selected = subset_observation(self.obs, rows)
    ids, offsets = subset_legal(self.ids, self.offsets, rows)
    packed = pad_legal(ids, offsets)
    if spans is not None:
      spans["gather_host"] += time.perf_counter() - mark
      mark = time.perf_counter()
    obs = tensor_observation(selected, device)
    if "quiet_draw_cap" in selected:
      obs["quiet_draw_cap"] = torch.from_numpy(selected["quiet_draw_cap"]).to(device)
    legal = torch.from_numpy(packed).to(device)
    if spans is not None:
      spans["copy_wait"] += time.perf_counter() - mark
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
        # 以下是 CUDA 采样器的分段；"wait" 是主机阻塞等 GPU 的时间，约等于 GPU 忙的时间，
        # 其余各段是主机在忙而 GPU 闲着。
        "read",
        "wait",
        "gather",
        "infer",
        "transfer",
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
  behavior = F.log_softmax(logits, dim=1) if track_behavior else None
  moves, local, log_prob = sample_actions(logits, legal_tensor, logprobs=behavior)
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


def _opponent_results(winner, opponent_team, capped):
  """从冻结对手的视角统计赛果，步数截断单列。"""
  games = len(winner)
  wins = int(np.count_nonzero((winner >= 0) & (winner == opponent_team) & ~capped))
  draws = int(np.count_nonzero((winner < 0) & ~capped))
  cutoffs = int(capped.sum())
  return games, wins, games - wins - draws - cutoffs, draws, cutoffs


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


def _quiet_draw_mask(state):
  # 退场胜负先于静默结算。两队同时出局时，即使计数恰为上限，也属于退场和棋。
  return (
    (state[:, 4] != 0)
    & (state[:, 5] < 0)
    & (state[:, 3] == QUIET_LIMIT)
    & state[:, 6:10].any(axis=1)
  )


def _terminal_results(state, first, config):
  capped = state[:, 2] >= config.max_plies if config.max_plies else np.zeros(len(state), dtype=bool)
  relative_winner = state[:, 5]
  winner = np.where(~capped & (relative_winner >= 0), (relative_winner + first) % 2, -1)
  return winner, capped


def _bounded_penalty_prediction(value, inputs, config):
  if config.max_plies:
    return value.clamp(0, 2 / config.reward_penalty_scale)
  return value.clamp_min(0).minimum(inputs["quiet_draw_cap"])


def _rollout_predictions(model, inputs, legal, config):
  if config.reward_penalty_scale:
    logits, outcome, quiet = training_forward(
      model, inputs, legal, config, return_quiet_draw_value=True
    )
    return logits, outcome, _bounded_penalty_prediction(quiet, inputs, config)
  if config.architecture == "ataraxos":
    logits, outcome = training_forward(model, inputs, legal, config, return_outcome_logits=True)
    return logits, outcome, None
  logits, _ = training_forward(model, inputs, legal, config)
  return logits, None, None


def _penalty_cap(config, cells, collisions):
  owner = cells[:, :, 1]
  if config.quiet_draw_penalty_basis == "remaining-pieces":
    count = (owner >= 0).sum(axis=1)
  elif config.quiet_draw_penalty_basis == "opponent-pieces":
    # canonical 观测把行动席转到 0，对家因此恒为 1 和 3。棋子归属是公开信息，
    # 所以这个上界用的全是该席看得见的东西，辅助头预测它不会凭空多出方差。
    count = ((owner == 1) | (owner == 3)).sum(axis=1)
  else:
    count = rewards.four_dark_collision_deficit(collisions, config.quiet_draw_collision_limit)
  return rewards.four_dark_quiet_fraction(
    count, config.quiet_draw_penalty_basis, config.quiet_draw_collision_limit
  )


def _update_seat_worth(seat_worth, environments, acting, cells, headquarters_material=1.0):
  """记下行动席此刻的子力，并把已经没有棋子的席位清零。

  canonical 观测把行动席转到 0，归属栏 k 对应绝对席位 (行动席 + k) % SEATS。棋种只有本席的
  是明的，所以每席在轮到自己时各记一次，四席凑齐才是两队的全貌；一席退场后棋子全部离盘，
  它的子力要随之归零，否则本队会一直拿着这笔虚账。

  headquarters_material 转交给子力表：大本营是单向的，走进去的子再也出不来，记零就是在那
  一手当场把它划掉。本席的棋种在本席观测里全是明的，无论它落在谁家的大本营，所以八格一并扣。
  """
  seat_worth[environments, acting] = rewards.four_dark_seat_worth(
    cells[:, :, 2], headquarters_material
  )

  owner = cells[:, :, 1]
  for offset in range(1, SEATS):
    gone = ~(owner == offset).any(axis=1)
    if gone.any():
      seat_worth[environments[gone], (acting[gone] + offset) % SEATS] = 0.0


def _team_material(seat_worth, environments, acting):
  """两队子力差，按行动席所属队计正负。"""
  mine = seat_worth[environments, acting] + seat_worth[environments, (acting + 2) % SEATS]
  theirs = (
    seat_worth[environments, (acting + 1) % SEATS] + seat_worth[environments, (acting + 3) % SEATS]
  )
  return (mine - theirs).astype(np.float32)


def _terminal_team_pieces(owner, state, first):
  """终局两队各剩多少子，按绝对队别排成两列。

  canonical 观测把行动席转到 0，同队是 0 和 2、对家是 1 和 3；旋转保奇偶，所以只要
  知道终局行动席属于哪一队，就能把这两半对回绝对队别。
  """
  acting = (first - state[:, 11]) % SEATS
  rows = np.arange(len(state))
  pieces = np.empty((len(state), 2), dtype=np.int64)
  pieces[rows, acting % 2] = ((owner == 0) | (owner == 2)).sum(axis=1)
  pieces[rows, 1 - acting % 2] = ((owner == 1) | (owner == 3)).sum(axis=1)
  return pieces


def _finish_collection(rollout, config, state, first, plies, collisions, pieces, remaining):
  """两种裁判使用相同的终局回报和统计口径，截断优先于静默和棋。"""
  winner, capped = _terminal_results(state, first, config)
  stats = {
    "games": len(first),
    "plies": plies,
    "draws": int(np.count_nonzero((winner < 0) & ~capped)),
  }
  if config.max_plies:
    stats["length_cutoffs"] = int(capped.sum())
  if remaining is not None:
    stats["pass_actions"] = int((PASS_LIMIT - remaining).sum())
    stats["pass_limit_eliminations"] = int(np.count_nonzero(remaining == 0))

  quiet_fraction = None
  if collisions is not None:
    quiet = _quiet_draw_mask(state) & ~capped
    if pieces is not None:
      count = pieces
      stats["quiet_draw_remaining_pieces"] = int(count[quiet].sum())
    else:
      count = rewards.four_dark_collision_deficit(collisions, config.quiet_draw_collision_limit)
      stats["quiet_draw_deficit"] = int(count[quiet].sum())
    fraction = rewards.four_dark_quiet_fraction(
      count.astype(np.float32), config.quiet_draw_penalty_basis, config.quiet_draw_collision_limit
    )
    # 对方余子口径下 fraction 每局两列，一队一个；其余口径两队同罚，仍是一列。
    quiet_fraction = (
      fraction * (quiet if fraction.ndim == 1 else quiet[:, None])
      if config.quiet_draw_penalty
      else np.zeros_like(fraction)
    )
    penalized = quiet_fraction if quiet_fraction.ndim == 1 else quiet_fraction.any(axis=1)
    stats.update(
      collisions=int(collisions.sum()),
      quiet_draws=int(quiet.sum()),
      zero_collision_quiet_draws=int(np.count_nonzero(quiet & (collisions == 0))),
      penalized_quiet_draws=int(np.count_nonzero(penalized)),
    )

  rollout.finish(winner, quiet_fraction, finish_plies=state[:, 2], config=config)
  stats["samples"] = len(rollout)
  return stats, winner, capped


_TRANSFER_ROWS = 65536


@dataclass
class _Frame:
  observation: dict[str, torch.Tensor]
  legal: torch.Tensor
  lengths: np.ndarray
  environment: np.ndarray
  indices: torch.Tensor
  logprobs: torch.Tensor
  behavior: torch.Tensor | None
  outcomes: torch.Tensor


def _transfer_frames(frames, rollout, first, seat_worth=None, headquarters_material=1.0):
  # 各帧独立保存当步张量，裁判可复用观测缓冲；积满一批后再传回主机。
  observation = {
    key: torch.cat([frame.observation[key] for frame in frames]).cpu().numpy()
    for key in frames[0].observation
    if key not in ("pass_history", "pass_remaining")
  }
  if "pass_history" in frames[0].observation:
    pass_history = torch.cat([frame.observation["pass_history"] for frame in frames])
    pass_remaining = torch.cat([frame.observation["pass_remaining"] for frame in frames])
    # 两块小张量合为一次设备到主机传输，分别保留历史与额度的原始 dtype。
    packed = torch.cat((pass_history, pass_remaining.view(torch.int8)), dim=1).cpu().numpy()
    observation["pass_history"] = packed[:, :-SEATS]
    observation["pass_remaining"] = packed[:, -SEATS:].view(np.uint8)
  legal = torch.cat([frame.legal.flatten() for frame in frames]).cpu().numpy()
  valid = legal >= 0
  ids = legal[valid]
  lengths = np.concatenate([frame.lengths for frame in frames])
  offsets = np.concatenate(([0], np.cumsum(lengths)))
  environment = np.concatenate([frame.environment for frame in frames])
  seats = (first[environment] - observation["global"][:, 11]) % SEATS
  indices = torch.cat([frame.indices for frame in frames]).cpu().numpy()
  logprobs = torch.cat([frame.logprobs for frame in frames]).cpu().numpy()
  outcomes = torch.cat([frame.outcomes for frame in frames]).cpu().numpy()
  behavior = None
  if frames[0].behavior is not None:
    behavior = torch.cat([frame.behavior.flatten() for frame in frames]).cpu().numpy()[valid]

  material = None
  if seat_worth is not None:
    # 子力按时间顺序累积，所以要逐帧推进；帧内每局至多一次决策，帧内无先后之分。
    material = np.empty(len(environment), dtype=np.float32)
    start = 0
    for frame in frames:
      rows = slice(start, start + len(frame.environment))
      acting = seats[rows]
      _update_seat_worth(
        seat_worth, environment[rows], acting, observation["cells"][rows], headquarters_material
      )
      material[rows] = _team_material(seat_worth, environment[rows], acting)
      start += len(frame.environment)

  rollout.add(
    observation, ids, offsets, environment, seats, indices, logprobs, behavior, outcomes, material
  )
  frames.clear()


def _check_cuda_setup(config, setup):
  if (
    not setup
    or config.random_setup_fraction
    or config.greedy_fraction
    or config.imitation_updates
    or config.architecture != "ataraxos"
  ):
    raise ValueError("CUDA judge requires human setups and pure Ataraxos self-play")


class MidgameLibrary:
  """人类复盘按局存：布阵、首席、方向，外加整段着法和可切到第几手。

  切点在建批时现抽，不在建库时定死。相邻切点共用同一段前缀，所以一局一条就覆盖了这一局
  窗内的每一个切点——三万多局换来四百多万个起手局面，而把每个切点各存一份要上 GB。
  """

  def __init__(self, path):
    self.path = path
    with np.load(path) as data:
      self.layouts = data["layouts"]
      self.first = data["first"]
      self.direction = data["direction"]
      # 设备采样器吃的是行动席视角的着法。绝对着法只有核对时才用，每个 rank 一份要三十多
      # 兆，所以放着不读，要的时候再去取。
      self.canonical = data["canonical"]
      self.limit = data["limit"]
      self.low, self.high = (int(bound) for bound in data["window"])
    if not len(self.limit):
      raise ValueError(f"empty midgame library: {path}")
    if self.direction.shape != self.limit.shape or not np.isin(self.direction, (-1, 1)).all():
      raise ValueError(f"expected one direction (+1 or -1) per game: {path}")
    if (self.limit <= self.low).any():
      raise ValueError(f"midgame library holds games with no cut point: {path}")

  @cached_property
  def prefix(self):
    """绝对着法，给 CPU 裁判核对用；训练这条路不碰它。"""
    with np.load(self.path) as data:
      return data["prefix"]

  def __len__(self):
    return len(self.limit)

  def cut_points(self):
    """窗内一共有多少个起手局面。"""
    return int((self.limit - self.low).sum())

  def draw(self, rng, count):
    """抽 count 局，每局再抽一个切点；返回局号与切到第几手。

    先抽局再抽切点，于是每局等权。按切点均匀会偏向长局，那是另一种口径，这里不取：
    长局本来就少，给它们加权等于让残局挤掉中局。
    """
    picks = rng.integers(len(self), size=count)
    spread = self.limit[picks] - self.low
    return picks, self.low + (rng.random(count) * spread).astype(np.int32)


@lru_cache(maxsize=2)
def _load_midgame(path):
  return MidgameLibrary(path)


def load_midgame_library(config):
  """按配置取中局库；占比为零或没给路径就返回 None，整条路径回到原样。"""
  if not config.replay_start_fraction or not config.replay_start_library:
    return None
  if not 0.0 < config.replay_start_fraction <= 1.0:
    raise ValueError("replay start fraction must fall in (0, 1]")
  return _load_midgame(config.replay_start_library)


def midgame_openings(library, rows, picks, layouts, first):
  """只替换抽中的开局，返回与顺时针裁判和模型共用的行动席视角前缀。"""
  layouts[rows] = library.layouts[picks]
  first[rows] = library.first[picks]
  prefixes = library.canonical[picks]
  reverse = library.direction[picks] == -1
  if reverse.any():
    selected = rows[reverse]
    layouts[selected], first[selected], prefixes[reverse] = mirror_four_dark_openings(
      layouts[selected], first[selected], prefixes[reverse]
    )
  return prefixes


def midgame_seat_worth(batch, headquarters_material):
  """按当前盘面给四席各记一次子力：每席的棋种只在它自己的观测里是明的。"""
  worth = np.empty((batch.size, SEATS), dtype=np.float32)
  for seat in range(SEATS):
    observed, _, _ = batch.read(viewer=seat)
    kinds = observed["cells"][:, :, 2].cpu().numpy()
    worth[:, seat] = rewards.four_dark_seat_worth(kinds, headquarters_material)
  return worth


def collect_gpu(model, config, rng, device, deadline, setup, profile=None):
  _check_cuda_setup(config, setup)
  # 与 CPU 采样器按相同顺序消耗阵型和对手分配的随机数。
  rng.integers(2**63, dtype=np.int64)
  layouts = setup.sample_layouts(rng, config.envs)
  assign_opponents(config, rng)
  first = np.arange(config.envs) % SEATS
  # 一部分局从人类复盘的中局开打；随机数在这里一次抽完，不打断后面的顺序。
  midgame = load_midgame_library(config)
  if midgame is not None:
    count = round(config.envs * config.replay_start_fraction)
    rows = rng.choice(config.envs, count, replace=False)
    picks, cuts = midgame.draw(rng, count)
    prefixes = midgame_openings(midgame, rows, picks, layouts, first)

  batch = CudaBatch(
    layouts,
    first,
    history_limit=config.history_limit,
    device=device,
    library=config.cuda_judge_library,
    allow_pass=config.allow_pass,
  )
  if midgame is not None:
    batch.replay_at(rows, prefixes, cuts)

  rollout = Rollout()
  moves = torch.empty(config.envs, dtype=torch.int32, device=device)
  collisions = torch.zeros_like(moves) if config.reward_penalty_scale else None
  frames = []
  frame_lengths = []
  pending_rows = 0
  # 各席在轮到自己时刷新自己的子力；开局满员，中局开打则按当下盘面先数一遍。
  seat_worth = None
  if config.terminal_material:
    seat_worth = np.full((config.envs, SEATS), rewards.FOUR_DARK_TEAM_WORTH / 2, dtype=np.float32)
    if midgame is not None:
      seat_worth[rows] = midgame_seat_worth(batch, config.headquarters_material)[rows]
  model.eval()

  with torch.inference_mode():
    while True:
      check_deadline(deadline)
      tick = time.perf_counter()
      observed, legal, counts = batch.read()
      if config.use_capture_counts and "capture_counts" not in observed:
        raise RuntimeError("Ataraxos training requires the rebuilt CUDA judge with capture_counts")
      pending = torch.stack((counts, observed["global"][:, 4]))
      if profile is not None:
        profile.stages["read"] += time.perf_counter() - tick
        tick = time.perf_counter()
      # 这一步阻塞主机直到裁判与上一手的推理都算完，所以它就是 GPU 忙的那段。
      metadata = pending.cpu().numpy()
      if profile is not None:
        profile.stages["wait"] += time.perf_counter() - tick
        tick = time.perf_counter()
      # 完整对局批量从第 0 步同步推进，未结束的对局同一步达到上限。
      active = np.flatnonzero(metadata[1] == 0)
      if not len(active):
        break
      lengths = metadata[0, active]
      width = max(1, int(lengths.max()))
      active_gpu = torch.as_tensor(active, device=device)
      inputs = {
        key: value.index_select(0, active_gpu)
        for key, value in observed.items()
        if config.use_capture_counts or key != "capture_counts"
      }
      legal_gpu = legal[:, :width].index_select(0, active_gpu)
      if collisions is not None:
        hits = collisions[active_gpu] if config.quiet_draw_penalty_basis == "collisions" else None
        inputs["quiet_draw_cap"] = _penalty_cap(config, inputs["cells"], hits)
      if profile is not None:
        profile.stages["gather"] += time.perf_counter() - tick
        tick = time.perf_counter()
      logits, outcome_logits, quiet = _rollout_predictions(model, inputs, legal_gpu, config)
      behavior = F.log_softmax(logits, dim=1) if config.target_kl > 0 else None
      selected, indices, logprobs = sample_actions(logits, legal_gpu, logprobs=behavior)
      outcomes = F.softmax(outcome_logits, dim=1)
      if quiet is not None:
        outcomes = torch.cat((outcomes, quiet[:, None]), dim=1)

      moves.fill_(NO_ACTION).index_copy_(0, active_gpu, selected)
      if collisions is not None:
        rows = torch.arange(len(active), device=device)
        collision = inputs["cells"][rows, selected % CELLS, 1] >= 0
        if config.allow_pass:
          collision &= selected != PASS_ACTION
        collisions.index_add_(0, active_gpu, collision.to(torch.int32))
      batch.step(moves)
      if profile is not None:
        profile.stages["infer"] += time.perf_counter() - tick
        profile.active_ticks[len(active)] += 1
        tick = time.perf_counter()
      frames.append(
        _Frame(inputs, legal_gpu, lengths, active, indices, logprobs, behavior, outcomes)
      )
      frame_lengths.append(len(active))
      pending_rows += len(active)
      if pending_rows >= _TRANSFER_ROWS:
        _transfer_frames(frames, rollout, first, seat_worth, config.headquarters_material)
        pending_rows = 0
      if profile is not None:
        profile.stages["transfer"] += time.perf_counter() - tick
      if config.max_plies and len(frame_lengths) == config.max_plies:
        # 读取第 max_plies 手之后的局面，用于记录棋盘与终局诊断。
        observed, _, _ = batch.read()
        break

    batch.check()
    if frames:
      _transfer_frames(frames, rollout, first, seat_worth, config.headquarters_material)
    state = observed["global"].cpu().numpy()
    pieces = None
    if collisions is not None:
      collisions = collisions.cpu().numpy()
      if config.quiet_draw_penalty_basis == "remaining-pieces":
        pieces = (observed["cells"][:, :, 1] >= 0).sum(1).cpu().numpy()
      elif config.quiet_draw_penalty_basis == "opponent-pieces":
        pieces = _terminal_team_pieces(observed["cells"][:, :, 1].cpu().numpy(), state, first)
    remaining = observed["pass_remaining"].cpu().numpy() if config.allow_pass else None

  stats, _, _ = _finish_collection(
    rollout, config, state, first, sum(frame_lengths), collisions, pieces, remaining
  )
  # 批量传输合并了多帧，TD 计算仍需每一步的原始活跃行数。
  rollout.frame_lengths = frame_lengths
  return rollout, stats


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
    return collect_gpu(model, config, rng, device, deadline, setup, profile)
  # 中局开打只接在设备采样器上；这里宁可拦住，也不要把它当没配置过。
  if load_midgame_library(config) is not None:
    raise ValueError("replay starts require the CUDA sampler")

  opponent = opponent if opponent is not None else make_policy(config.opponent, device=device)
  if imitation and teacher is None:
    teacher = make_policy(config.teacher, device=device)
  # 一轮固定采样策略，整批棋局结束后再更新网络。
  batch = Batch(
    config.envs, seed=int(rng.integers(2**63, dtype=np.int64)), allow_pass=config.allow_pass
  )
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
  collisions = np.zeros(config.envs, dtype=np.int32) if config.reward_penalty_scale else None
  environments = np.arange(config.envs)
  # 开局各席满员，之后每席在轮到自己时把自己的子力刷新一次。
  seat_worth = (
    np.full((config.envs, SEATS), rewards.FOUR_DARK_TEAM_WORTH / 2, dtype=np.float32)
    if config.terminal_material
    else None
  )
  material_basis = config.quiet_draw_penalty_basis in ("remaining-pieces", "opponent-pieces")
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
      if not active.any() or (config.max_plies and global_features[:, 2].max() >= config.max_plies):
        break
      if collisions is not None:
        obs["quiet_draw_cap"] = _penalty_cap(config, obs["cells"], collisions).astype(np.float32)
      # Canonical observations rotate the acting seat to 0 and rotate the first seat too.
      seats = (first - global_features[:, 11]) % SEATS
      material = None
      if seat_worth is not None:
        acting = np.flatnonzero(active)
        _update_seat_worth(
          seat_worth, acting, seats[acting], obs["cells"][acting], config.headquarters_material
        )
        material = _team_material(seat_worth, environments, seats)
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
          if config.allow_pass:
            learner_obs["pass_history"] = learner_obs["pass_history"][:, start:].copy()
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
          logits, outcome_logits, quiet_prediction = _rollout_predictions(
            model, inputs, legal_tensor, config
          )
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
        # 剩余库存仅供策略推断；PPO 轨迹只保存学员使用的观测。
        training_obs = learner_obs.copy()
        training_obs.pop("remaining_inventory", None)
        if not config.use_capture_counts:
          training_obs.pop("capture_counts", None)
        rollout.add(
          training_obs,
          learner_ids,
          learner_offsets,
          learner_rows,
          seats[learner_rows],
          indices,
          logprobs,
          behavior,
          outcome_probs,
          None if material is None else material[learner_rows],
        )
        if profile is not None:
          profile.mark("record")
      if profile is not None:
        profile.mark("other")
      if collisions is not None:
        occupied = obs["cells"][environments, actions % CELLS, 1] >= 0
        if config.allow_pass:
          occupied &= actions != PASS_ACTION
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
  pieces = None
  if collisions is not None and material_basis:
    if config.quiet_draw_penalty_basis == "opponent-pieces":
      pieces = _terminal_team_pieces(obs["cells"][:, :, 1], global_features, first)
    else:
      pieces = np.count_nonzero(obs["cells"][:, :, 1] >= 0, axis=1)
  stats, winner, capped = _finish_collection(
    rollout,
    config,
    global_features,
    first,
    plies,
    collisions,
    pieces,
    obs["pass_remaining"] if config.allow_pass else None,
  )
  if profile is not None:
    profile.mark("record")
  if len(opponents) and not imitation:
    games, wins, losses, draws, cutoffs = _opponent_results(
      winner[opponents], opponent_team[opponents], capped[opponents]
    )
    stats["opponent"] = "pool" if opponent_pool else config.opponent
    stats.update(
      opponent_games=games, learner_wins=losses, opponent_wins=wins, opponent_draws=draws
    )
    if config.max_plies:
      stats["opponent_length_cutoffs"] = cutoffs
    if opponent_pool:
      stats["opponent_pool"] = list(config.opponent_pool)
      for index in range(len(opponent_pool)):
        rows = pool_slots == index
        games, wins, losses, draws, cutoffs = _opponent_results(
          winner[rows], opponent_team[rows], capped[rows]
        )
        stats.update(
          {
            f"opponent_{index}_games": games,
            f"opponent_{index}_wins": wins,
            f"opponent_{index}_draws": draws,
            f"opponent_{index}_losses": losses,
          }
        )
        if config.max_plies:
          stats[f"opponent_{index}_length_cutoffs"] = cutoffs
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


def ataraxos_returns(rollout, quiet_draw_penalty=0.0, terminal_material=0.0):
  """Bootstrap from the next decision of the same seat, or the terminal team outcome.

  terminal_material 不为零时，每一步再加上这一席从本次决策到下一次决策之间两队子力差的变化。
  悬着的子被吃发生在对家的回合，正好落在这个区间里，所以账记在把子放上去的那一手上，
  而不是摊到终局——终局的分要穿过 0.5 的自举衰减，隔几十步就什么都不剩了。
  """
  value_target = np.eye(3, dtype=np.float32)[rollout.targets.astype(np.intp) + 1]
  size = int(rollout.trajectories.max()) + 1
  next_index = np.full(size, -1, dtype=np.intp)
  predicted = rollout.outcome_probs[:, 2] - rollout.outcome_probs[:, 0]
  scalar_return = rollout.targets.copy()
  material = getattr(rollout, "material", None) if terminal_material else None
  material_scale = np.float32(terminal_material / rewards.FOUR_DARK_TEAM_WORTH)
  quiet_target = None
  has_length_penalty = hasattr(rollout, "terminal_returns")
  if quiet_draw_penalty or has_length_penalty:
    penalty_scale = quiet_draw_penalty or 1.0
    predicted -= penalty_scale * rollout.quiet_draw_prediction
    if has_length_penalty:
      # 价值头仍预测胜和负；现有辅助头预测区别于胜和负的全部扣分。
      quiet_target = (scalar_return - rollout.terminal_returns) / penalty_scale
      scalar_return = rollout.terminal_returns.copy()
    else:
      scalar_return[:] = rewards.four_dark_terminal_reward(
        scalar_return, rollout.quiet_draw_fraction, quiet_draw_penalty
      )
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
    if material is not None:
      # 每一席的最后一次决策没有后继，这一段子力变化就不计；一条轨迹上百次决策里只差这一次。
      scalar_return[rows] += material_scale * (material[successor] - material[rows])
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


def source_uniform_log_prior(legal, dtype, *, cells=CELLS, pass_remaining=None):
  # Equal probability for each movable piece, then uniform over its legal destinations.
  valid = legal >= 0
  sources = legal.clamp_min(0).long() // cells
  if pass_remaining is not None:
    pass_actions = legal == PASS_ACTION
    valid &= ~pass_actions
    sources = sources.masked_fill(pass_actions, 0)
  counts = torch.zeros((len(legal), cells), device=legal.device, dtype=dtype)
  counts.scatter_add_(1, sources, valid.to(dtype))
  prior = (
    -(counts > 0).sum(1, keepdim=True).clamp_min(1).log()
    - counts.gather(1, sources).clamp_min(1).log()
  )
  if pass_remaining is None:
    return prior
  # 按普通走法先验中的最高单项概率分给跳过小额权重，避免阻尼把跳过当作整枚棋子。
  best_move = prior.masked_fill(~valid, -torch.inf).amax(dim=1, keepdim=True)
  mass = best_move.exp() * pass_remaining[:, :1].to(dtype) / (100 * PASS_LIMIT)
  mass = mass.masked_fill(~pass_actions.any(dim=1, keepdim=True), 0)
  normalizer = mass.log1p()
  pass_prior = torch.where(valid.any(dim=1, keepdim=True), mass.log() - normalizer, 0)
  return torch.where(pass_actions, pass_prior, prior - normalizer)


def behavior_logprobs(rollout, rows, legal, device):
  packed, offsets = subset_legal(rollout.behavior, rollout.offsets, rows)
  columns = np.arange(len(packed)) - np.repeat(offsets[:-1], np.diff(offsets))
  result = np.zeros(legal.shape, dtype=np.float32)
  result[np.repeat(np.arange(len(rows)), np.diff(offsets)), columns] = packed
  return torch.from_numpy(result).to(device)


def anneal(initial, final, horizon, update):
  return initial + (final - initial) * min((update - 1) / horizon, 1.0) if horizon else initial


def _widen_legal(legal, width):
  """把合法位补 -1 到指定宽度；补齐位在模型里按 -inf 掩掉，补宽不改变 softmax。"""
  return legal if legal.shape[1] == width else F.pad(legal, (0, width - legal.shape[1]), value=-1)


def _supervision_mean(logprobs, replay_obs, config):
  """复盘决策的加权平均：开局那几手权重 `opening_weight`，其余为一。

  人类开局高度程式化，所以那一段的每条样本梯度彼此同向、相加；中残局局面各不相同，
  一批之内互相抵消。实测开局 ‖∇CE‖ 是全池的两到三倍，而它只占一成的决策，所以把
  权重挪过去就是把监督放到它最有力的地方。

  按权重和归一而不是直接取均值：`opening_weight` 为一时与普通均值逐位相同，λ 的含义
  也就不随权重改变——调的是监督落在哪里，不是监督的总量。
  """
  if not config.opening_plies or config.opening_weight == 1.0:
    return logprobs.mean()
  # 手数在观测里，不必让复盘批额外带一列。
  plies = replay_obs["global"][:, 2]
  weights = torch.where(
    plies < config.opening_plies,
    logprobs.new_tensor(config.opening_weight),
    logprobs.new_tensor(1.0),
  )
  return (weights * logprobs).sum() / weights.sum()


def merge_supervision(obs, legal, extra):
  """把辅助样本拼进同一次前向。DDP 下一次反向只允许一次前向，故不另起一批。"""
  extra_obs, extra_legal = extra
  if extra_obs.keys() != obs.keys():
    missing = sorted(obs.keys() - extra_obs.keys())
    unexpected = sorted(extra_obs.keys() - obs.keys())
    raise ValueError(f"supervision observation keys differ: {missing=}, {unexpected=}")
  for key, value in obs.items():
    other = extra_obs[key]
    if value.shape[1:] != other.shape[1:] or value.dtype != other.dtype:
      # 最常见的原因是复盘的历史长度与断点不符；torch.cat 的报错看不出这一点。
      raise ValueError(
        f"supervision observation {key} is {tuple(other.shape[1:])} {other.dtype}, "
        f"but the rollout gives {tuple(value.shape[1:])} {value.dtype}"
      )
  width = max(legal.shape[1], extra_legal.shape[1])
  merged = {key: torch.cat((value, extra_obs[key])) for key, value in obs.items()}
  return merged, torch.cat((_widen_legal(legal, width), _widen_legal(extra_legal, width)))


def optimize(
  model,
  learner,
  optimizer,
  rollout,
  config,
  rng,
  workers,
  update,
  imitation=False,
  deadline=None,
  auxiliary=None,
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
      returns = ataraxos_returns(rollout, config.quiet_draw_penalty, config.terminal_material)
      advantages, value_target = returns[:2]
      quiet_target = returns[2] if config.reward_penalty_scale else None
      rows_for_training = ataraxos_training_rows(advantages, config.advantage_quantile, workers)
    else:
      advantages = estimate_advantages(model, rollout, config.minibatch, device, workers)
  (common_samples,) = workers.reduce((len(rows_for_training),), dist.ReduceOp.MIN, torch.int64)
  # 每个 rank 都截到最小值，多出来的样本直接丢掉；不记下来就看不出这部分浪费。
  (peak_samples,) = workers.reduce((len(rows_for_training),), dist.ReduceOp.MAX, torch.int64)
  (all_samples,) = workers.reduce((len(rows_for_training),), dist.ReduceOp.SUM, torch.int64)
  replay_weight = 0.0 if auxiliary is None or imitation else auxiliary.weight(update)
  spans = dict.fromkeys(("gather_host", "copy_wait", "replay", "launch"), 0.0)
  windows = []
  batches = 0
  cuda = device.type == "cuda"
  stats = {
    "used_samples": common_samples * workers.size,
    "peak_rank_samples": peak_samples,
    "discarded_samples": all_samples - common_samples * workers.size,
    "lr": lr,
    "damping": damping,
    "phase_seconds": spans,
  }
  if auxiliary is not None:
    stats["replay_weight"] = replay_weight
  if not common_samples:
    return {**stats, "skipped_update": True}
  # 各 rank 使用相同样本数和优化批次数，保证 DDP 集合通信顺序一致。
  learner.train()
  losses, grad_norms, clip_hits = [], [], []
  for _ in range(config.epochs):
    # A rank with extra games contributes a uniform subset each epoch so
    # every rank executes the same number and size of optimizer batches.
    indices = rng.permutation(rows_for_training)[:common_samples]
    for start in range(0, len(indices), config.minibatch):
      check_deadline(deadline)
      rows = indices[start : start + config.minibatch]
      obs, legal = rollout.inputs(rows, device, spans)
      mark = time.perf_counter()
      actions = torch.from_numpy(rollout.indices[rows]).long().to(device)
      spans["copy_wait"] += time.perf_counter() - mark
      replay_legal = replay_chosen = None
      batch_obs, batch_legal = obs, legal
      if replay_weight:
        mark = time.perf_counter()
        replay_obs, replay_legal, replay_chosen = auxiliary.batch(device, obs.keys())
        batch_obs, batch_legal = merge_supervision(obs, legal, (replay_obs, replay_legal))
        spans["replay"] += time.perf_counter() - mark
      if cuda:
        windows.append((torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)))
        windows[-1][0].record()
      launched = time.perf_counter()
      split = len(rows)
      if categorical:
        if config.reward_penalty_scale:
          logits, values, quiet_value = training_forward(
            learner, batch_obs, batch_legal, config, return_quiet_draw_value=True
          )
          quiet_value = quiet_value[:split]
          quiet_loss = F.mse_loss(quiet_value, torch.from_numpy(quiet_target[rows]).to(device))
        else:
          logits, values = training_forward(
            learner, batch_obs, batch_legal, config, return_outcome_logits=True
          )
        if imitation:
          target = F.one_hot(torch.from_numpy(rollout.targets[rows]).long().to(device) + 1, 3)
        else:
          target = torch.from_numpy(value_target[rows]).to(device)
        value_loss = -(target * F.log_softmax(values[:split], dim=1)).sum(dim=1).mean()
      else:
        target = torch.from_numpy(rollout.targets[rows]).to(device)
        logits, values = training_forward(learner, batch_obs, batch_legal, config)
        values = values[:split]
        value_loss = F.mse_loss(values, target)
      # 补齐列的评分是 -inf，截回各自宽度不改变 softmax。
      replay_logits = None if replay_legal is None else logits[split:, : replay_legal.shape[1]]
      logits = logits[:split, : legal.shape[1]]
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
        if config.reward_penalty_scale:
          loss = loss + quiet_loss
        if damping > 0:
          log_prior = source_uniform_log_prior(
            legal, probs.dtype, pass_remaining=obs.get("pass_remaining")
          )
          loss = loss + damping * (probs * (finite_logprobs - log_prior)).sum(1).mean()
      supervision = selected.new_zeros(())
      if replay_logits is not None:
        chosen = F.log_softmax(replay_logits, dim=-1).gather(1, replay_chosen[:, None])
        supervision = -_supervision_mean(chosen.squeeze(1), replay_obs, config)
        loss = loss + replay_weight * supervision
      if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      max_norm = 0.267 if categorical else 1.0
      grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
      optimizer.step()
      if cuda:
        windows[-1][1].record()
      spans["launch"] += time.perf_counter() - launched
      batches += 1
      grad_norms.append(grad_norm.detach())
      clip_hits.append((grad_norm > max_norm).detach().to(grad_norm.dtype))
      losses.append(
        torch.stack(
          (
            policy_loss.detach(),
            value_loss.detach(),
            entropy.detach(),
            divergence.detach(),
            kl_behavior.detach(),
            supervision.detach(),
          )
        )
      )

  average = torch.stack(losses).mean(0)
  average = torch.cat((average, torch.stack(grad_norms).mean()[None]))
  average = torch.cat((average, torch.stack(clip_hits).mean()[None])).cpu().tolist()
  # CUDA 事件是异步记的，到这里才读，所以计时本身不往训练里插同步点。
  if cuda and windows:
    torch.cuda.synchronize(device)
    spans["gpu_busy"] = sum(begin.elapsed_time(end) for begin, end in windows) / 1000.0
  mark = time.perf_counter()
  total = workers.reduce(average, dist.ReduceOp.SUM)
  # 本 rank 在这里等多久，就是它比最慢的那个 rank 早完多久。
  spans["collective"] = time.perf_counter() - mark
  spans["minibatches"] = batches
  metrics = dict(
    zip(
      (
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "behavior_kl",
        "replay_loss",
        "grad_norm",
        "clip_rate",
      ),
      (value / workers.size for value in total),
    )
  )
  if auxiliary is None:
    del metrics["replay_loss"]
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
  if type(config.allow_pass) is not bool:
    raise ValueError("allow_pass must be a boolean")
  if config.allow_pass and (config.architecture != "ataraxos" or config.imitation_updates):
    raise ValueError("voluntary pass requires Ataraxos PPO without imitation")
  if config.quiet_draw_penalty_basis not in ("collisions", "remaining-pieces", "opponent-pieces"):
    raise ValueError(
      "quiet-draw penalty basis must be collisions, remaining-pieces or opponent-pieces"
    )
  if not 0 <= config.quiet_draw_penalty <= 1 or config.quiet_draw_collision_limit < 1:
    raise ValueError("quiet-draw penalty must be in [0, 1] and collision limit must be positive")
  if config.opening_weight < 1:
    raise ValueError("opening weight must be at least 1")
  if config.opening_plies < 0:
    raise ValueError("opening plies cannot be negative")
  # 两个旋钮缺一个，加权就悄悄失效；报错比让它静默无效好查。
  if (config.opening_weight != 1.0) != bool(config.opening_plies):
    raise ValueError("opening weighting needs both --opening-plies and --opening-weight")
  if not 0 <= config.length_penalty <= 1:
    raise ValueError("length penalty must be in [0, 1]")
  # 不带 --max-plies 时没有斜坡，罚分一次也不会被扣；静默失效的开关比报错更难查。
  if config.length_penalty and not config.max_plies:
    raise ValueError("length penalty requires --max-plies")
  if config.quiet_draw_penalty and (config.architecture != "ataraxos" or config.imitation_updates):
    raise ValueError("quiet-draw penalty requires Ataraxos PPO without imitation")
  if config.max_plies and (
    not 0 <= config.length_penalty_start < config.max_plies
    or config.architecture != "ataraxos"
    or config.imitation_updates
  ):
    raise ValueError(
      "a length limit requires Ataraxos PPO and 0 <= length-penalty-start < max-plies"
    )
  if config.cuda_judge_library:
    if device.type != "cuda":
      raise ValueError("CUDA judge requires a CUDA device")
    _check_cuda_setup(config, config.setup_policy)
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
    if settings["allow_pass"] != ("pass_policy" in saved):
      raise ValueError("resume has inconsistent pass-policy configuration")
  elif warm is not None:
    model = warm["model_config"]
    settings.update(
      width=model["width"],
      history_limit=model["history_length"],
      architecture=model.get("architecture", "graph"),
      transformer_depth=model.get("depth", 8),
      transformer_heads=model.get("heads", 8),
      use_capture_counts=model.get("use_capture_counts", False),
      allow_pass="pass_policy" in warm,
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
    if "pass_policy" in warm and not config.allow_pass:
      raise ValueError("warm-start with a learned pass policy requires --allow-pass")
  return config


def run(args, auxiliary=None):
  """`auxiliary` 是个工厂 `(rank, world_size, device) -> provider`，由调用方注入。

  provider 需要 `.weight(update)`、`.batch(device, keys)` 和 `.close()`。`keys` 是本批
  rollout 观测的键集，由 provider 负责对齐，免得两侧键集不同要等到第一次带监督的更新
  才发现。传 None 时训练路径与不带监督时逐位一致。
  """
  workers = Workers(args.device)
  workers.initialize()
  provider = None
  try:
    output = Path(args.output_dir)
    if auxiliary is not None:
      provider = auxiliary(workers.rank, workers.size, workers.device)
    with training_output(
      output, args.resume, fork=getattr(args, "fork_opponent", None) is not None
    ):
      run_workers(args, workers, output, auxiliary=provider)
  finally:
    if provider is not None:
      provider.close()
    workers.close()


def run_workers(args, workers, output, auxiliary=None):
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

  latest = output / "latest.pt"
  metrics_path = output / "metrics.jsonl"
  latest_every = getattr(args, "latest_every", 1)
  snapshot_weights_only = getattr(args, "snapshot_weights_only", False)
  stop_arg = getattr(args, "stop_file", None)
  stop_file = Path(stop_arg) if stop_arg is not None else None
  had_latest = latest.exists()
  fork_opponent = getattr(args, "fork_opponent", None)

  torch.set_num_threads(args.threads)
  seed = (
    config.seed
    if workers.rank == 0
    else int(np.random.SeedSequence([config.seed, workers.rank]).generate_state(1)[0])
  )
  rng = np.random.default_rng(seed)
  torch.manual_seed(seed)
  network = move_config(config)
  if config.allow_pass:
    network["use_pass_policy"] = True
  if config.reward_penalty_scale:
    network.pop("architecture")
    model = _AtaraxosQuietDrawNet(**network).to(device)
  else:
    model = make_move_network(**network).to(device)
  if saved is not None:
    model.load_state_dict(move_checkpoint_weights(saved))
  elif warm is not None:
    weights = move_checkpoint_weights(warm)
    if config.use_capture_counts and not warm["model_config"].get("use_capture_counts", False):
      # 保留旧网络所有参数，只为新增投影补上模型构造时的零权重。
      projection = "capture_count_projection.weight"
      if projection in weights:
        raise ValueError("warm-start checkpoint has inconsistent capture-count weights")
      weights = {**weights, projection: model.capture_count_projection.weight.detach()}
    if config.allow_pass and "pass_policy" not in warm:
      weights = {
        **weights,
        **{f"pass_policy.{key}": value for key, value in model.pass_policy.state_dict().items()},
      }
    model.load_state_dict(weights)
  if config.reward_penalty_scale:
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
    # CUDA 采样器的分段只是几次 perf_counter，每次更新约零点几毫秒，所以常开；
    # CPU 采样器会按 mark(synchronize=True) 插同步点，仍然只在指定窗口里开。
    windowed = profile_start <= index < profile_end
    profile = RolloutProfile(device, config.envs) if windowed or config.cuda_judge_library else None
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
      metrics = optimize(
        model,
        learner,
        optimizer,
        rollout,
        config,
        rng,
        workers,
        index,
        imitation,
        auxiliary=auxiliary,
      )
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
          model,
          learner,
          optimizer,
          rollout,
          config,
          rng,
          workers,
          index,
          imitation,
          auxiliary=auxiliary,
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
    if config.max_plies:
      stats.update(max_plies=config.max_plies, length_penalty_start=config.length_penalty_start)
      if config.length_penalty:
        stats["length_penalty"] = config.length_penalty
    if config.allow_pass:
      stats["allow_pass"] = True
    if config.terminal_material:
      # 口径都记在这一行里，事后翻日志才认得出哪一段跑的是哪套奖励。
      stats["terminal_material"] = config.terminal_material
      if config.headquarters_material != 1.0:
        stats["headquarters_material"] = config.headquarters_material
    if config.opening_plies and config.opening_weight != 1.0:
      # 加权之后 replay_loss 是按权重平均的，会比未加权低一截：那是口径变了，不是学会了。
      stats["opening_plies"] = config.opening_plies
      stats["opening_weight"] = config.opening_weight
    if config.quiet_draw_penalty:
      basis = config.quiet_draw_penalty_basis
      if basis == "collisions":
        stats["quiet_draw_collision_limit"] = config.quiet_draw_collision_limit
        quiet_count = stats["quiet_draw_deficit"]
      else:
        quiet_count = stats["quiet_draw_remaining_pieces"]
        # 两种按子力计的口径都记全盘余子。对方余子口径下两队各扣对方的那一半，平均
        # 下来正好是全盘余子除以开局总数，所以这里一律按剩余棋子口径折算成每队罚分。
        basis = "remaining-pieces"
      fraction = rewards.four_dark_quiet_fraction(
        quiet_count, basis, config.quiet_draw_collision_limit
      )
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


def parse_args(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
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
    if field.name in ("fused_adam", "allow_pass"):
      parser.add_argument(
        f"--{field.name.replace('_', '-')}", action=argparse.BooleanOptionalAction, default=None
      )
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
  return parser.parse_args(argv)


@dataclass(frozen=True)
class SegmentConfig:
  envs: int = 128
  draw_penalty: float = 0.0
  draw_material_beta: float = 0.0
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


def device_for_rank():
  index = visible_device_index(int(os.environ.get("LOCAL_RANK", 0)))
  torch.cuda.set_device(index)
  return torch.device("cuda", index)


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
    return np.asarray(
      [
        judge.random_layouts(int(rng.integers(1 << 62)), ruleset=judge.two_dark.RULESET)
        for _ in range(count)
      ],
      dtype=np.uint8,
    )
  rows = rng.integers(len(library), size=count)
  return library[rows].copy()


def _assign_opponents(config, rank, update, count, indices=None):
  indices = (
    np.arange(count, dtype=np.int32) if indices is None else np.asarray(indices, dtype=np.int32)
  )
  result = np.full(len(indices), -1, dtype=np.int32)
  if config.opponent_checkpoint is None or config.opponent_fraction <= 0:
    return result
  rng = np.random.default_rng(config.seed + rank * 100003 + update * 1000003 + 17)
  selected = rng.permutation(len(indices))[: round(len(indices) * config.opponent_fraction)]
  result[selected] = (np.arange(len(selected), dtype=np.int32) + int(rng.integers(2))) % 2
  return result


def _power_schedule(coef, update, decay, ceiling, floor):
  value = coef / (max(1, update) ** decay)
  return min(max(value, floor), ceiling)


def _uniform_log_prior(legal, dtype):
  """在当前合法动作上构造均匀的策略先验。"""
  valid = legal >= 0
  count = valid.sum(1, keepdim=True).to(dtype).clamp_min(1)
  return -count.log().expand_as(legal)


def _td_lambda_gae(
  outcomes,
  outcome_probs,
  trajectories,
  game_done,
  td_lambda,
  gae_lambda,
  *,
  remaining_pieces=None,
  draw_penalty=0.0,
  draw_material_beta=0.0,
):
  """按同一席位的轨迹分组，沿时间回推三分类 TD(λ) 目标和标量 GAE。"""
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
  trajectory_ids = torch.repeat_interleave(
    torch.arange(len(starts), device=outcomes.device), lengths
  )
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
  values_grid = torch.zeros(
    (max_length, trajectory_count, 3), dtype=sorted_probs.dtype, device=outcomes.device
  )
  targets_grid = torch.zeros_like(values_grid)
  terminal_grid = torch.zeros(
    (max_length, trajectory_count), dtype=torch.bool, device=outcomes.device
  )
  values_grid[positions, trajectory_ids] = sorted_probs
  targets_grid[positions, trajectory_ids] = target_sorted
  terminal_grid[positions, trajectory_ids] = sorted_done
  scalar_values = values_grid[..., 2] - values_grid[..., 0]
  scalar_targets = targets_grid[..., 2] - targets_grid[..., 0]
  scalar_delta = scalar_targets - scalar_values
  if draw_penalty or draw_material_beta:
    counts = (
      remaining_pieces[order] if draw_material_beta and remaining_pieces is not None else None
    )
    reward = rewards.two_dark_draw_reward(draw_penalty, draw_material_beta, counts)
    scalar_delta[positions, trajectory_ids] += reward * (sorted_done & (sorted_outcomes == 0))
  has_next_grid = valid_grid & (
    torch.arange(max_length, device=outcomes.device)[:, None] + 1 < lengths[None, :]
  )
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
    returns_grid[position] = (
      targets_grid[position] + td_lambda * (next_returns - next_values) * continuation[:, None]
    )
  advantages_sorted = advantages_grid[positions, trajectory_ids]
  returns_sorted = returns_grid[positions, trajectory_ids]
  advantages = torch.empty_like(advantages_sorted)
  returns = torch.empty_like(returns_sorted)
  advantages[order] = advantages_sorted
  returns[order] = returns_sorted
  return advantages, returns


def _select_advantage_rows(advantages, quantile, minimum, device):
  magnitudes = advantages.abs()
  values = magnitudes
  if dist.is_initialized():
    local_size = torch.tensor([len(magnitudes)], device=device, dtype=torch.int64)
    dist.all_reduce(local_size, op=dist.ReduceOp.MAX)
    max_size = int(local_size.item())
    if max_size:
      padded = torch.full((max_size,), -1.0, device=device)
      padded[: len(magnitudes)] = magnitudes
      gathered = [torch.empty_like(padded) for _ in range(dist.get_world_size())]
      dist.all_gather(gathered, padded)
      values = torch.cat(gathered)
      values = values[values >= 0]
  if not len(magnitudes):
    return torch.empty(0, device=device, dtype=torch.long)
  threshold = torch.quantile(values, quantile)
  selected = torch.nonzero(
    magnitudes >= torch.maximum(threshold, magnitudes.new_tensor(minimum))
  ).flatten()
  minimum_count = max(1, int((1.0 - quantile) * len(magnitudes) + 0.999999))
  if len(selected) < minimum_count:
    selected = torch.unique(torch.cat((selected, torch.topk(magnitudes, k=minimum_count).indices)))
  return selected


def _policy_step(model, observation, legal, counts, mask, device):
  """仅为指定环境采样，并记录优化时需要的行为策略概率。"""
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
  safe_logits, valid = masked_action_logits(logits, counts[mask])
  distribution = torch.distributions.Categorical(logits=safe_logits)
  subset_selected = distribution.sample()
  subset_logprob = distribution.log_prob(subset_selected)
  subset_behavior = safe_logits.log_softmax(-1).masked_fill(~valid, 0.0)
  selected[mask] = subset_selected
  logprob[mask] = subset_logprob
  outcome_probs[mask] = outcome.softmax(-1)
  behavior[mask] = subset_behavior
  return selected, logprob, outcome_probs, behavior


def collect_segment(model, opponent_model, batch, config, device, first, opponent_team, update):
  # 各进程的学员走子数可以不同，采样前向不需要 DDP 广播常量缓冲。
  if isinstance(model, DistributedDataParallel):
    model = model.module
  model.eval()
  if opponent_model is not None:
    opponent_model.eval()
  observations, legal_rows, action_rows = [], [], []
  old_logprob_rows, outcome_prob_rows, behavior_rows = [], [], []
  trajectory_rows, terminal_relative_rows, rollout_groups = [], [], []
  total_steps = 0
  rollout_limit = min(config.max_plies, 2 * config.train_every_per_player)
  with torch.inference_mode():
    observation, legal, counts = batch.read()
    started_active = observation["global"][:, 4] == 0
    for rollout_step in range(rollout_limit):
      active = observation["global"][:, 4] == 0
      if not bool(active.any()):
        break
      acting_seat = (
        torch.as_tensor(first, device=device, dtype=torch.int32) + observation["global"][:, 2]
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
        observations.append(
          {key: value[learner_mask].clone() for key, value in observation.items()}
        )
        legal_rows.append(legal[learner_mask].clone())
        action_rows.append(selected[learner_mask].clone())
        old_logprob_rows.append(action_logprob[learner_mask].clone())
        outcome_prob_rows.append(probabilities[learner_mask].clone())
        behavior_rows.append(behavior[learner_mask].clone())
        trajectory_rows.append((row_environment * 2 + acting_seat.to(torch.int64)[learner_mask]))
        terminal_relative_rows.append(observation["global"][learner_mask, 11].clone())
        rollout_groups.append(
          torch.full((len(row_environment),), rollout_step, dtype=torch.long, device=device)
        )
      actions = legal.gather(1, selected[:, None]).squeeze(1)
      actions = torch.where(active, actions, torch.full_like(actions, -1))
      batch.step(actions)
      observation, legal, counts = batch.read()
      total_steps += int(active.sum())
  final_observation, final_legal = observation, legal
  batch.check()
  if observations:
    observations = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
    legal_rows = torch.cat(legal_rows)
    action_rows = torch.cat(action_rows)
    old_logprob_rows = torch.cat(old_logprob_rows)
    outcome_prob_rows = torch.cat(outcome_prob_rows)
    behavior_rows = torch.cat(behavior_rows)
    trajectory_rows = torch.cat(trajectory_rows)
    terminal_relative_rows = torch.cat(terminal_relative_rows)
    rollout_groups = torch.cat(rollout_groups)
  else:
    # 冻结对手可能独自在片段开头结束对局。空片段也须保留终局供前一片段使用。
    observations = {key: value[:0].clone() for key, value in final_observation.items()}
    legal_rows = final_legal[:0].clone()
    action_rows = trajectory_rows = rollout_groups = torch.empty(0, device=device, dtype=torch.long)
    old_logprob_rows = torch.empty(0, device=device, dtype=torch.float32)
    outcome_prob_rows = torch.empty((0, 3), device=device, dtype=torch.float32)
    behavior_rows = torch.empty(legal_rows.shape, device=device, dtype=torch.float32)
    terminal_relative_rows = final_observation["global"][:0, 11].clone()
  final_global = final_observation["global"].clone()
  finished_games = final_global[:, 4] != 0
  terminal_games = started_active & finished_games & (final_global[:, 5] >= 0)
  final_remaining = (final_observation["cells"][..., 1] >= 0).sum(dim=1)
  # 同一局可以跨越多个片段，只在它从进行中转为终局的片段计数。
  opponent_games = (opponent_team >= 0) & started_active & finished_games
  opponent_relative = torch.remainder(
    opponent_team + torch.as_tensor(first, device=device, dtype=torch.int32), 2
  )
  opponent_wins = opponent_games & (final_global[:, 5] == opponent_relative)
  opponent_draws = opponent_games & (final_global[:, 5] < 0)
  opponent_stats = {
    "opponent_games": int(opponent_games.sum()),
    "opponent_wins": int(opponent_wins.sum()),
    "opponent_draws": int(opponent_draws.sum()),
  }
  opponent_stats["learner_wins"] = (
    opponent_stats["opponent_games"]
    - opponent_stats["opponent_wins"]
    - opponent_stats["opponent_draws"]
  )
  return (
    {
      "observation": observations,
      "legal": legal_rows,
      "actions": action_rows,
      "old_logprob": old_logprob_rows,
      "outcome_probs": outcome_prob_rows,
      "behavior": behavior_rows,
      "trajectories": trajectory_rows,
      "terminal_relative": terminal_relative_rows,
      "groups": rollout_groups,
      "final_done": finished_games,
      "final_winner": final_global[:, 5].clone(),
      "final_remaining": final_remaining,
      "update": update,
    },
    total_steps,
    int(terminal_games.sum()),
    opponent_stats,
    final_global,
  )


def join_segments(segments, final_global, update):
  """拼接估计回报所需的轨迹，训练行仍使用原片段中的索引。"""
  if not segments:
    return None
  done = torch.stack([segment["final_done"] for segment in segments])
  winners = torch.stack([segment["final_winner"] for segment in segments])
  envs = torch.arange(len(final_global), device=done.device)
  # 已结束的环境在下一片段前重置。同一环境不同对局的轨迹不能互相引导价值。
  episode_indices = len(envs) * (done.cumsum(dim=0) - done.long()) + envs
  unfinished = -2
  episode_winners = winners.new_full((done.numel(),), unfinished)
  episode_winners.scatter_reduce_(
    0, episode_indices.flatten(), torch.where(done, winners, unfinished).flatten(), reduce="amax"
  )
  trajectories = torch.cat(
    [
      2 * episode_indices[index, segment["trajectories"] // 2] + segment["trajectories"] % 2
      for index, segment in enumerate(segments)
    ]
  )
  # 每席只标记自己最后一次采样，即使终局动作来自下一片段或冻结对手。
  rows = torch.arange(len(trajectories), device=done.device)
  last_rows = rows.new_full((2 * done.numel(),), -1)
  last_rows.scatter_reduce_(0, trajectories, rows, reduce="amax")
  row_winners = episode_winners[trajectories // 2]
  terminal = (row_winners != unfinished) & (rows == last_rows[trajectories])
  relative_first = torch.cat([segment["terminal_relative"] for segment in segments])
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
    "td_trajectories": trajectories,
    "td_groups": torch.cat([segment["groups"] + i * 10000 for i, segment in enumerate(segments)]),
    "td_game_done": terminal,
    "outcomes": rewards.two_dark_outcomes(row_winners, terminal, relative_first),
    "update": update,
  }
  if all("final_remaining" in segment for segment in segments):
    remaining = torch.stack([segment["final_remaining"] for segment in segments])
    episode_remaining = remaining.new_zeros(done.numel())
    episode_remaining.scatter_reduce_(
      0, episode_indices.flatten(), (remaining * done).flatten(), reduce="amax"
    )
    rollout["td_remaining_pieces"] = episode_remaining[trajectories // 2]
  return rollout


def segment_loss_terms(
  logits, outcome, legal, action, old_logprob, advantage, target, behavior, config
):
  valid = legal >= 0
  logged = logits.float().masked_fill(~valid, -1e9).log_softmax(-1)
  log_ratio = logged.gather(1, action[:, None]).squeeze(1) - old_logprob
  ratio = log_ratio.exp()
  clipped = ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
  policy = -torch.minimum(ratio * advantage, clipped * advantage)
  value = -(target * F.log_softmax(outcome.float(), dim=1)).sum(dim=1)
  probabilities = logged.exp()
  finite = logged.masked_fill(~valid, 0.0)
  entropy = -(probabilities * finite).sum(-1)
  behavior_kl = (probabilities * (finite - behavior)).sum(-1)
  prior = (
    _uniform_log_prior(legal, probabilities.dtype)
    if config.uniform_magnet
    else source_uniform_log_prior(legal, probabilities.dtype, cells=judge.two_dark.CELLS)
  )
  prior_kl = (probabilities * (finite - prior)).sum(-1)
  return policy, value, entropy, behavior_kl, ratio - 1 - log_ratio, prior_kl, logged


def optimize_segments(model, optimizer, rollout, config, device, train_rows=None):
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
    remaining_pieces=rollout.get("td_remaining_pieces"),
    draw_penalty=config.draw_penalty,
    draw_material_beta=config.draw_material_beta,
  )
  if train_rows is None:
    train_rows = np.arange(len(actions), dtype=np.int64)
  train_rows = np.asarray(train_rows, dtype=np.int64)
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
  if dist.is_initialized():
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
  if dist.is_initialized():
    dist.all_reduce(group_count, op=dist.ReduceOp.MIN)
  common_groups = int(group_count.item())
  if not common_groups:
    return {
      "loss": 0.0,
      "value_loss": 0.0,
      "policy_loss": 0.0,
      "entropy": 0.0,
      "samples": local_samples,
      "used_samples": 0,
    }
  update = int(rollout["update"])
  lr = _power_schedule(
    config.lr_coef, update, config.lr_decay_power, config.lr_ceil, config.lr_floor
  )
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
      terms = segment_loss_terms(
        logits,
        outcome,
        legal[rows],
        actions[rows],
        old_logprob[rows],
        advantages[target_rows],
        value_target[target_rows],
        rollout["behavior"][rows],
        config,
      )
      policy_loss, value_loss, entropy, behavior_kl, approx_kl, prior_kl = (
        term.mean() for term in terms[:-1]
      )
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


def update_ema(ema_model, model, decay):
  with torch.no_grad():
    for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters(), strict=True):
      ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)
    for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers(), strict=True):
      ema_buffer.copy_(buffer)


def _load_policy_checkpoint(path, config, device):
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  if checkpoint.get("format") not in (
    "two-dark-ataraxos-v1",
    "two-dark-ataraxos-v2",
    "two-dark-ataraxos-v5",
  ):
    raise ValueError(f"unsupported two-dark opponent checkpoint format: {path}")
  # 双方各自前向计算，共用裁判提供的历史窗口。冻结对手沿用原训练权重。
  policy, _ = load_move_weights(checkpoint, device, ruleset=judge.two_dark.RULESET)
  if policy.history_length != config.history_limit:
    raise ValueError("opponent history length must match the training observation")
  return policy.requires_grad_(False)


def train_segments(args):
  dist.init_process_group("nccl")
  try:
    rank = dist.get_rank()
    device = device_for_rank()
    output = Path(args.output_dir)
    with training_output(output, args.resume):
      _train_segments(args, rank, device, output)
  finally:
    dist.destroy_process_group()


def _train_segments(args, rank, device, output):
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

  config = SegmentConfig(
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
  model = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET,
    width=config.width,
    history_length=config.history_limit,
    depth=config.depth,
    heads=config.heads,
  ).to(device)
  learner = DistributedDataParallel(model, device_ids=[device.index])
  optimizer = torch.optim.Adam(learner.parameters(), lr=config.lr_ceil)
  ema_model = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET,
    width=config.width,
    history_length=config.history_limit,
    depth=config.depth,
    heads=config.heads,
  ).to(device)
  update = 1
  env_steps_total = 0
  coordinate_format = BOARD_XY
  if checkpoint is not None:
    coordinate_format = restore_two_dark_move_weights(
      checkpoint,
      model,
      ema_model,
      source_format=args.source_coordinate_format,
      migrate=args.migrate_legacy_coordinates,
      keep_optimizer=restoring and not args.reset_optimizer,
    )
    if restoring:
      if not args.reset_optimizer:
        optimizer.load_state_dict(checkpoint["optimizer"])
      update = int(checkpoint["update"]) + 1
      env_steps_total = int(checkpoint.get("env_steps_total", args.initial_env_steps))
      rng_states = checkpoint.get("rng_states")
      if rng_states is not None and rank < len(rng_states):
        restore_device_rng(rng_states[rank], device)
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
  metrics_path = output / "metrics.jsonl"
  if rank == 0:
    if restoring:
      reconcile_metrics(metrics_path, update - 1)
    write_json(output / "config.json", asdict(config))
  dist.barrier()
  first = np.arange(config.envs, dtype=np.uint8) % 2
  layouts = _layouts(config, rank, library, update)
  batch = CudaBatch(
    layouts,
    ruleset=judge.two_dark.RULESET,
    first=first,
    history_limit=config.history_limit,
    legal_width=512,
    device=device,
  )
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
        reset_first = ((np.arange(len(done_indices), dtype=np.int32) + update + rank) % 2).astype(
          np.uint8
        )
        reset_layouts = _layouts(config, rank, library, update, len(done_indices), salt=31)
        batch.reset_at(done_indices, reset_layouts, reset_first)
        first[done_indices] = reset_first
        opponent_team[done_indices] = _assign_opponents(
          config, rank, update + 31, len(done_indices)
        )
    rollout, steps, decisive, opponent_stats, final_global = collect_segment(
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
      metrics_rollout = (
        join_segments(segments, final_global, update) if len(segments) >= 2 else None
      )
      if len(segments) >= 2:
        previous_length = len(segments[-2]["actions"])
        train_rows = np.arange(previous_length, dtype=np.int64)
    metrics = optimize_segments(learner, optimizer, metrics_rollout, config, device, train_rows)
    update_ema(ema_model, model, config.ema_decay)
    row = {
      "update": update,
      "rank": rank,
      "envs": config.envs,
      "steps": steps,
      "decisive": decisive,
      "seconds": time.perf_counter() - began,
      **opponent_stats,
      **metrics,
    }
    gathered = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(row, gathered, dst=0)
    current_rng = device_rng_state(device)
    gathered_rng = [None] * dist.get_world_size() if rank == 0 else None
    dist.gather_object(current_rng, gathered_rng, dst=0)
    if rank == 0:
      global_steps = sum(int(item["steps"]) for item in gathered)
      env_steps_total += global_steps
      record = {"update": update, "env_steps_total": env_steps_total, "ranks": gathered}
      with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
      atomic_save(
        {
          "format": "two-dark-ataraxos-v2",
          COORDINATE_FORMAT_KEY: coordinate_format,
          "phase": "ppo",
          "config": asdict(config),
          "update": update,
          "env_steps_total": env_steps_total,
          "model": model.state_dict(),
          "ema_model": ema_model.state_dict(),
          "optimizer": optimizer.state_dict(),
          "rng_states": gathered_rng,
        },
        output / "latest.pt",
      )
      print(json.dumps(record), flush=True)
    dist.barrier()
    update += 1


def segment_main(argv):
  parser = judge.ruleset_parser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--updates", type=int, default=1)
  source = parser.add_mutually_exclusive_group()
  source.add_argument("--resume")
  source.add_argument("--warm-start")
  parser.add_argument("--source-coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument(
    "--migrate-legacy-coordinates",
    action="store_true",
    help="convert legacy weights to train on actual coordinates",
  )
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
  args = parser.parse_args(argv)
  if (args.source_coordinate_format or args.migrate_legacy_coordinates) and not (
    args.resume or args.warm_start
  ):
    parser.error("coordinate options require --resume or --warm-start")
  train_segments(args)


@dataclass(frozen=True)
class ImitationConfig:
  envs: int = 128
  max_plies: int = 1000
  history_limit: int = 32
  width: int = 384
  depth: int = 8
  heads: int = 8
  minibatch: int = 384
  epochs: int = 3
  lr: float = 2e-4
  entropy: float = 0.002
  value_weight: float = 0.25
  seed: int = 20261121


def _teacher_layouts(config, device):
  values = [
    judge.random_layouts(config.seed + index, ruleset=judge.two_dark.RULESET)
    for index in range(config.envs)
  ]
  return np.asarray(values, dtype=np.uint8)


def _collect_labels(model, config, device, teacher):
  layouts = _teacher_layouts(config, device)
  batch = CudaBatch(
    layouts,
    ruleset=judge.two_dark.RULESET,
    first=np.arange(config.envs, dtype=np.uint8) % 2,
    history_limit=config.history_limit,
    legal_width=512,
    device=device,
  )
  model.eval()
  observations, legal_rows, teacher_rows = [], [], []
  game_rows, first_relative = [], []
  total_steps = 0
  with torch.inference_mode():
    for _ in range(config.max_plies):
      observation, legal, counts = batch.read()
      active = observation["global"][:, 4] == 0
      if not bool(active.any()):
        break
      selected, _ = teacher.choose(observation, legal, counts, sample=True)
      observations.append({key: value[active].clone() for key, value in observation.items()})
      legal_rows.append(legal[active].clone())
      teacher_rows.append(selected[active].clone())
      game_rows.append(torch.arange(batch.size, device=device)[active])
      first_relative.append(observation["global"][active, 11].clone())
      actions = legal.gather(1, selected[:, None]).squeeze(1)
      actions = torch.where(active, actions, torch.full_like(actions, -1))
      batch.step(actions)
      total_steps += int(active.sum())
  batch.check()
  if not observations:
    return None, total_steps, 0
  final_observation, _, _ = batch.read()
  batch.check()
  observations = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
  legal_rows = torch.cat(legal_rows)
  teacher_rows = torch.cat(teacher_rows)
  game_rows = torch.cat(game_rows)
  first_relative = torch.cat(first_relative)
  final_global = final_observation["global"]
  winner = final_global[:, 5]
  done = final_global[:, 4] != 0
  winner = winner[game_rows]
  done = done[game_rows]
  outcomes = rewards.two_dark_outcomes(winner, done, first_relative)
  return (
    {
      "observation": observations,
      "legal": legal_rows,
      "teacher": teacher_rows,
      "rewards": outcomes,
    },
    total_steps,
    int((done & (winner >= 0)).sum()),
  )


def _imitate_labels(model, optimizer, rollout, config, device):
  if rollout is None:
    return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "samples": 0}
  observation, legal = rollout["observation"], rollout["legal"]
  teacher, rewards = rollout["teacher"], rollout["rewards"]
  order = torch.randperm(len(teacher), device=device)
  policy_values, value_values, entropies = [], [], []
  model.train()
  for _ in range(config.epochs):
    for begin in range(0, len(order), config.minibatch):
      rows = order[begin : begin + config.minibatch]
      logits, outcome = model(
        {key: value[rows] for key, value in observation.items()},
        legal[rows],
        return_outcome_logits=True,
      )
      safe = logits.masked_fill(~torch.isfinite(logits), -1e9)
      policy_loss = F.cross_entropy(safe, teacher[rows])
      value_loss = F.cross_entropy(outcome, (rewards[rows] + 1).long())
      probability = safe.softmax(-1)
      entropy = -(probability * safe.log_softmax(-1)).sum(-1).mean()
      loss = policy_loss + config.value_weight * value_loss - config.entropy * entropy
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
      policy_values.append(policy_loss.detach())
      value_values.append(value_loss.detach())
      entropies.append(entropy.detach())
  return {
    "loss": float(
      (
        torch.stack(policy_values).mean()
        + config.value_weight * torch.stack(value_values).mean()
        - config.entropy * torch.stack(entropies).mean()
      ).cpu()
    ),
    "policy_loss": float(torch.stack(policy_values).mean().cpu()),
    "value_loss": float(torch.stack(value_values).mean().cpu()),
    "entropy": float(torch.stack(entropies).mean().cpu()),
    "samples": int(len(teacher)),
  }


def _save_teacher(model, optimizer, config, update, output):
  atomic_save(
    {
      "format": "two-dark-ataraxos-v1",
      COORDINATE_FORMAT_KEY: BOARD_XY,
      "phase": "warmstart",
      "teacher": HiddenMacV7Teacher.name,
      "config": asdict(config),
      "update": update,
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
    },
    output / "latest.pt",
  )


def train_teacher(args):
  output = Path(args.output_dir)
  with training_output(output):
    _train_teacher(args, output)


def _train_teacher(args, output):
  if not torch.cuda.is_available():
    raise RuntimeError("warm-start requires CUDA")
  device = torch.device(args.device)
  if device.index is None:
    device = torch.device("cuda", torch.cuda.current_device())
  torch.cuda.set_device(device)
  config = ImitationConfig(
    envs=args.envs,
    max_plies=args.max_plies,
    history_limit=args.history_limit,
    width=args.width,
    depth=args.depth,
    heads=args.heads,
    minibatch=args.minibatch,
    epochs=args.epochs,
    lr=args.lr,
    seed=args.seed,
  )
  torch.manual_seed(config.seed)
  model = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET,
    width=config.width,
    history_length=config.history_limit,
    depth=config.depth,
    heads=config.heads,
  ).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
  teacher = HiddenMacV7Teacher()
  write_json(output / "config.json", asdict(config))
  with (output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
    for update in range(1, args.updates + 1):
      began = time.perf_counter()
      rollout, steps, decisive = _collect_labels(model, config, device, teacher)
      stats = _imitate_labels(model, optimizer, rollout, config, device)
      row = {
        "update": update,
        "steps": steps,
        "decisive": decisive,
        "seconds": time.perf_counter() - began,
        **stats,
      }
      metrics.write(json.dumps(row) + "\n")
      metrics.flush()
      _save_teacher(model, optimizer, config, update, output)
      print(json.dumps(row), flush=True)


def teacher_main(argv):
  parser = judge.ruleset_parser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--updates", type=int, default=8)
  parser.add_argument("--envs", type=int, default=128)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--history-limit", type=int, default=32)
  parser.add_argument("--width", type=int, default=384)
  parser.add_argument("--depth", type=int, default=8)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--minibatch", type=int, default=256)
  parser.add_argument("--epochs", type=int, default=3)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--seed", type=int, default=20261121)
  train_teacher(parser.parse_args(argv))


def main(argv=None):
  argv = list(sys.argv[1:] if argv is None else argv)
  ruleset, argv = judge.split_ruleset_args(argv)
  if ruleset == judge.two_dark.RULESET:
    if argv[:1] == ["imitate"]:
      return teacher_main(argv[1:])
    return segment_main(argv)
  return run(parse_args(argv))


if __name__ == "__main__":
  main()
