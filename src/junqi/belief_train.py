"""训练信念模型：双暗预测存活敌子的身份，四暗自回归预测其余三席的初始阵型。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from copy import deepcopy
from datetime import timedelta
from importlib import import_module
from itertools import count
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from . import INVENTORY, KINDS, LAYOUT_SIZE, NO_ACTION, SEATS, Batch, board, judge
from .agent import (
  FOUR_DARK_BELIEF_FORMAT,
  four_dark_model_view,
  load_belief_model,
  load_move_model,
  load_setup_policy,
  make_policy,
  select_actions,
  select_rows,
  tensor_observation,
)
from .arena import checkpoint_setups
from .checkpoint import BOARD_XY, LEGACY_ZERO, atomic_save, replay_paths
from .networks import AtaraxosBeliefNet, AtaraxosMoveNet, TwoDarkBeliefNet
from .search import belief_frame, belief_inputs, build_constraints, replay_decisions

TWO = judge.two_dark
CELLS, PIECE_KINDS = TWO.CELLS, TWO.PIECE_KINDS
PIECES = len(TWO.DEPLOYMENT_CELLS)
OBSERVATION_KEYS = ("cells", "history", "global", "piece_support", "capture_counts")
PIECE_KEYS = ("cells", "domains", "battles")
FRAME_KEYS = ("labels", *OBSERVATION_KEYS, *(f"piece_{key}" for key in PIECE_KEYS))
SELECTION_METRICS = {"selfplay": "nll", "replays": "replay_nll"}
JEPA_TARGETS = ("middle", "final", "residual", "interaction")
REPLAY_READERS = {"jgs": "utils.import_replays:read_record"}


def _average(values):
  """按样本数加权汇总各批的指标，最后一列是样本数。"""
  metrics = np.asarray(values)
  return np.average(metrics[:, :-1], weights=metrics[:, -1], axis=0), int(metrics[:, -1].sum())


# 双暗：固定行棋策略在 CUDA 裁判上自博弈，逐子预测存活敌子。
@torch.no_grad()
def collect_two_dark(model, checkpoint, args, device):
  """Labels come from the sampled layout; network inputs use only the active seat's view."""
  setups = checkpoint_setups(checkpoint, 2 * args.envs, device, args.seed, args.layout_library)
  layouts = judge.two_dark_setup_layouts(setups.reshape(args.envs, 2, PIECES))
  first = np.arange(args.envs) % 2
  saved = checkpoint["config"]
  batch = judge.CudaBatch(
    layouts,
    first=first,
    ruleset=TWO.RULESET,
    device=device,
    history_limit=model.history_length,
    repetition_rule=saved.get("repetition_rule", "threefold"),
    no_combat_limit=saved.get("no_combat_limit", 200),
    ply_limit=saved.get("max_plies", TWO.MAX_PLY),
  )
  # A public token is an army/slot pair, independent of the corresponding kind.
  red = np.asarray(TWO.DEPLOYMENT_CELLS)
  black = np.sort(CELLS - 1 - red)
  tokens = np.full((args.envs, CELLS), -1, dtype=np.int32)
  tokens[:, np.r_[red, black]] = np.arange(2 * PIECES)
  offsets = np.arange(PIECES)
  frames = []
  for ply in range(args.plies):
    obs, legal, counts = batch.read()
    active = obs["global"][:, 4] == 0
    ids = torch.where(active)[0].cpu().numpy()
    if not len(ids):
      break
    if ply % args.sample_every == 0:
      seat = (first[ids] + ply) % 2
      enemy = 1 - seat
      board_tokens = tokens[ids]
      matches = board_tokens[:, None, :] == (enemy[:, None] * PIECES + offsets)[:, :, None]
      present = matches.any(axis=-1)
      squares = matches.argmax(axis=-1)
      relative = np.where(seat[:, None] == 0, squares, CELLS - 1 - squares)
      masks = obs["piece_support"][ids].cpu().numpy()
      masks = np.where(present, np.take_along_axis(masks, relative, axis=1), 0)
      frames.append(
        {
          **{key: value[ids].cpu() for key, value in obs.items()},
          "positions": torch.from_numpy(np.where(present, relative, -1)),
          "masks": torch.from_numpy(masks),
          "labels": torch.from_numpy(layouts[ids, enemy].astype(np.int64)),
          "game": torch.from_numpy(ids),
        }
      )
    choices = select_actions(model, obs, legal, counts, active, False, device)
    actions = legal.gather(1, choices[:, None]).squeeze(1)
    batch.step(actions.masked_fill(~active, -1))
    red_view, _, _ = batch.read(viewer=0)
    events = red_view["history"][ids, -1].cpu().numpy()
    source, destination, result = events[:, 1:4].T
    attacker = tokens[ids, source]
    tokens[ids, source] = -1
    survived = result <= 1
    tokens[ids[survived], destination[survived]] = attacker[survived]
    both_died = result == 3
    tokens[ids[both_died], destination[both_died]] = -1
  batch.check()
  if not frames:
    raise ValueError("self-play yielded no belief samples")
  return {key: torch.cat([frame[key] for frame in frames]) for key in frames[0]}


def score_two_dark(model, data, rows, device):
  def take(key):
    return data[key][rows].to(device)

  observation = {key: take(key) for key in ("cells", "history", "piece_support")}
  masks = take("masks")
  labels = take("labels")
  bits = 1 << torch.arange(PIECE_KINDS, device=device)
  allowed = (masks.long()[..., None] & bits) != 0
  present = take("positions") >= 0
  if not bool(allowed.gather(-1, labels[..., None]).squeeze(-1)[present].all()):
    raise ValueError("a live enemy's label conflicts with the judge's public candidate mask")
  choices = allowed.sum(dim=-1)
  ambiguous = choices > 1
  if not bool(ambiguous.any()):
    return None
  logits = model(observation, take("positions"), masks)[ambiguous]
  filtered = logits.masked_fill(~allowed[ambiguous], -torch.inf)
  target = labels[ambiguous]
  return (
    F.cross_entropy(filtered, target),
    choices[ambiguous].float().log().mean(),
    (filtered.argmax(-1) == target).float().mean(),
    len(target),
  )


def train_two_dark(args):
  device = torch.device(args.device)
  torch.manual_seed(args.seed)
  move, checkpoint, weights = load_move_model(
    args.checkpoint,
    device,
    ruleset=TWO.RULESET,
    use_ema=True,
    coordinate_format=args.coordinate_format,
  )
  data = collect_two_dark(move, checkpoint, args, device)
  config = dict(history=move.history_length, width=args.width)
  del move
  model = TwoDarkBeliefNet(**config).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
  validation = data["game"] % 5 == 0
  train_rows = torch.where(~validation)[0]
  valid_rows = torch.where(validation)[0]
  if not len(train_rows) or not len(valid_rows):
    raise ValueError("belief training requires separate training and validation games")
  for epoch in range(1, args.epochs + 1):
    model.train()
    for rows in train_rows[torch.randperm(len(train_rows))].split(args.batch_size):
      stats = score_two_dark(model, data, rows, device)
      if stats is not None:
        optimizer.zero_grad(set_to_none=True)
        stats[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
    model.eval()
    with torch.no_grad():
      values = []
      for rows in valid_rows.split(args.batch_size):
        stats = score_two_dark(model, data, rows, device)
        if stats is not None:
          values.append([float(value) for value in stats])
    if not values:
      raise ValueError("validation games contained no ambiguous surviving pieces")
    (nll, uniform, accuracy), labels = _average(values)
    print(
      json.dumps(
        {
          "epoch": epoch,
          "nll": nll,
          "mask_uniform_nll": uniform,
          "accuracy": accuracy,
          "ambiguous_labels": labels,
        }
      ),
      flush=True,
    )
  atomic_save(
    {
      "format": "two-dark-belief-v1",
      "config": config,
      "model": model.state_dict(),
      "move_update": int(checkpoint["update"]),
      "move_weights": weights,
    },
    args.output,
  )


# 四暗：完整对局后重放棋谱取样，教师强制训练自回归信念网络。
def collect_four_dark(
  policy, setup, history_length, *, games, sample_every, seed, allow_pass, teacher_history=None
):
  """用同一行棋策略下完整对局，再从每局随机一席的决策点取样。

  网络输入只含该席可见的信息；标签是其余三席的真实初始阵型，按解码顺序排列。
  """
  rng = np.random.default_rng(seed)
  if setup is None:
    layouts = np.stack([judge.random_layouts(int(s)) for s in rng.integers(2**31, size=games)])
  else:
    layouts = np.stack([np.asarray(setup.sample(rng, SEATS), dtype=np.uint8) for _ in range(games)])
  batch = Batch(games, allow_pass=allow_pass)
  judge.reset_layouts(batch, layouts)
  while True:
    observation = batch.observe(history_limit=policy.history_length, canonical=True)
    rows = np.flatnonzero(observation["global"][:, 4] == 0)
    if not rows.size:
      break
    ids, offsets = batch.legal_actions(canonical=True)
    actions = np.full(games, NO_ACTION, dtype=np.int32)
    actions[rows] = policy(*select_rows(observation, ids, offsets, rows), rng)
    batch.step(actions, canonical=True)

  frames = []
  for game in range(games):
    frames.extend(
      record_frames(
        judge.record_at(batch, game),
        history_length,
        sample_every=sample_every,
        rng=rng,
        game=game,
        teacher_history=teacher_history,
      )
    )
  if not frames:
    raise ValueError("self-play yielded no belief samples")
  return _stack_frames(frames, frames[0])


def _stack_frames(frames, keys):
  return {key: np.stack([frame[key] for frame in frames]) for key in keys}


def _teacher_frame(game, seat, history_length):
  """两名敌席只看到各自合法的观测。顺序与解码器的第一、第三席一致。"""
  views = []
  for relative in (1, 3):
    viewer = (seat + relative * game.direction) % SEATS
    view = judge.observe_for(game, viewer, history_limit=history_length, canonical=True)
    views.append(four_dark_model_view(view, game.direction))
  return {f"teacher_{key}": np.stack([v[key] for v in views]) for key in OBSERVATION_KEYS}


def record_frames(record, history_length, *, sample_every, rng, game=None, teacher_history=None):
  """一局棋里随机一席的信念帧：输入只含该席可见的信息，标签是其余三席的真实阵型。

  自对弈和真人复盘走的是同一段：两边的样本必须逐字段同构，才能混进同一批反传。
  `game` 只有自对弈用得上，用来按局切开验证集；复盘不带这一列。
  """
  layouts = np.asarray(record["layouts"], dtype=np.uint8)
  if layouts.shape != (SEATS, LAYOUT_SIZE):
    raise ValueError("record layouts do not cover four seats")
  seat = int(rng.integers(SEATS))
  order, _ = belief_frame(seat, record.get("direction", 1))
  labels = layouts.reshape(-1)[order]
  phase = int(rng.integers(sample_every))

  frames = []
  for turn, (position, state) in enumerate(replay_decisions(record, seat, history_length)):
    if turn % sample_every != phase:
      continue
    pieces = belief_inputs(state, build_constraints(state))
    frame = {
      **{key: state.observation[key] for key in OBSERVATION_KEYS},
      **{f"piece_{key}": pieces[key] for key in PIECE_KEYS},
      "labels": labels,
    }
    if game is not None:
      frame["game"] = np.int64(game)
    if teacher_history is not None:
      frame.update(_teacher_frame(position, seat, teacher_history))
    frames.append(frame)
  return frames


def load_replay_reader(spec):
  """按 `模块:函数` 取出读取器：传入一个路径，返回一份裁判记录。

  训练不认识任何档案格式，由调用方在命令行上指名谁会读；`REPLAY_READERS` 里的简名
  是已有解析器的快捷写法，展开后仍是 `模块:函数`，只有真用到时才导入。
  """
  module, _, name = REPLAY_READERS.get(spec, spec).partition(":")
  if not module or not name:
    names = ", ".join(sorted(REPLAY_READERS))
    raise ValueError(f"expected MODULE:FUNCTION or one of [{names}], got {spec!r}")
  return getattr(import_module(module), name)


def collect_replay_frames(
  load, paths, history_length, *, sample_every, seed, wanted=None, teacher_history=None
):
  """沿着打乱后的档案逐局取帧；给了 `wanted` 就攒够即停，否则全取。

  `load` 把一个档案读成裁判记录，档案格式由调用方掌握。读不动的那一局直接跳过——
  几万局的棋谱里总有个别残档，不该让整轮训练停下来。
  """
  rng = np.random.default_rng(seed)
  frames = []
  for position in rng.permutation(len(paths)):
    try:
      frames.extend(
        record_frames(
          load(paths[position]),
          history_length,
          sample_every=sample_every,
          rng=rng,
          teacher_history=teacher_history,
        )
      )
    except (ValueError, OSError, KeyError, IndexError):
      continue
    if wanted is not None and len(frames) >= wanted:
      break
  if not frames:
    raise ValueError("replays yielded no belief frames")
  return _stack_frames(frames if wanted is None else frames[:wanted], frames[0])


class ReplaySource:
  """注入给 `train_four_dark` 的复盘来源。

  训练帧每轮重抽：档案顺序、取样席位和相位都跟着种子变，同一批棋谱不会每轮都给出
  同一批帧。验证帧只算一次就存住，按 rank 切开，合起来是完整那份。
  """

  def __init__(
    self, load, paths, *, sample_every, validation_paths=(), seed=0, rank=0, world_size=1
  ):
    if not paths:
      raise ValueError("no replay files to learn from")
    self.load = load
    self.paths = list(paths)
    self.sample_every = sample_every
    self.validation_paths = [
      path for position, path in enumerate(validation_paths) if position % world_size == rank
    ]
    self.seed = seed
    self._validation = None

  def training(self, frames, seed, *, history_length, teacher_history=None):
    return collect_replay_frames(
      self.load,
      self.paths,
      history_length,
      sample_every=self.sample_every,
      seed=seed,
      wanted=frames,
      teacher_history=teacher_history,
    )

  def validation(self, *, history_length):
    if not self.validation_paths:
      return None
    if self._validation is None:
      self._validation = collect_replay_frames(
        self.load,
        self.validation_paths,
        history_length,
        sample_every=self.sample_every,
        seed=[self.seed, 0, 0, 4],
      )
    return self._validation


def build_replay_source(args, load):
  """按命令行装好复盘来源，并在 stderr 记一行规模，便于事后核对这一跑用了多少局。"""
  rank = int(os.environ.get("RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  suffix = args.replay_suffix
  held = (
    [] if args.validation_replays is None else replay_paths(args.validation_replays, suffix=suffix)
  )
  # 各 rank 必须对相同的验证集执行归约，不能一部分跳过复盘验证。
  if (
    args.validation_replays is not None
    and min(len(held), args.validation_replay_games) < world_size
  ):
    raise ValueError("replay validation needs at least one game per rank")
  source = ReplaySource(
    load,
    replay_paths(args.replays, args.replay_index, args.replay_split, suffix=suffix),
    sample_every=args.replay_sample_every,
    validation_paths=held[: args.validation_replay_games],
    seed=args.seed,
    rank=rank,
    world_size=world_size,
  )

  print(
    json.dumps(
      {
        "rank": rank,
        "phase": "replay_source",
        "training_games": len(source.paths),
        "validation_games": len(source.validation_paths),
        "replay_share": args.replay_share,
      }
    ),
    file=sys.stderr,
    flush=True,
  )
  return source


def _enemy_tokens(values):
  """按解码席位分组，取两名敌席，保留各自的 25 个初始阵位。"""
  return values.unflatten(1, (SEATS - 1, LAYOUT_SIZE))[:, ::2]


def uncertain_enemies(pieces):
  # 不看教师强制前缀。实战中尚未确定的存活敌子才需要预测。
  domains = _enemy_tokens(pieces["domains"])
  return (_enemy_tokens(pieces["cells"]) >= 0) & ((domains & (domains - 1)) != 0)


def _mask_identities(view, hidden):
  """同步遮蔽棋种和候选位图，保留原始教师输入供完整视角复用。"""
  cells = view["cells"].clone()
  cells[..., 2].masked_fill_(hidden, -1)
  return dict(view, cells=cells, piece_support=view["piece_support"].masked_fill(hidden, 0))


class Alex_JEPA(torch.nn.Module):
  """仅训练时，从本席棋子 token 预测冻结行棋网络在棋子所属席看到的表征。"""

  def __init__(self, belief, teacher, target):
    super().__init__()
    if not isinstance(teacher, AtaraxosMoveNet):
      raise ValueError("Alex_JEPA requires an Ataraxos move checkpoint")
    if target not in JEPA_TARGETS:
      raise ValueError(f"unknown Alex_JEPA target: {target}")
    self.belief = belief
    self.target = target
    if target == "middle":
      # 生成自博弈的策略仍使用完整网络。
      teacher = deepcopy(teacher)
      teacher.layers = teacher.layers[: max(1, len(teacher.layers) // 2)]
      teacher.norm = torch.nn.LayerNorm(teacher.width, elementwise_affine=False)
    self.teacher = teacher.eval().requires_grad_(False)
    width = belief.config["width"]
    # 预测头的初始化不改变基线的 dropout 随机序列。
    with torch.random.fork_rng(devices=[]):
      self.predictor = torch.nn.Sequential(
        torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, teacher.width)
      )
    # 两边都已统一为顺时针模型坐标，只需把东、西两席各自转到北方。
    rotations = np.asarray(board()["rotations"], dtype=np.int64)
    self.register_buffer("rotations", torch.from_numpy(rotations[[-1, -3]]), persistent=False)

  @torch.no_grad()
  def targets(self, views, cells):
    # 展平样本和敌席，按同一枚棋子的当前格取目标。阵亡格在损失中排除。
    obs = {key: value.flatten(0, 1) for key, value in views.items()}
    locations = self.rotations[None].expand(len(cells), -1, -1).gather(2, cells.clamp_min(0))
    index = locations.flatten(0, 1).unsqueeze(-1).expand(-1, -1, self.teacher.width)

    def encode(view):
      memory = self.teacher._encode(view)[:, 1:]
      return memory.gather(1, index).reshape(*cells.shape, -1)

    if self.target in ("middle", "final"):
      return encode(obs)

    # Residual 同时遮蔽持子席所有未公开己子，差值包含其他己子的影响。
    board_cells = obs["cells"]
    hidden = (board_cells[..., 1] == 0) & (board_cells[..., 3] < 0)
    masked = _mask_identities(obs, hidden)
    residual = encode(obs) - encode(masked)
    if self.target == "residual":
      return residual

    # Interaction 再减去无逐手轨迹时的身份差分，保留棋盘、候选和吃子计数。
    empty = torch.full_like(obs["history"], -1)
    static = encode(dict(obs, history=empty)) - encode(dict(masked, history=empty))
    return residual - static

  def forward(self, observation, pieces, labels, views):
    logits, tokens = self.belief(observation, pieces, labels, return_tokens=True)
    predicted = self.predictor(_enemy_tokens(tokens))
    target = self.targets(views, _enemy_tokens(pieces["cells"]))
    valid = uncertain_enemies(pieces)
    if self.target == "interaction":
      # 开局等无差分的目标没有可学习的方向，不计入余弦距离的分母。
      valid = valid & (target.norm(dim=-1) > 1e-6)
    distance = 1 - F.cosine_similarity(predicted, target, dim=-1)
    return logits, (distance * valid).sum() / valid.sum().clamp_min(1)


class _PieceSpectrum:
  """累计验证集表征的二阶矩，按阵位去均值，避免固定阵位嵌入虚增有效秩。"""

  def __init__(self, width, device):
    self.count = torch.zeros(2, LAYOUT_SIZE, 1, device=device)
    self.total = torch.zeros(2, LAYOUT_SIZE, width, device=device)
    self.gram = torch.zeros(width, width, device=device)

  def add(self, tokens, pieces):
    mask = uncertain_enemies(pieces).unsqueeze(-1)
    values = _enemy_tokens(tokens.detach()).float() * mask
    self.count += mask.sum(0)
    self.total += values.sum(0)
    flat = values.flatten(0, 2)
    self.gram.addmm_(flat.T, flat)

  def report(self):
    if dist.is_initialized():
      for value in (self.count, self.total, self.gram):
        dist.all_reduce(value)
    sums = (self.total / self.count.clamp_min(1).sqrt()).flatten(0, 1)
    covariance = (self.gram - sums.T @ sums).cpu().double().numpy()
    spectrum = np.linalg.eigvalsh(covariance).clip(min=0)
    if not spectrum.sum():
      return {"effective_rank": 0.0, "rank_fraction": 0.0}
    p = spectrum[spectrum > 0] / spectrum.sum()
    rank = float(np.exp(-(p * np.log(p)).sum()))
    return {"effective_rank": rank, "rank_fraction": rank / len(spectrum)}


def score_four_dark(model, data, rows, device, *, spectrum=None):
  """返回交叉熵、按剩余库存猜测的基线、准确率和参与统计的棋子数。

  候选集与同席已用尽的库存先屏蔽，只统计仍有多个可选棋种的棋子。
  """
  observation = tensor_observation({key: data[key][rows] for key in OBSERVATION_KEYS}, device)
  pieces = {
    key: torch.as_tensor(data[f"piece_{key}"][rows].astype(np.int64), device=device)
    for key in PIECE_KEYS
  }
  labels = torch.as_tensor(data["labels"][rows].astype(np.int64), device=device)
  auxiliary = None
  if "teacher_cells" in data:
    views = tensor_observation({k: data[f"teacher_{k}"][rows] for k in OBSERVATION_KEYS}, device)
    logits, auxiliary = model(observation, pieces, labels, views)
  elif spectrum is not None:
    logits, tokens = model(observation, pieces, labels, return_tokens=True)
    spectrum.add(tokens, pieces)
  else:
    logits = model(observation, pieces, labels)

  # 解码顺序上每席 25 枚相连，排在前面的同席棋子占用的库存不再可选。
  placed = F.one_hot(labels, KINDS).reshape(len(rows), SEATS - 1, LAYOUT_SIZE, KINDS)
  stock = torch.as_tensor(INVENTORY, device=device) - (placed.cumsum(dim=2) - placed)
  stock = stock.reshape(len(rows), -1, KINDS)
  bits = 1 << torch.arange(KINDS, device=device)
  allowed = ((pieces["domains"][..., None] & bits) != 0) & (stock > 0)
  if not bool(allowed.gather(-1, labels[..., None]).all()):
    raise ValueError("a true kind conflicts with the candidate set or the remaining inventory")
  ambiguous = allowed.sum(dim=-1) > 1
  if not bool(ambiguous.any()):
    return None

  filtered = logits.masked_fill(~allowed, -torch.inf)[ambiguous]
  target = labels[ambiguous]
  weights = (stock * allowed)[ambiguous].float()
  guess = weights.gather(1, target[:, None]).squeeze(1) / weights.sum(dim=1)
  scores = (
    F.cross_entropy(filtered.float(), target),
    -guess.log().mean(),
    (filtered.argmax(-1) == target).float().mean(),
    len(target),
  )
  return scores if auxiliary is None else (*scores, auxiliary)


def _warm_start_encoder(model, source):
  """把同构行棋网络的权重载入信念编码器；行棋网络多出的辅助头不参与。"""
  expected = model.encoder.state_dict()
  weights = {key: value for key, value in source.state_dict().items() if key in expected}
  missing = sorted(set(expected) - set(weights))
  if missing:
    raise ValueError(f"move checkpoint lacks encoder weights: {missing[:3]}")
  model.encoder.load_state_dict(weights)


def _merge_frames(primary, extra):
  """只合并共有字段，训练所需的棋子特征和教师观测必须成套出现。"""
  keys = [key for key in primary if key in extra]
  required = list(FRAME_KEYS)
  if "teacher_cells" in primary or "teacher_cells" in extra:
    required.extend(f"teacher_{key}" for key in OBSERVATION_KEYS)
  missing = [key for key in required if key not in keys]
  if missing:
    raise ValueError(f"replay frames lack {missing[:3]}")
  return {key: np.concatenate([primary[key], extra[key]]) for key in keys}


def train_four_dark(args, replay_source=None):
  """`replay_source` 由调用方注入，核心训练器不认识复盘档案的格式。

  它要给出 `training(frames, seed)`，返回这一轮掺进来的复盘帧；可选的
  `validation()` 给一份固定的真人验证帧。选优依据由 select_on 指定。
  """
  distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
  rank = int(os.environ.get("RANK", "0"))
  device = torch.device(args.device)
  if distributed:
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=45))
  torch.manual_seed(args.seed + rank)
  policy = make_policy(args.checkpoint, device, temperature=args.temperature)
  setup = None if args.setup is None else load_setup_policy(args.setup, device)
  config = dict(
    width=args.width,
    history_length=args.history,
    depth=args.depth,
    decoder_depth=args.decoder_depth,
    heads=args.heads,
    dropout=args.dropout,
  )
  first_round = (args.start_round or 0) + 1
  if args.initial is not None:
    model, initial = load_belief_model(args.initial, device)
    model.requires_grad_(True)
    config = initial["config"]
    if args.start_round is None:
      first_round = int(initial["validation"]["round"]) + 1
  elif args.warm_start_encoder:
    source = getattr(policy, "model", None)
    if not isinstance(source, AtaraxosMoveNet):
      raise ValueError("--warm-start-encoder requires an Ataraxos move checkpoint")
    config.update(
      width=source.width,
      depth=source.depth,
      heads=source.heads,
      history_length=source.history_length,
      use_capture_counts=source.use_capture_counts,
    )
    model = AtaraxosBeliefNet(**config).to(device)
    _warm_start_encoder(model, source)
  else:
    model = AtaraxosBeliefNet(**config).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
  learner = model
  teacher_history = None
  if args.alex_jepa:
    learner = Alex_JEPA(model, getattr(policy, "model", None), args.alex_jepa).to(device)
    teacher_history = learner.teacher.history_length
    # 新预测头从随机初始化开始，主干沿用原学习率。
    optimizer.add_param_group({"params": learner.predictor.parameters(), "scale": 10})
  train_model = (
    DistributedDataParallel(
      learner, device_ids=[device.index], broadcast_buffers=False, find_unused_parameters=True
    )
    if distributed
    else learner
  )
  validation_setup = (
    load_setup_policy(args.validation_setup, device) if args.validation_setup else setup
  )

  def reduce_sum(totals):
    if distributed:
      dist.all_reduce(totals)
    return totals.tolist()

  def collect(games, seed, layout_setup, teacher_history=None):
    return collect_four_dark(
      policy,
      layout_setup,
      model.history_length,
      games=games,
      sample_every=args.selfplay_sample_every,
      seed=seed,
      allow_pass=args.allow_pass,
      teacher_history=teacher_history,
    )

  @torch.no_grad()
  def evaluate(data, prefix=""):
    # 两种来源都按有歧义的身份标签数加权，保留旧检查点的字段名。
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    spectrum = _PieceSpectrum(config["width"], device) if args.probe_rank else None
    rows = np.arange(len(data["labels"]))
    for begin in range(0, len(rows), args.batch_size):
      stats = score_four_dark(
        model, data, rows[begin : begin + args.batch_size], device, spectrum=spectrum
      )
      if stats is not None:
        totals[:3].add_(torch.stack(stats[:3]).double(), alpha=stats[3])
        totals[3] += stats[3]
    nll, inventory, accuracy, labels = reduce_sum(totals)
    if not labels:
      raise ValueError("validation games contained no ambiguous pieces")
    metrics = {
      "nll": nll / labels,
      "inventory_nll": inventory / labels,
      "accuracy": accuracy / labels,
      "labels" if prefix else "ambiguous_labels": int(labels),
    }
    if spectrum is not None:
      metrics.update(spectrum.report())
    return {prefix + key: value for key, value in metrics.items()}

  # 验证局与训练局用不同的种子生成，每轮训练局都是新下的。
  validation_seed = [args.seed, rank, 0, 0]
  if distributed:
    print(
      json.dumps({"rank": rank, "device": str(device), "phase": "collect_validation"}),
      file=sys.stderr,
      flush=True,
    )
  validation = collect(args.validation_games, validation_seed, validation_setup)
  replay_validation = (
    None if replay_source is None else replay_source.validation(history_length=model.history_length)
  )
  # best 只表示指定验证集的教师强制 NLL 最低。搜索棋力另做自由采样与换边评测。
  select_on = args.select_on or ("selfplay" if replay_validation is None else "replays")
  selection = SELECTION_METRICS[select_on]
  best_nll = math.inf
  if rank == 0 and args.best_output is not None and args.best_output.exists():
    previous_best = torch.load(args.best_output, map_location="cpu", weights_only=True)
    best_nll = float(previous_best["validation"].get(selection, math.inf))
    del previous_best
  rounds = count(first_round) if args.rounds == 0 else range(first_round, first_round + args.rounds)
  for round_index in rounds:
    lr = args.lr
    if args.lr_half_life:
      lr = max(args.min_lr, lr * 2 ** (-(round_index - 1) / args.lr_half_life))
    for group in optimizer.param_groups:
      group["lr"] = lr * group.get("scale", 1)
    rng = np.random.default_rng([args.seed, rank, round_index, 2])
    if distributed:
      print(
        json.dumps({"rank": rank, "round": round_index, "phase": "collect_training"}),
        file=sys.stderr,
        flush=True,
      )
    data = collect(args.games, [args.seed, rank, round_index, 1], setup, teacher_history)
    share = 0.0 if replay_source is None else args.replay_share
    if share:
      # share 就是复盘帧在这一轮训练帧里占的份额，两边混在一起打散后一同反传。
      wanted = int(round(len(data["labels"]) * share / (1 - share)))
      if wanted:
        options = {} if teacher_history is None else {"teacher_history": teacher_history}
        extra = replay_source.training(
          wanted, [args.seed, rank, round_index, 3], history_length=model.history_length, **options
        )
        data = _merge_frames(data, extra)
    samples = len(data["labels"])
    usable = samples
    if distributed:
      shared = torch.tensor(samples, device=device)
      dist.all_reduce(shared, op=dist.ReduceOp.MIN)
      usable = int(shared.item())
    if distributed:
      print(
        json.dumps({"rank": rank, "round": round_index, "phase": "optimize", "samples": samples}),
        file=sys.stderr,
        flush=True,
      )
    model.train()
    # 累计到轮末再回传 CPU，避免每批单独读取损失和保存所有批次张量。
    totals = torch.zeros(6, dtype=torch.float64, device=device)
    train_sum, jepa_sum = totals[:2].unbind()
    train_labels = 0
    batches = 0
    for _ in range(args.epochs):
      order = rng.permutation(samples)[:usable]
      for begin in range(0, len(order), args.batch_size):
        stats = score_four_dark(train_model, data, order[begin : begin + args.batch_size], device)
        if distributed:
          active = torch.tensor(int(stats is not None), device=device)
          dist.all_reduce(active, op=dist.ReduceOp.MIN)
          if not active.item():
            raise RuntimeError("a distributed training minibatch has no ambiguous pieces")
        if stats is None:
          continue
        optimizer.zero_grad(set_to_none=True)
        loss = stats[0]
        if args.alex_jepa:
          loss = loss + args.jepa_weight * stats[4]
          jepa_sum.add_(stats[4].detach())
        loss.backward()
        if args.alex_jepa:
          torch.nn.utils.clip_grad_norm_(
            learner.predictor.parameters(), 1.0, error_if_nonfinite=True
          )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        train_sum.add_(stats[0].detach(), alpha=stats[3])
        train_labels += stats[3]
        batches += 1

    model.eval()
    totals[2:] = torch.tensor(
      [samples, usable, train_labels, batches], dtype=totals.dtype, device=device
    )
    train_sum, jepa_sum, samples, used, train_labels, batches = reduce_sum(totals)
    report = {
      "round": round_index,
      "lr": lr,
      "samples": int(samples),
      "used_samples": int(used),
      "train_nll": train_sum / train_labels if train_labels else None,
      **evaluate(validation),
    }
    if replay_validation is not None:
      report.update(evaluate(replay_validation, "replay_"))
    if args.alex_jepa:
      report.update(
        alex_jepa=args.alex_jepa,
        jepa_loss=jepa_sum / batches if batches else None,
        jepa_weight=args.jepa_weight,
      )
    if rank != 0:
      continue
    checkpoint = {
      "format": FOUR_DARK_BELIEF_FORMAT,
      "config": config,
      "model": model.state_dict(),
      "move_checkpoint": str(args.checkpoint),
      "setup": None if args.setup is None else str(args.setup),
      "replay_share": float(share),
      "validation": report,
    }
    atomic_save(checkpoint, args.output)
    report["saved_best"] = args.best_output is not None and report[selection] < best_nll
    if report["saved_best"]:
      atomic_save(checkpoint, args.best_output)
      best_nll = report[selection]
    print(json.dumps(report), flush=True)
  if distributed:
    dist.destroy_process_group()


def _two_dark_main(argv):
  parser = argparse.ArgumentParser(description="训练双暗信念模型，预测存活敌子的身份。")
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--layout-library", type=Path)
  parser.add_argument("--coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--envs", type=int, default=128)
  parser.add_argument("--plies", type=int, default=128)
  parser.add_argument("--sample-every", type=int, default=4)
  parser.add_argument("--epochs", type=int, default=3)
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--width", type=int, default=96)
  parser.add_argument("--seed", type=int, default=1729)
  args = parser.parse_args(argv)
  if min(args.plies, args.sample_every, args.epochs, args.batch_size) < 1 or args.envs < 2:
    parser.error("require at least two environments and positive training dimensions")
  if args.output.exists():
    parser.error("--output would overwrite an existing file")
  train_two_dark(args)


def four_dark_parser():
  """四暗信念训练的命令行；注入复盘来源的工具在这之上再加自己的参数。"""
  parser = argparse.ArgumentParser(
    description="训练四暗自回归信念模型，预测其余三席的初始阵型。", allow_abbrev=False
  )
  parser.add_argument("--checkpoint", required=True, help="生成对局的行棋权重或内置策略名")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--setup", type=Path, help="四席共用的布阵策略或阵型池，默认随机合法阵型")
  parser.add_argument("--validation-setup", type=Path, help="验证专用阵型池")
  parser.add_argument("--initial", type=Path, help="从已有信念权重继续训练，沿用其网络配置")
  parser.add_argument(
    "--alex-jepa",
    nargs="?",
    const="final",
    choices=JEPA_TARGETS,
    help="开启跨视角监督，省略目标时使用 final",
  )
  parser.add_argument("--jepa-weight", type=float, default=0.25, help="跨视角余弦距离的权重")
  parser.add_argument("--probe-rank", action="store_true", help="报告验证集未知敌子表征的有效秩")
  parser.add_argument(
    "--warm-start-encoder", action="store_true", help="编码器沿用行棋网络的结构与权重"
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--temperature", type=float, default=1.0, help="对局中行棋采样的温度")
  parser.add_argument("--allow-pass", action="store_true")
  parser.add_argument("--rounds", type=int, default=1, help="每轮重新生成对局，0 为持续训练")
  parser.add_argument("--games", type=int, default=64, help="每轮的对局数")
  parser.add_argument("--validation-games", type=int, default=16)
  parser.add_argument(
    "--selfplay-sample-every", type=int, default=4, help="自对弈每隔几次决策取一个样本"
  )
  parser.add_argument("--epochs", type=int, default=1)
  parser.add_argument("--batch-size", type=int, default=64)
  parser.add_argument("--lr", type=float, default=1e-4)
  parser.add_argument(
    "--lr-half-life", type=float, default=0, help="学习率减半所需轮数，0 表示关闭"
  )
  parser.add_argument("--min-lr", type=float, default=0)
  parser.add_argument("--start-round", type=int, help="已完成的轮数，下一轮以此为种子偏移")
  parser.add_argument("--best-output", type=Path, help="单独保存验证 NLL 最低的权重")
  parser.add_argument(
    "--select-on",
    choices=tuple(SELECTION_METRICS),
    help="按哪一份验证集挑最优权重，默认有复盘验证帧就按复盘",
  )
  parser.add_argument("--width", type=int, default=384)
  parser.add_argument("--depth", type=int, default=6)
  parser.add_argument("--decoder-depth", type=int, default=4)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--dropout", type=float, default=0.2)
  parser.add_argument("--history", type=int, default=64)
  parser.add_argument("--seed", type=int, default=1729)
  parser.add_argument("--replays", type=Path, help="训练用复盘所在目录")
  parser.add_argument(
    "--replay-reader", help="把一个档案读成裁判记录的函数，写成 模块:函数，或 jgs 这样的简名"
  )
  parser.add_argument("--replay-suffix", default=".jgs", help="复盘档案的扩展名")
  parser.add_argument("--replay-index", type=Path, help="dataset/index.json，按划分取名字")
  parser.add_argument("--replay-split", default="train")
  parser.add_argument("--replay-share", type=float, default=0.0, help="每轮训练帧里复盘占的份额")
  parser.add_argument(
    "--replay-sample-every", type=int, default=4, help="复盘每隔几次决策取一个样本"
  )
  parser.add_argument("--validation-replays", type=Path, help="真人验证用的复盘目录")
  parser.add_argument("--validation-replay-games", type=int, default=400)
  return parser


def validate_four_dark(parser, args):
  """命令行的自洽性检查，注入复盘来源的工具复用同一套。"""
  positive = (
    args.games,
    args.validation_games,
    args.selfplay_sample_every,
    args.replay_sample_every,
    args.validation_replay_games,
    args.epochs,
    args.batch_size,
  )
  if args.rounds < 0 or min(positive) < 1 or args.lr <= 0:
    parser.error("rounds must be nonnegative; other training sizes and lr must be positive")
  if args.initial is not None and args.warm_start_encoder:
    parser.error("--initial already fixes the encoder; drop --warm-start-encoder")
  if not math.isfinite(args.jepa_weight) or args.jepa_weight <= 0:
    parser.error("--jepa-weight must be positive and finite")
  if not all(math.isfinite(x) for x in (args.lr, args.lr_half_life, args.min_lr)):
    parser.error("learning-rate settings must be finite")
  if args.lr_half_life < 0 or not 0 <= args.min_lr <= args.lr:
    parser.error("invalid learning-rate decay settings")
  if args.start_round is not None and args.start_round < 0:
    parser.error("--start-round must be nonnegative")
  if args.best_output and args.best_output.resolve() == args.output.resolve():
    parser.error("--best-output must differ from --output")
  if args.output.exists():
    parser.error("--output would overwrite an existing file")
  if not 0 <= args.replay_share < 1:
    parser.error("--replay-share must be in [0, 1)")
  if args.replays is None and (args.replay_share or args.validation_replays is not None):
    parser.error("--replay-share and --validation-replays need --replays")
  if args.replays is not None and not args.replay_share and args.validation_replays is None:
    parser.error("nothing to do with --replays: give --replay-share or --validation-replays")
  if args.replays is not None and not args.replay_reader:
    parser.error("--replays needs --replay-reader MODULE:FUNCTION to read the archives")
  if args.select_on == "replays" and args.validation_replays is None:
    parser.error("--select-on replays needs --validation-replays")
  return args


def _four_dark_main(argv):
  parser = four_dark_parser()
  args = validate_four_dark(parser, parser.parse_args(argv))
  try:
    source = None
    if args.replays is not None:
      source = build_replay_source(args, load_replay_reader(args.replay_reader))
    train_four_dark(args, source)
  except (ValueError, OSError, ImportError, AttributeError) as error:
    parser.error(str(error))


def main(argv=None):
  ruleset, argv = judge.split_ruleset_args(argv)
  if judge.is_two_dark(ruleset):
    _two_dark_main(argv)
  else:
    _four_dark_main(argv)


if __name__ == "__main__":
  main()
