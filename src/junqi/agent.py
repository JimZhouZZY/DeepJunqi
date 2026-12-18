"""把本席观测交给策略，返回合法行棋或布阵决策。"""

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import (
  CELLS,
  KINDS,
  LAYOUT_SIZE,
  NO_ACTION,
  PASS_ACTION,
  RULESET,
  SEATS,
  Kind,
  board,
  deployment_mask,
)
from .checkpoint import (
  BOARD_XY,
  LEGACY_ZERO,
  checkpoint_coordinate_format,
  migrate_zero_coordinate_checkpoint,
  move_checkpoint_weights,
  read_checkpoint,
  read_setup_checkpoint,
  write_json,
)
from .heuristics import HEURISTICS, HeuristicPolicy, last_flag_mask, quiet_reversal_mask

if TYPE_CHECKING:
  import torch


TABULAR_SETUP_FORMAT = "junqi-setup-v1"
HUMAN_LAYOUT_FORMAT = "junqi-human-layouts-v2"
FOUR_DARK_BELIEF_FORMAT = "four-dark-belief-v1"


# 观测与合法动作打包：保留行顺序、原始 dtype 和终局占位动作。
def subset_legal(ids, offsets, rows):
  counts = offsets[rows + 1] - offsets[rows]
  compact_offsets = np.concatenate(([0], np.cumsum(counts)))
  positions = np.arange(compact_offsets[-1]) + np.repeat(
    offsets[rows] - compact_offsets[:-1], counts
  )
  return ids[positions], compact_offsets


def subset_observation(obs, rows):
  return {name: values[rows] for name, values in obs.items()}


def pad_legal(ids, offsets):
  """Pack ragged legal IDs by row. Every batch has at least one column."""
  counts = np.diff(offsets)
  width = max(1, int(counts.max(initial=0)))
  padded = np.full((len(counts), width), NO_ACTION, dtype=np.int32)
  if len(ids):
    row = np.repeat(np.arange(len(counts)), counts)
    column = np.arange(len(ids)) - np.repeat(offsets[:-1], counts)
    padded[row, column] = ids
  return padded


def select_rows(observation, ids, offsets, rows):
  """按给定行序同时选择观测与稀疏动作，保留行内动作次序。"""
  selected_ids, selected_offsets = subset_legal(ids, offsets, rows)
  return subset_observation(observation, rows), selected_ids, selected_offsets


def tensor_observation(observation, device, *, include_capture_counts=True):
  """Copy numeric observation arrays to the model device without expanding dtypes."""
  import torch

  tensors = {
    key: torch.as_tensor(observation[key], device=device) for key in ("cells", "history", "global")
  }
  if "piece_support" in observation:
    tensors["piece_support"] = torch.as_tensor(
      np.asarray(observation["piece_support"], dtype=np.int32), device=device
    )
  if include_capture_counts and "capture_counts" in observation:
    tensors["capture_counts"] = torch.as_tensor(observation["capture_counts"], device=device)
  if (
    "pass_history" in observation
    and "pass_remaining" in observation
    and device is not None
    and torch.device(device).type == "cuda"
  ):
    # 两种跳过状态都是单字节，合并成一次主机到 GPU 的传输。
    history = np.asarray(observation["pass_history"], dtype=np.int8)
    remaining = np.asarray(observation["pass_remaining"], dtype=np.uint8)
    packed = torch.as_tensor(
      np.concatenate((history, remaining.view(np.int8)), axis=-1), device=device
    )
    tensors["pass_history"] = packed[..., :-SEATS]
    tensors["pass_remaining"] = packed[..., -SEATS:].view(torch.uint8)
  else:
    for key in ("pass_history", "pass_remaining"):
      if key in observation:
        tensors[key] = torch.as_tensor(observation[key], device=device)
  return tensors


def sample_actions(logits, legal_ids, *, logprobs=None):
  """Sample action IDs and reuse the exact log probabilities when supplied."""
  import torch
  from torch.nn import functional as F

  if logprobs is None:
    logprobs = F.log_softmax(logits, dim=1)
  # 指数分布取负对数得到 Gumbel 噪声，在合法动作中按策略概率采样。
  noise = torch.empty_like(logits).exponential_().log_()
  index = (logits - noise).argmax(dim=1)
  action = legal_ids.gather(1, index[:, None]).squeeze(1)
  selected_logprob = logprobs.gather(1, index[:, None]).squeeze(1)
  return action, index, selected_logprob


# 行棋策略：工厂、历史窗口适配与推理时的动作选择。
@lru_cache(maxsize=1)
def _four_dark_mirror():
  coordinates = board()["coordinates"]
  by_position = {tuple(row): index for index, row in enumerate(coordinates)}
  axis = int(coordinates[:, 0].min()) + int(coordinates[:, 0].max())
  cells = np.array([by_position[axis - int(x), y] for x, y in coordinates] + [-1], dtype=np.int32)
  seats = (-np.arange(SEATS)) % SEATS
  masks = np.arange(1 << SEATS)
  mirrored_masks = sum(((masks >> seat) & 1) << target for seat, target in enumerate(seats))
  # 查表的末项对应 OBS 中的 -1，保留空格、未亮旗和历史填充。
  return cells, np.append(seats, -1), np.append(mirrored_masks, -1)


def _mirror_four_dark_observation(view, cells, seats, masks):
  """左右镜像 canonical 观测；单局和带批次维的观测共用同一套索引。"""
  reflected = dict(view)
  cell_order = cells[:CELLS]
  seat_order = seats[:SEATS]
  board_rows = view["cells"][..., cell_order, :]
  board_rows[..., 1] = seats[board_rows[..., 1]]
  board_rows[..., 6:8] = view["cells"][..., 6:8]
  reflected["cells"] = board_rows
  for field in ("piece_support", "capture_counts"):
    if field in view:
      reflected[field] = view[field][..., cell_order]
  if "remaining_inventory" in view:
    reflected["remaining_inventory"] = view["remaining_inventory"][..., seat_order, :]
  if "pass_remaining" in view:
    reflected["pass_remaining"] = view["pass_remaining"][..., seat_order]
    reflected["pass_history"] = seats[view["pass_history"]].astype(view["pass_history"].dtype)

  history = view["history"].copy()
  history[..., 0] = seats[history[..., 0]]
  history[..., 1:3] = cells[history[..., 1:3]]
  history[..., 4:8] = cells[history[..., 4:8][..., seat_order]]
  history[..., 8] = masks[history[..., 8]]
  reflected["history"] = history
  status = view["global"].copy()
  status[..., [0, 1, 11]] = seats[status[..., [0, 1, 11]]]
  status[..., 6:10] = status[..., 6:10][..., seat_order]
  reflected["global"] = status
  return reflected


def _mirror_four_dark_actions(actions, cells):
  mirrored = actions.copy()
  board_actions = (actions != PASS_ACTION) & (actions >= 0)
  moves = actions[board_actions]
  mirrored[board_actions] = cells[moves // CELLS] * CELLS + cells[moves % CELLS]
  return mirrored


def mirror_four_dark_openings(layouts, first, canonical):
  """把逆时针棋谱整体映到模型的顺时针视角，重放后无需逐帧镜像。"""
  cells, seats, _ = _four_dark_mirror()
  _, _, slots = setup_geometry()
  # 东西两席互换，每席的阵型左右翻转。前缀已按各手行动席旋转，只需镜像格点。
  mirrored = layouts[:, seats[:SEATS], :][:, :, slots]
  return mirrored, seats[first], _mirror_four_dark_actions(canonical, cells)


def four_dark_policy_inputs(game, history_length):
  """返回模型观测、模型合法动作，以及逐项对应的裁判 canonical 动作。"""
  view = game.observe(history_limit=history_length, canonical=True)
  actions = game.legal_actions(canonical=True)
  if game.direction == 1:
    return view, actions, actions

  # 转到本席朝北后做左右镜像，交换东、西。队伍归属与历史时间顺序保持原样。
  cells, seats, masks = _four_dark_mirror()
  mirrored_actions = _mirror_four_dark_actions(actions, cells)
  order = np.argsort(mirrored_actions)
  view = _mirror_four_dark_observation(view, cells, seats, masks)
  return view, mirrored_actions[order], actions[order]


def four_dark_batch_policy_inputs(observation, ids, direction):
  """把同一行棋方向的批量 canonical 观测与合法动作换成模型约定。

  返回的动作与传入的 `ids` 逐项对应，推进裁判时仍使用原编号。
  """
  if direction == 1:
    return observation, ids
  cells, seats, masks = _four_dark_mirror()
  return (
    _mirror_four_dark_observation(observation, cells, seats, masks),
    _mirror_four_dark_actions(ids, cells),
  )


def fit_history(observation, length):
  """把批量观测的历史窗口裁剪或左填充到 `length`，时间顺序与真实事件计数保持一致。"""
  history = observation["history"]
  available = history.shape[1]
  if available == length:
    return observation
  fitted = dict(observation)
  if available > length:
    # Preserve the engine's unpadded event count when cropping.
    fitted["history"] = history[:, available - length :]
    if "pass_history" in observation:
      fitted["pass_history"] = observation["pass_history"][:, available - length :]
    global_features = observation["global"].copy()
    global_features[:, 10] = np.minimum(global_features[:, 10], length)
    fitted["global"] = global_features
  else:
    fitted["history"] = np.pad(
      history, ((0, 0), (length - available, 0), (0, 0)), constant_values=-1
    )
    if "pass_history" in observation:
      fitted["pass_history"] = np.pad(
        observation["pass_history"], ((0, 0), (length - available, 0)), constant_values=-1
      )
  return fitted


def four_dark_model_cells(seat, direction):
  """返回绝对格点到该席模型观测格点的映射，与 `four_dark_policy_inputs` 的视角一致。"""
  cells = np.argsort(np.asarray(board()["rotations"])[seat])
  if direction != 1:
    cells = _four_dark_mirror()[0][cells]
  return cells.astype(np.int64)


def make_move_network(architecture="graph", *, ruleset=RULESET, **config):
  from .judge import is_two_dark
  from .networks import AtaraxosMoveNet, PolicyValueNet

  two = is_two_dark(ruleset)
  if architecture == "graph" and not two:
    return PolicyValueNet(**config)
  if architecture == "ataraxos":
    return AtaraxosMoveNet(ruleset=ruleset, **config)
  raise ValueError(f"unsupported move architecture {architecture!r} for {ruleset!r}")


def validate_inference_precision(device, precision):
  """载入策略时检查目标卡的原生 BF16 能力。"""
  import torch

  device = torch.device(device)
  if precision not in ("fp32", "bf16"):
    raise ValueError("precision must be fp32 or bf16")
  if precision == "bf16":
    if device.type == "cuda" and torch.cuda.is_available():
      with torch.cuda.device(device):
        if torch.cuda.is_bf16_supported(including_emulation=False):
          return
    raise ValueError("bf16 requires a CUDA GPU with native BF16 support")


@contextmanager
def inference_autocast(device, precision):
  """PyTorch 创建 BF16 上下文时也查询当前卡，前向结束后恢复原设备。"""
  import torch

  bf16 = precision == "bf16"
  with torch.cuda.device(device) if bf16 else nullcontext():
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=bf16):
      yield


class CheckpointPolicy:
  def __init__(
    self,
    path,
    device,
    greedy=False,
    *,
    temperature=1.0,
    reversal_penalty=0.0,
    take_last_flag=False,
    precision="fp32",
  ):
    import torch

    if not math.isfinite(temperature) or temperature < 0:
      raise ValueError("temperature must be finite and nonnegative")
    if not math.isfinite(reversal_penalty) or reversal_penalty < 0:
      raise ValueError("reversal penalty must be finite and nonnegative")
    self.name = str(path)
    self.device = torch.device(device)
    self.temperature = 0.0 if greedy else float(temperature)
    self.greedy = self.temperature == 0
    self.reversal_penalty = float(reversal_penalty)
    self.take_last_flag = take_last_flag
    validate_inference_precision(self.device, precision)
    self.model, checkpoint, _ = load_move_model(path, self.device)
    self.requires_piece_support = checkpoint["model_config"].get("architecture") == "ataraxos"
    if precision == "bf16" and not self.requires_piece_support:
      raise ValueError("bf16 inference requires an Ataraxos checkpoint")
    self.precision = precision
    self.model.requires_grad_(False)
    self.requires_capture_counts = getattr(self.model, "use_capture_counts", False)
    self.generator = None if self.greedy else torch.Generator(device=self.device)
    model_history = self.model.history_length
    self.history_length = max(model_history, SEATS) if reversal_penalty else model_history
    if checkpoint.get("history_limit", model_history) != model_history:
      raise ValueError(f"inconsistent checkpoint history length: {path}")

  def _forward(self, observation, ids, offsets, *, distribution=False):
    import torch

    if self.requires_piece_support and "piece_support" not in observation:
      raise RuntimeError("Ataraxos inference requires the rebuilt Junqi engine with piece_support")
    if self.requires_capture_counts and "capture_counts" not in observation:
      raise RuntimeError("Ataraxos inference requires the rebuilt Junqi engine with capture_counts")
    policy_observation = fit_history(observation, self.model.history_length)
    padded = pad_legal(ids, offsets)
    legal = torch.as_tensor(padded, device=self.device)
    inputs = tensor_observation(
      policy_observation, self.device, include_capture_counts=self.requires_capture_counts
    )
    with inference_autocast(self.device, self.precision):
      if distribution and self.requires_piece_support:
        logits, value = self.model(inputs, legal, return_outcome_logits=True)
      else:
        logits, value = self.model(inputs, legal)
    return padded, legal, logits.float(), value

  def predict(self, observation, ids, offsets):
    """Return NumPy arrays for padded legal IDs, raw logits, and value.

    Accept a canonical single observation or a batch. Padded action slots
    have ID NO_ACTION. Value is a signed scalar per graph-network row or
    three raw Ataraxos logits per row in loss, draw, win order.
    """
    import torch

    if observation["cells"].ndim == 2:
      observation = {key: value[None] for key, value in observation.items()}
    with torch.inference_mode():
      padded, _, logits, value = self._forward(observation, ids, offsets, distribution=True)
      return padded, logits.cpu().numpy(), value.float().cpu().numpy()

  def __call__(self, observation, ids, offsets, rng):
    import torch

    with torch.inference_mode():
      padded, legal, logits, _ = self._forward(observation, ids, offsets)
      # 折返与夺旗规则只改变推理选择，不修改网络输出或引擎规则。
      if self.reversal_penalty:
        reverse = torch.as_tensor(quiet_reversal_mask(observation, padded), device=self.device)
        penalty = min(self.reversal_penalty, torch.finfo(logits.dtype).max)
        logits = logits - reverse * penalty
      if not self.greedy:
        generator = self.generator.manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
        noise = torch.empty_like(logits).exponential_(generator=generator).log_()
        if self.temperature <= 1:
          logits = logits - noise * self.temperature
        else:
          logits = logits / min(self.temperature, torch.finfo(logits.dtype).max) - noise
      if self.take_last_flag:
        finish = torch.as_tensor(last_flag_mask(observation, padded), device=self.device)
        logits = logits.masked_fill(finish, torch.inf)
      return legal.gather(1, logits.argmax(dim=1, keepdim=True)).squeeze(1).cpu().numpy()


def make_policy(
  spec, device="cpu", greedy=False, *, temperature=1.0, reversal_penalty=0.0, take_last_flag=False
):
  if spec in HEURISTICS:
    if temperature != 1.0 or reversal_penalty or take_last_flag:
      raise ValueError("inference options require a checkpoint policy")
    return HeuristicPolicy(spec)
  return CheckpointPolicy(
    spec,
    device,
    greedy,
    temperature=temperature,
    reversal_penalty=reversal_penalty,
    take_last_flag=take_last_flag,
  )


def softmax(scores, temperature=1.0):
  """将单行评分转换为概率，供策略分析和价值显示共用。"""
  scores = np.asarray(scores, dtype=np.float64)
  with np.errstate(over="ignore"):
    weights = np.exp((scores - scores.max()) / temperature)
  return weights / weights.sum()


def analyze_policy(policy, observation, ids, offsets, temperature=1.0):
  """统一策略分析接口；展示层只接收评分、动作概率与可选价值。"""
  value = None
  if policy is None:
    scores = np.zeros(len(ids), dtype=np.float64)
  elif isinstance(policy, HeuristicPolicy):
    scores = policy.score_actions(observation, ids, offsets)
  else:
    _, padded_scores, value = policy.predict(observation, ids, offsets)
    valid = np.arange(padded_scores.shape[1])[None] < np.diff(offsets)[:, None]
    scores = padded_scores[valid]
  probabilities = np.empty(len(ids), dtype=np.float64)
  for begin, end in zip(offsets[:-1], offsets[1:]):
    if begin == end:
      continue
    row = scores[begin:end]
    if isinstance(policy, HeuristicPolicy):
      best = row == row.max()
      probabilities[begin:end] = best / best.sum()
    else:
      probabilities[begin:end] = softmax(row, temperature or 1.0)
  return scores, probabilities, value


# 布阵策略：公共几何、表格先验、神经解码和原方向阵型池。
@lru_cache(maxsize=1)
def setup_geometry():
  # 四席布阵沿同一本席格点顺序，镜像只交换左右列。
  cells = board()["deployment_cells"][0].astype(np.int64)
  rows, cols = np.divmod(cells, 5)
  slots = {int(cell): i for i, cell in enumerate(cells)}
  mirror = np.array([slots[5 * r + 4 - c] for r, c in zip(rows, cols)])
  return rows, cols, mirror


@lru_cache(maxsize=1)
def kind_choices(kinds=KINDS):
  masks = np.arange(1 << kinds)[:, None]
  return (masks & (1 << np.arange(kinds))) != 0


def masked_probabilities(logits, choices):
  legal = np.where(choices, logits, -np.inf)
  weights = np.exp(legal - legal.max(axis=-1, keepdims=True))
  return weights / weights.sum(axis=-1, keepdims=True)


class _SetupSampler:
  """布阵策略共用单席采样、四席打包与 JSON 读取接口。"""

  def sample(self, rng, count=None):
    layouts, _, _ = self._draw(rng, 1 if count is None else count)
    return layouts[0] if count is None else layouts

  def sample_layouts(self, rng, count):
    return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

  @classmethod
  def load(cls, path):
    return cls.from_data(json.loads(Path(path).read_text(encoding="utf-8")))


class SetupPolicy(_SetupSampler):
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
    row, col, _ = setup_geometry()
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
    logits[:, : Kind.MINE] -= 3.0 * hq[:, None]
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
    _, _, mirror = setup_geometry()
    lookup = kind_choices()
    # A Gumbel-max draw avoids rescanning a normalizing denominator.
    noise = rng.gumbel(size=(count, LAYOUT_SIZE, KINDS))
    for i in range(count):
      prefix = []
      for slot in range(LAYOUT_SIZE):
        mask = deployment_mask(0, prefix)
        kind = int(np.where(lookup[mask], self.logits[slot] + noise[i, slot], -np.inf).argmax())
        masks[i, slot] = mask
        draws[i, slot] = kind
        prefix.append(kind)
    reflected = rng.integers(2, size=count, dtype=np.uint8).astype(bool)
    layouts = draws.copy()
    layouts[reflected] = draws[reflected][:, mirror]
    return layouts, draws, masks

  def save(self, path):
    write_json(
      path,
      {
        "format": TABULAR_SETUP_FORMAT,
        "ruleset": RULESET,
        "logits": self.logits.tolist(),
      },
    )

  @classmethod
  def from_data(cls, data):
    if (
      not isinstance(data, dict)
      or data.get("format") != TABULAR_SETUP_FORMAT
      or data.get("ruleset") != RULESET
    ):
      raise ValueError("incompatible deployment policy format or ruleset")
    return cls(data.get("logits"))


class AtaraxosSetupPolicy(_SetupSampler):
  """Place seat-local pieces causally using the engine's deployment masks."""

  def __init__(self, model, device="cpu"):
    import torch

    self.device = torch.device(device)
    self.model = model.to(self.device).eval()

  def _draw(self, rng, count):
    import torch

    with torch.inference_mode():
      if count < 0:
        raise ValueError("layout count must be nonnegative")
      # 掩码保证每个前缀都能补全；Gumbel 噪声由调用方 RNG 决定。
      choices = kind_choices()
      _, columns, mirror = setup_geometry()
      draws = np.empty((count, LAYOUT_SIZE), dtype=np.uint8)
      masks = np.empty((count, LAYOUT_SIZE), dtype=np.uint16)
      noise = rng.gumbel(size=(count, LAYOUT_SIZE, KINDS)).astype(np.float32)
      for start in range(0, count, 256):
        end = min(start + 256, count)
        prefixes = [[] for _ in range(end - start)]
        previous = torch.full((len(prefixes), 1), KINDS, device=self.device)
        caches = [None] * len(self.model.blocks)
        for slot in range(LAYOUT_SIZE):
          legal = np.array([deployment_mask(0, prefix) for prefix in prefixes], dtype=np.uint16)
          # Canonicalize the flag to the right headquarters. The engine
          # already enforces that the remaining slots admit completion.
          if columns[slot] < 2:
            legal &= np.uint16((1 << KINDS) - 1 - (1 << Kind.FLAG))
          masks[start:end, slot] = legal
          if not legal.all():
            raise RuntimeError("setup prefix cannot be completed")
          logits = self.model.next_logits(previous, slot, caches).float().cpu().numpy()
          placed = np.where(choices[legal], logits + noise[start:end, slot], -np.inf).argmax(1)
          draws[start:end, slot] = placed
          for prefix, kind in zip(prefixes, placed):
            prefix.append(int(kind))
          previous = torch.as_tensor(placed, device=self.device)[:, None]
      # 网络按统一旗位采样，完成后再随机镜像到原始棋盘。
      reflected = rng.integers(2, size=count, dtype=np.uint8).astype(bool)
      layouts = draws.copy()
      layouts[reflected] = draws[reflected][:, mirror]
      return layouts, draws, masks

  @classmethod
  def load(cls, path, device="cpu"):
    from .networks import AtaraxosSetupNet

    checkpoint = read_setup_checkpoint(path)
    model = AtaraxosSetupNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    return cls(model, device)


@dataclass
class SetupSamples:
  layouts: np.ndarray
  selected_log_probs: torch.Tensor
  behavior_log_probs: torch.Tensor
  legal_masks: torch.Tensor
  outcome_logits: torch.Tensor
  entropy: torch.Tensor
  policy_entropy: torch.Tensor | None = None

  def to(self, device):
    return SetupSamples(
      layouts=self.layouts,
      selected_log_probs=self.selected_log_probs.to(device),
      behavior_log_probs=self.behavior_log_probs.to(device),
      legal_masks=self.legal_masks.to(device),
      outcome_logits=self.outcome_logits.to(device),
      entropy=self.entropy.to(device),
      policy_entropy=None if self.policy_entropy is None else self.policy_entropy.to(device),
    )

  @property
  def pool_hash(self) -> str:
    return hashlib.sha256(self.layouts.tobytes()).hexdigest()


def sample_two_dark_setup_pool(
  model,
  count: int,
  rng: np.random.Generator,
  device: torch.device,
  temperature: float = 1.0,
  *,
  generator: torch.Generator | None = None,
) -> SetupSamples:
  """按原生布阵掩码逐格采样，保留当时的动作概率、胜负与熵预测供 PPO 更新。"""
  import torch

  from .judge import two_dark

  if count < 1:
    raise ValueError("setup pool count must be positive")
  slots = len(two_dark.DEPLOYMENT_CELLS)
  choices = kind_choices(two_dark.PIECE_KINDS)
  layouts = np.empty((count, slots), dtype=np.uint8)
  selected = []
  behavior = []
  legal_history = []
  policy_entropies = []
  previous = torch.full((count, 1), two_dark.PIECE_KINDS, dtype=torch.long, device=device)
  caches = [None] * len(model.blocks)
  prefixes = [[] for _ in range(count)]
  model.eval()
  with torch.inference_mode():
    for slot in range(slots):
      masks = two_dark.deployment_masks(prefixes, slot)
      legal = torch.as_tensor(choices[masks], device=device, dtype=torch.bool)
      logits = model.next_logits(previous, slot, caches).float() / max(float(temperature), 1e-6)
      safe = logits.masked_fill(~legal, -torch.inf)
      distribution = torch.distributions.Categorical(logits=safe)
      piece = torch.multinomial(
        distribution.probs, 1, replacement=True, generator=generator
      ).squeeze(-1)
      selected.append(distribution.log_prob(piece))
      log_behavior = safe.log_softmax(-1)
      behavior.append(log_behavior)
      policy_entropies.append(-(log_behavior.exp() * log_behavior.masked_fill(~legal, 0.0)).sum(-1))
      legal_history.append(legal)
      piece_cpu = piece.cpu().numpy().astype(np.uint8)
      layouts[:, slot] = piece_cpu
      for prefix, kind in zip(prefixes, piece_cpu):
        prefix.append(int(kind))
      previous = piece[:, None]
    layout_tensor = torch.as_tensor(layouts, device=device, dtype=torch.long)
    _, outcome_logits, entropy = model(layout_tensor)
  return SetupSamples(
    layouts=layouts,
    selected_log_probs=torch.stack(selected, dim=1),
    behavior_log_probs=torch.stack(behavior, dim=1),
    legal_masks=torch.stack(legal_history, dim=1),
    outcome_logits=outcome_logits.detach(),
    entropy=entropy.detach(),
    policy_entropy=torch.stack(policy_entropies, dim=1).detach(),
  )


def sample_two_dark_setup_checkpoint(checkpoint, count, device, seed, *, use_ema=True):
  """Sample canonical layouts using a joint checkpoint's setup policy."""
  import torch

  from .networks import AtaraxosSetupNet

  key = "setup_ema_model" if use_ema and "setup_ema_model" in checkpoint else "setup_model"
  if key not in checkpoint:
    raise ValueError("own-layout evaluation requires setup weights or an explicit layout bank")
  config = checkpoint["config"]
  # Module initialization should not perturb the game's sampling seed.
  with torch.random.fork_rng(devices=[]):
    setup = AtaraxosSetupNet(
      width=config["setup_width"], depth=config["setup_depth"], heads=config["setup_heads"]
    )
  setup.load_state_dict(checkpoint[key])
  setup.to(device).eval()
  generator = torch.Generator(device=device).manual_seed(seed)
  return sample_two_dark_setup_pool(
    setup,
    count,
    np.random.default_rng(seed),
    device,
    config.get("setup_temperature", 1.0),
    generator=generator,
  ).layouts


class HumanLayoutPolicy(_SetupSampler):
  """Uniform over distinct layouts in their original recorded orientations."""

  def __init__(self, layouts):
    rows = np.asarray(layouts)
    if rows.ndim != 2 or rows.shape[1] != LAYOUT_SIZE or not len(rows):
      raise ValueError(f"expected a nonempty [N, {LAYOUT_SIZE}] array of layouts")
    if not np.issubdtype(rows.dtype, np.integer) or np.any((rows < 0) | (rows >= KINDS)):
      raise ValueError("layout entries must be valid integer piece kinds")
    unique = {}
    for row in rows.astype(np.uint8):
      layout = row.tobytes()
      deployment_mask(0, layout)
      unique.setdefault(layout, None)
    self.layouts = np.frombuffer(b"".join(unique), dtype=np.uint8).reshape(-1, LAYOUT_SIZE)

  # 保留原档方向，不在采样时额外镜像；左右方向影响上下手关系。
  def sample(self, rng, count=None):
    size = 1 if count is None else count
    if size < 0:
      raise ValueError("layout count must be nonnegative")
    layouts = self.layouts[rng.integers(len(self.layouts), size=size)]
    return layouts[0] if count is None else layouts

  @classmethod
  def from_data(cls, data):
    if (
      not isinstance(data, dict)
      or data.get("format") != HUMAN_LAYOUT_FORMAT
      or data.get("ruleset") != RULESET
    ):
      raise ValueError("incompatible human layout format or ruleset")
    return cls(data.get("layouts"))


# 按文件协议加载布阵；基础策略和 JSON 阵型池不依赖 PyTorch。
def load_setup_policy(path, device="cpu"):
  path = Path(path)
  # JSON 对应表格策略或人类阵型池；张量文件对应神经布阵。
  if path.suffix.lower() == ".json":
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("format") == TABULAR_SETUP_FORMAT:
      return SetupPolicy.from_data(data)

    return HumanLayoutPolicy.from_data(data)

  return AtaraxosSetupPolicy.load(path, device=device)


def load_move_weights(
  checkpoint, device, *, ruleset=RULESET, use_ema=False, coordinate_format=None
):
  """根据规则集读取原快照的网络配置，返回模型及实际选用的权重字段。"""
  from .judge import is_two_dark

  two = is_two_dark(ruleset)
  has_pass_policy = "pass_policy" in checkpoint
  if checkpoint.get("ruleset", ruleset) != ruleset:
    raise ValueError(f"checkpoint ruleset {checkpoint['ruleset']!r} does not match {ruleset!r}")

  key = "model"
  if two:
    if has_pass_policy:
      raise ValueError("the learned pass policy requires a four-dark Ataraxos checkpoint")
    saved = checkpoint["config"]
    config = dict(
      architecture="ataraxos",
      width=int(saved["width"]),
      history_length=int(saved["history_limit"]),
      depth=int(saved["depth"]),
      heads=int(saved["heads"]),
    )
    if use_ema and "ema_model" in checkpoint:
      key = "ema_model"
  else:
    config = checkpoint["model_config"]
    if has_pass_policy:
      if config.get("architecture") != "ataraxos":
        raise ValueError("the learned pass policy requires a four-dark Ataraxos checkpoint")
      config = {**config, "use_pass_policy": True}
  model = make_move_network(ruleset=ruleset, **config).to(device)
  weights = move_checkpoint_weights(checkpoint) if has_pass_policy else checkpoint[key]
  if two:
    model.legacy_zero_coordinates = (
      checkpoint_coordinate_format(checkpoint, coordinate_format) == LEGACY_ZERO
    )
  elif coordinate_format is not None:
    raise ValueError("coordinate override requires a two-dark checkpoint")
  model.load_state_dict(weights)
  return model.eval(), key


def restore_two_dark_move_weights(
  checkpoint, model, ema, *, source_format, migrate, keep_optimizer
):
  """Restore both policies with the observation encoding recorded in the checkpoint."""
  coordinate_format = checkpoint_coordinate_format(checkpoint, source_format)
  if migrate:
    if coordinate_format != LEGACY_ZERO:
      raise ValueError("--migrate-legacy-coordinates requires a legacy-zero-v1 source")
    migrate_zero_coordinate_checkpoint(checkpoint, model, keep_optimizer=keep_optimizer)
    coordinate_format = BOARD_XY
  model.legacy_zero_coordinates = ema.legacy_zero_coordinates = coordinate_format == LEGACY_ZERO
  model.load_state_dict(checkpoint["model"])
  ema.load_state_dict(checkpoint.get("ema_model", checkpoint["model"]))
  return coordinate_format


def load_move_model(path, device, *, ruleset=RULESET, use_ema=False, coordinate_format=None):
  import torch

  from .judge import is_two_dark

  checkpoint = (
    torch.load(path, map_location=device, weights_only=False)
    if is_two_dark(ruleset)
    else read_checkpoint(path, inference=True)
  )
  model, key = load_move_weights(
    checkpoint, device, ruleset=ruleset, use_ema=use_ema, coordinate_format=coordinate_format
  )
  return model, checkpoint, key


def load_belief_model(path, device="cpu"):
  """读取四暗自回归信念网络，返回推理模式的模型和原检查点。"""
  import torch

  from .networks import AtaraxosBeliefNet

  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if checkpoint.get("format") != FOUR_DARK_BELIEF_FORMAT:
    raise ValueError(f"unsupported belief checkpoint: {path}")
  model = AtaraxosBeliefNet(**checkpoint["config"]).to(device)
  model.load_state_dict(checkpoint["model"])
  return model.eval().requires_grad_(False), checkpoint


def masked_action_logits(logits, counts):
  """屏蔽填充动作；终局行留一个有限占位，供批量采样使用。"""
  import torch

  valid = torch.arange(logits.shape[1], device=logits.device)[None, :] < counts[:, None]
  safe = logits.masked_fill(~valid, -torch.inf)
  safe[:, 0] = torch.where(counts > 0, safe[:, 0], torch.zeros_like(safe[:, 0]))
  return safe, valid


def select_actions(model, observation, legal, counts, mask, deterministic, device):
  import torch

  from .heuristics import HiddenMacV7Teacher

  selected = torch.zeros(mask.shape[0], dtype=torch.long, device=device)
  if not bool(mask.any()):
    return selected
  if model is None:
    count = counts[mask].long()
    selected[mask] = (torch.rand(int(mask.sum()), device=device) * count.float()).long()
    return selected
  if isinstance(model, HiddenMacV7Teacher):
    chosen, _ = model.choose(
      {key: value[mask] for key, value in observation.items()},
      legal[mask],
      counts[mask],
      sample=not deterministic,
    )
    selected[mask] = chosen
    return selected
  view = {key: value[mask] for key, value in observation.items()}
  # 同场模型可使用不同的历史窗口，每个模型读取与训练时相同的最近若干步。
  history_length = getattr(model, "history_length", None)
  if history_length is not None and view["history"].shape[1] > history_length:
    start = view["history"].shape[1] - history_length
    view["history"] = view["history"][:, start:]
    if "pass_history" in view:
      view["pass_history"] = view["pass_history"][:, start:]
    view["global"][:, 10].clamp_(max=history_length)
  logits, _ = model(
    view,
    legal[mask],
    return_outcome_logits=True,
  )
  safe_logits, _ = masked_action_logits(logits, counts[mask])
  if deterministic:
    selected[mask] = safe_logits.argmax(dim=1)
  else:
    selected[mask] = torch.distributions.Categorical(logits=safe_logits).sample()
  return selected
