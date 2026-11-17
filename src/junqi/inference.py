"""统一加载行棋策略，并按当前席位的可见观测推理。"""

import math
from dataclasses import dataclass

import numpy as np

from . import CELLS, RULESET, SEATS, Kind, Outcome
from .checkpoint import read_checkpoint
from .heuristics import HEURISTICS, choose_heuristic


@dataclass(frozen=True)
class HeuristicPolicy:
  name: str
  history_length: int = 8

  def __call__(self, observation, ids, offsets, rng):
    return choose_heuristic(self.name, observation, ids, offsets, rng)


def quiet_reversal_mask(observation, legal):
  history = observation["history"]
  indices = np.arange(history.shape[1])
  if not len(indices):
    return np.zeros(legal.shape, dtype=bool)
  last_own = np.where(history[:, :, 0] == 0, indices, -1).max(axis=1)
  rows = np.arange(len(legal))
  previous = history[rows, last_own]
  quiet = (history[:, :, 3] == Outcome.QUIET) & (history[:, :, 8] == 0)
  quiet &= (history[:, :, 4:8] == -1).all(axis=2)
  uninterrupted = ((indices < last_own[:, None]) | quiet).all(axis=1)
  reverse = previous[:, 2].astype(np.int32) * CELLS + previous[:, 1]
  empty = observation["cells"][rows, previous[:, 1], 1] == -1
  return (
    (legal == reverse[:, None]) & (legal >= 0) & ((last_own >= 0) & uninterrupted & empty)[:, None]
  )


def _last_flag_mask(observation, legal):
  cells = observation["cells"][np.arange(len(legal))[:, None], legal % CELLS]
  one_enemy_left = observation["global"][:, 7:10:2].sum(axis=1) == 1
  enemy = (cells[:, :, 1] == 1) | (cells[:, :, 1] == 3)
  return (legal >= 0) & enemy & (cells[:, :, 3] == Kind.FLAG) & one_enemy_left[:, None]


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
  ):
    import torch

    from .policy import make_move_network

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
    checkpoint = read_checkpoint(path, inference=True)
    self.requires_piece_support = checkpoint["model_config"].get("architecture") == "ataraxos"
    self.model = make_move_network(**checkpoint["model_config"]).to(self.device).eval()
    self.model.load_state_dict(checkpoint["model"])
    self.model.requires_grad_(False)
    self.generator = None if self.greedy else torch.Generator(device=self.device)
    model_history = self.model.history_length
    self.history_length = max(model_history, SEATS) if reversal_penalty else model_history
    if checkpoint.get("history_limit", model_history) != model_history:
      raise ValueError(f"inconsistent checkpoint history length: {path}")
    if checkpoint.get("ruleset", RULESET) != RULESET:
      raise ValueError(f"checkpoint ruleset does not match {RULESET!r}: {path}")

  def _forward(self, observation, ids, offsets, *, distribution=False):
    import torch

    from .policy import pad_legal, tensor_observation

    if self.requires_piece_support and "piece_support" not in observation:
      raise RuntimeError("Ataraxos inference requires the rebuilt Junqi engine with piece_support")
    history = observation["history"]
    # 输入窗口按权重配置裁剪或左填充，时间顺序与真实事件计数保持一致。
    available = history.shape[1]
    model_history = self.model.history_length
    policy_observation = observation
    if available != model_history:
      policy_observation = dict(observation)
      if available > model_history:
        # Preserve the engine's unpadded event count when cropping.
        policy_observation["history"] = history[:, available - model_history :]
        global_features = observation["global"].copy()
        global_features[:, 10] = np.minimum(global_features[:, 10], model_history)
        policy_observation["global"] = global_features
      else:
        policy_observation["history"] = np.pad(
          history,
          ((0, 0), (model_history - available, 0), (0, 0)),
          constant_values=-1,
        )
    padded = pad_legal(ids, offsets)
    legal = torch.as_tensor(padded, device=self.device)
    inputs = tensor_observation(policy_observation, self.device)
    if distribution and self.requires_piece_support:
      logits, value = self.model(inputs, legal, return_outcome_logits=True)
    else:
      logits, value = self.model(inputs, legal)
    return padded, legal, logits, value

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
      return padded, logits.cpu().numpy(), value.cpu().numpy()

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
        finish = torch.as_tensor(_last_flag_mask(observation, padded), device=self.device)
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
