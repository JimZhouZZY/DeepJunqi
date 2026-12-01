"""GPU-compatible adaptation of the HiddenMac heuristic teacher.

The archive candidate is a stateful CPU policy with its own observation contract.
This adapter keeps the parts that are directly observable in the two-dark GPU
state: inventory-constrained combat probabilities, flag pressure, route
progress, material risk, and repetition avoidance. It returns indices into the
packed legal-action rows, so it can label batches without a CPU referee loop.
"""

from __future__ import annotations

import torch

# DeepJunqi kind indices are ordered as sapper ... marshal, mine, bomb, flag.
_KIND_VALUES = (5.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 7.0, 9.0, 1000.0)
_KIND_COUNTS = (3.0, 3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 3.0, 2.0, 1.0)
_KIND_RANKS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 0, 0, 0)


def _combat(attacker: int, defender: int) -> int:
  # 1 attacker win, -1 attacker loss, 0 mutual removal or non-capture.
  if defender == 11:
    return 1
  if attacker == 10 or defender == 10:
    return 0
  if attacker == 0 and defender == 9:
    return 1
  if defender == 9:
    return -1
  if _KIND_RANKS[attacker] > _KIND_RANKS[defender]:
    return 1
  if _KIND_RANKS[attacker] < _KIND_RANKS[defender]:
    return -1
  return 0


_COMBAT = torch.tensor(
  [[_combat(attacker, defender) for defender in range(12)] for attacker in range(12)],
  dtype=torch.float32,
)
_VALUES = torch.tensor(_KIND_VALUES, dtype=torch.float32)
_COUNTS = torch.tensor(_KIND_COUNTS, dtype=torch.float32)


class HiddenMacV7Teacher:
  """A batched, stateless action labeler for the two-dark GPU observation."""

  name = "hiddenmac-heuristic-v7-adapter"

  def __init__(self, *, temperature: float = 0.35):
    if temperature <= 0:
      raise ValueError("temperature must be positive")
    self.temperature = float(temperature)

  def _scores(self, observation, legal):
    cells = observation["cells"]
    support = observation["piece_support"].long()
    actions = legal.clamp_min(0).long()
    source = actions // 60
    target = actions % 60
    rows = torch.arange(len(actions), device=actions.device)[:, None]
    source_cell = cells[rows, source]
    target_cell = cells[rows, target]
    attacker = source_cell[..., 2].long().clamp(0, 11)
    target_support = support[rows, target]
    bits = ((target_support[..., None] >> torch.arange(12, device=legal.device)) & 1).float()
    posterior = bits * _COUNTS.to(legal.device)
    posterior = posterior / posterior.sum(-1, keepdim=True).clamp_min(1.0)

    combat = _COMBAT.to(legal.device)[attacker]
    target_value = _VALUES.to(legal.device)
    attacker_value = _VALUES.to(legal.device)[attacker]
    expected = (posterior * combat * target_value).sum(-1)
    expected -= (posterior * (combat < 0).float() * attacker_value[..., None] * 1.15).sum(-1)
    expected -= (posterior * (combat == 0).float() * attacker_value[..., None] * 0.12).sum(-1)

    # CUDA observations encode an empty cell with owner -1. Owner 0 is the
    # acting player's piece and must never be treated as empty.
    target_empty = target_cell[..., 1] < 0
    target_public = target_cell[..., 3]
    only_flag = target_support == (1 << 11)
    capture_flag = (target_public == 11) | only_flag
    expected = torch.where(capture_flag, torch.full_like(expected, 2000.0), expected)
    expected = torch.where(target_empty, torch.zeros_like(expected), expected)

    # Public geometry terms. Camps are good staging squares, headquarters are
    # high-value targets. Coordinates are already in the acting seat's frame.
    terrain = target_cell[..., 0]
    y = target_cell[..., 7].float()
    source_y = source_cell[..., 7].float()
    progress = (y - source_y) * 0.08
    progress = torch.where(target_empty, progress, torch.zeros_like(progress))
    progress += torch.where(terrain == 2, torch.full_like(progress, 0.12), torch.zeros_like(progress))
    progress += torch.where(terrain == 3, torch.full_like(progress, 1.5), torch.zeros_like(progress))

    # The archive heuristic guards the flag and penalizes needless reversals.
    flag_risk = torch.where((target_support & (1 << 11)) != 0, torch.full_like(expected, 0.8), 0.0)
    risk = torch.where(source_cell[..., 4] > 0, torch.full_like(expected, 0.08), 0.0)
    risk += torch.where(attacker >= 9, torch.full_like(expected, 0.2), torch.zeros_like(expected))
    scores = expected + progress - flag_risk * attacker_value * 0.04 - risk

    # Repeating the exact reverse move is discouraged using the visible history.
    history = observation["history"]
    if history.shape[1]:
      previous_source = history[..., 1][:, -1]
      previous_target = history[..., 2][:, -1]
      reversal = (source == previous_target[:, None]) & (target == previous_source[:, None])
      scores = scores - reversal.float() * 0.8

    return scores

  def choose(self, observation, legal, counts, *, sample: bool = False):
    scores = self._scores(observation, legal)
    valid = torch.arange(legal.shape[1], device=legal.device)[None, :] < counts[:, None]
    scores = scores.masked_fill(~valid, -torch.inf)
    best = scores.argmax(dim=1)
    if sample:
      # Gumbel sampling keeps warm-start data diverse while preserving the
      # deterministic v7 ranking in the low-temperature limit.
      noise = -torch.empty_like(scores).exponential_().log()
      scores = scores / self.temperature + noise
      scores = scores.masked_fill(~valid, -torch.inf)
      best = scores.argmax(dim=1)
    return best, scores


__all__ = ["HiddenMacV7Teacher"]
