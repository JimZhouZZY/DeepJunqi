"""GPU setup-policy sampling and Ataraxos-style setup learning for two-dark."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from . import INVENTORY, KINDS, LAYOUT_SIZE
from .networks import AtaraxosSetupNet


@dataclass
class SetupSamples:
  layouts: np.ndarray
  selected_log_probs: torch.Tensor
  behavior_log_probs: torch.Tensor
  legal_masks: torch.Tensor
  outcome_logits: torch.Tensor
  entropy: torch.Tensor
  policy_entropy: torch.Tensor | None = None

  @property
  def pool_hash(self) -> str:
    return hashlib.sha256(self.layouts.tobytes()).hexdigest()


_TWO_DARK_COLS = 5
_TWO_DARK_ROWS = 6
_TWO_DARK_CAMP_CELLS = frozenset((2 * _TWO_DARK_COLS + 1,
                                   2 * _TWO_DARK_COLS + 3,
                                   3 * _TWO_DARK_COLS + 2,
                                   4 * _TWO_DARK_COLS + 1,
                                   4 * _TWO_DARK_COLS + 3))
_TWO_DARK_DEPLOYMENT_CELLS = np.asarray(
  [
    row * _TWO_DARK_COLS + column
    for row in range(_TWO_DARK_ROWS)
    for column in range(_TWO_DARK_COLS)
    if row * _TWO_DARK_COLS + column not in _TWO_DARK_CAMP_CELLS
  ],
  dtype=np.int64,
)
_TWO_DARK_SLOT_ROWS = _TWO_DARK_DEPLOYMENT_CELLS // _TWO_DARK_COLS
_TWO_DARK_SLOT_COLUMNS = _TWO_DARK_DEPLOYMENT_CELLS % _TWO_DARK_COLS
_TWO_DARK_HQ_SLOTS = frozenset(
  int(slot)
  for slot, column in enumerate(_TWO_DARK_SLOT_COLUMNS)
  if _TWO_DARK_SLOT_ROWS[slot] == 0 and column in (1, 3)
)
_TWO_DARK_SLOT_BY_CELL = {
  int(cell): slot for slot, cell in enumerate(_TWO_DARK_DEPLOYMENT_CELLS)
}
# Black's engine slots are ordered by ascending board cell after vertical reflection.
_TWO_DARK_FLIP_SOURCES = np.argsort(
  (_TWO_DARK_ROWS - 1 - _TWO_DARK_SLOT_ROWS) * _TWO_DARK_COLS + _TWO_DARK_SLOT_COLUMNS
)


def _kind_choices():
  masks = np.arange(1 << KINDS)[:, None]
  return (masks & (1 << np.arange(KINDS))) != 0


def _legal_masks(prefixes, slot):
  """Return legal kind masks for canonical player-relative two-dark slots.

  The compact layout is ordered from a player's headquarters row to the
  front row.  This is the order used by the CUDA two-dark topology after the
  black layout is vertically mirrored by :func:`canonical_to_engine_layouts`.
  """
  masks = np.zeros(len(prefixes), dtype=np.uint16)
  row = int(_TWO_DARK_SLOT_ROWS[slot])
  future_rows = _TWO_DARK_SLOT_ROWS[slot + 1 :]
  future_hq = int(np.isin(np.arange(slot + 1, LAYOUT_SIZE), list(_TWO_DARK_HQ_SLOTS)).sum())
  future_mine_slots = int((future_rows < 2).sum())
  future_bomb_slots = int((future_rows < _TWO_DARK_ROWS - 1).sum())
  for index, prefix in enumerate(prefixes):
    counts = np.bincount(prefix, minlength=KINDS)
    remaining = np.asarray(INVENTORY, dtype=np.int64) - counts
    legal = remaining > 0
    if slot not in _TWO_DARK_HQ_SLOTS:
      legal[11] = False  # flag
    if row >= 2:
      legal[9] = False  # mine
    if row == _TWO_DARK_ROWS - 1:
      legal[10] = False  # bomb
    # Do not consume any slot unless all restricted pieces can still fit into
    # their future legal positions after that candidate is selected.
    future_capacity = np.asarray(
      (future_mine_slots, future_bomb_slots, future_hq), dtype=np.int64
    )
    for kind in np.flatnonzero(legal):
      after = remaining[[9, 10, 11]].copy()
      for special_index, special_kind in enumerate((9, 10, 11)):
        if kind == special_kind:
          after[special_index] -= 1
      if np.any(after > future_capacity):
        legal[kind] = False
    masks[index] = np.uint16(sum((1 << kind) for kind, allowed in enumerate(legal) if allowed))
  return masks


def canonical_to_engine_layouts(layouts):
  """Convert canonical layouts to the two-dark CUDA seat order.

  Seat zero already uses the canonical orientation.  Seat one is stored by
  the CUDA topology from the centre-facing row to its headquarters row, so
  its six deployment rows must be reversed before initialization.
  """
  layouts = np.asarray(layouts, dtype=np.uint8)
  if layouts.ndim != 3 or layouts.shape[1:] != (2, LAYOUT_SIZE):
    raise ValueError(f"expected [N, 2, {LAYOUT_SIZE}] canonical layouts")
  converted = layouts.copy()
  converted[:, 1] = layouts[:, 1][:, _TWO_DARK_FLIP_SOURCES]
  return converted


def sample_setup_pool(
  model: AtaraxosSetupNet,
  count: int,
  rng: np.random.Generator,
  device: torch.device,
  temperature: float = 1.0,
) -> SetupSamples:
  """Sample legal setups and retain behavior data for the setup PPO update.

  The sampler is causal. Every selected piece is drawn from the current setup
  policy after applying the native deployment mask. The setup model is queried
  again after sampling to obtain the outcome and entropy predictions that were
  available when the setup was collected.
  """
  if count < 1:
    raise ValueError("setup pool count must be positive")
  choices = _kind_choices()
  layouts = np.empty((count, LAYOUT_SIZE), dtype=np.uint8)
  selected = []
  behavior = []
  legal_history = []
  policy_entropies = []
  previous = torch.full((count, 1), KINDS, dtype=torch.long, device=device)
  caches = [None] * len(model.blocks)
  prefixes = [[] for _ in range(count)]
  model.eval()
  with torch.inference_mode():
    for slot in range(LAYOUT_SIZE):
      masks = _legal_masks(prefixes, slot)
      legal = torch.as_tensor(choices[masks], device=device, dtype=torch.bool)
      logits = model.next_logits(previous, slot, caches).float() / max(float(temperature), 1e-6)
      safe = logits.masked_fill(~legal, -torch.inf)
      distribution = torch.distributions.Categorical(logits=safe)
      piece = distribution.sample()
      selected.append(distribution.log_prob(piece))
      log_behavior = safe.log_softmax(-1)
      behavior.append(log_behavior)
      policy_entropies.append(
        -(log_behavior.exp() * log_behavior.masked_fill(~legal, 0.0)).sum(-1)
      )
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


def setup_loss(
  model: AtaraxosSetupNet,
  samples: SetupSamples,
  outcomes: torch.Tensor,
  update: int,
  td_lambda: float = 1.0,
  gae_lambda: float = 1.0,
  temperature_coef: float = 0.1,
  kl_coef: float = 0.1,
  value_coef: float = 0.5,
  entropy_coef: float = 1.0,
  clip_range: float = 0.2,
  entropy_norm: float = 10.0,
):
  """Compute the Ataraxos arrangement loss for completed layouts.

  The arrangement value and regularization targets are computed along the
  autoregressive placement sequence.  In particular, the entropy term uses
  its own GAE trace.  Treating the whole remaining negative log likelihood as
  a per-prefix advantage changes the credit assignment and steadily drives
  the setup policy toward low-entropy prefixes.
  """
  if len(outcomes) != len(samples.layouts):
    raise ValueError("setup outcomes and layouts have different lengths")
  layouts = torch.as_tensor(samples.layouts, device=outcomes.device, dtype=torch.long)
  policy_logits, outcome_logits, entropy_pred = model(layouts)
  legal = samples.legal_masks.to(outcomes.device)
  behavior = samples.behavior_log_probs.to(outcomes.device)
  selected_old = samples.selected_log_probs.to(outcomes.device)
  current_log_probs = torch.log_softmax(policy_logits.masked_fill(~legal, -torch.inf), dim=-1)
  selected_new = current_log_probs.gather(-1, layouts.unsqueeze(-1)).squeeze(-1)
  ratio = torch.exp(selected_new - selected_old)
  outcome_class = (outcomes + 1).long().clamp(0, 2)
  old_prob = torch.softmax(samples.outcome_logits.to(outcomes.device), dim=-1)
  old_scalar = old_prob[..., 2] - old_prob[..., 0]

  # Arrangement values are categorical.  The last placement receives the
  # terminal outcome, while earlier placements bootstrap from the next
  # prefix.  This is the same target construction used by ArrangementBuffer.
  terminal_target = F.one_hot(outcome_class, num_classes=3).to(old_prob.dtype)
  target = torch.empty_like(old_prob)
  target[:, -1] = terminal_target
  if target.size(1) > 1:
    target[:, :-1] = old_prob[:, 1:]
  target_scalar = target[..., 2] - target[..., 0]
  scalar_delta = target_scalar - old_scalar
  returns = torch.zeros_like(old_prob)
  advantages = torch.zeros_like(scalar_delta)
  next_returns = torch.zeros_like(old_prob[:, 0])
  next_advantage = torch.zeros_like(scalar_delta[:, 0])
  td_lambda_value = old_prob.new_tensor(float(td_lambda))
  gae_lambda_value = old_prob.new_tensor(float(gae_lambda))
  for position in range(old_prob.size(1) - 1, -1, -1):
    if position == old_prob.size(1) - 1:
      continuation = torch.zeros_like(next_advantage)
    else:
      continuation = torch.ones_like(next_advantage)
    returns[:, position] = target[:, position] + td_lambda_value * (
      next_returns - old_prob[:, position + 1] if position + 1 < old_prob.size(1) else 0.0
    ) * continuation[:, None]
    advantages[:, position] = scalar_delta[:, position] + gae_lambda_value * next_advantage * continuation
    next_returns = returns[:, position]
    next_advantage = advantages[:, position]

  # Regularization is another autoregressive return.  The network predicts
  # future accumulated entropy divided by entropy_norm, so restore the scale
  # before constructing the trace and divide the target again below.
  nll = -selected_old
  entropy_prediction_old = samples.entropy.to(outcomes.device)
  entropy_old = entropy_norm * entropy_prediction_old
  reg_returns = torch.zeros_like(nll)
  reg_gae = torch.zeros_like(nll)
  next_reg_trace = torch.zeros_like(nll[:, 0])
  next_reg_gae = torch.zeros_like(nll[:, 0])
  for position in range(nll.size(1) - 1, -1, -1):
    if position == nll.size(1) - 1:
      reg_delta = nll[:, position] - entropy_old[:, position]
    else:
      reg_delta = nll[:, position] + entropy_old[:, position + 1] - entropy_old[:, position]
    reg_trace = reg_delta + td_lambda_value * (
      next_reg_trace if position + 1 < nll.size(1) else 0.0
    )
    reg_returns[:, position] = reg_trace + entropy_old[:, position]
    reg_gae[:, position] = reg_delta + gae_lambda_value * (
      next_reg_gae if position + 1 < nll.size(1) else 0.0
    )
    next_reg_trace = reg_trace
    next_reg_gae = reg_gae[:, position]

  alpha = float(temperature_coef) / max(1, int(update)) ** 0.3
  advantage = advantages + alpha * reg_gae
  clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
  policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
  finite_new = current_log_probs.masked_fill(~legal, 0.0)
  finite_old = behavior.masked_fill(~legal, 0.0)
  probs = current_log_probs.exp().masked_fill(~legal, 0.0)
  kl = (probs * (finite_new - finite_old)).sum(-1).mean()
  value = -(returns.detach() * F.log_softmax(outcome_logits, dim=-1)).sum(-1).mean()
  entropy_target = reg_returns.detach() / entropy_norm
  entropy_loss = F.mse_loss(entropy_pred, entropy_target)
  total = policy + float(kl_coef) * kl + float(value_coef) * value + float(entropy_coef) * entropy_loss
  return total, {
    "setup_loss": float(total.detach().cpu()),
    "setup_policy_loss": float(policy.detach().cpu()),
    "setup_kl": float(kl.detach().cpu()),
    "setup_value_loss": float(value.detach().cpu()),
    "setup_entropy_loss": float(entropy_loss.detach().cpu()),
    "setup_entropy": float(entropy_pred.detach().mean().cpu()),
    "setup_policy_entropy": float(
      (samples.policy_entropy if samples.policy_entropy is not None else -(behavior.exp() * behavior).sum(-1)).mean().cpu()
    ),
    "setup_samples": int(len(outcomes)),
  }


__all__ = [
  "AtaraxosSetupNet",
  "SetupSamples",
  "canonical_to_engine_layouts",
  "sample_setup_pool",
  "setup_loss",
]
