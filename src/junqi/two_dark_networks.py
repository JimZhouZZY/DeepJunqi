"""Ataraxos move network sized for the 60-cell two-dark GPU observation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .two_dark import CELLS, PIECE_KINDS


class AtaraxosTwoMoveNet(nn.Module):
  """Transformer policy/value network for ``CudaTwoBatch`` observations."""

  def __init__(self, *, width=384, history_length=32, depth=8, heads=8):
    super().__init__()
    if width < 8 or depth < 1 or heads < 1 or width % heads:
      raise ValueError("width, depth and heads are incompatible")
    if history_length < 1:
      raise ValueError("two-dark Ataraxos observations require history")
    self.width = width
    self.history_length = history_length
    self.depth = depth
    self.heads = heads
    self.register_buffer("cell_ids", torch.arange(CELLS), persistent=False)
    self.register_buffer("kind_bits", 1 << torch.arange(PIECE_KINDS), persistent=False)
    cell_features = 4 + 3 + 2 * (PIECE_KINDS + 1) + 4 + PIECE_KINDS + 2 * history_length
    self.cell_projection = nn.Linear(cell_features, width)
    self.value_projection = nn.Linear(2 + 2 + 2, width)
    self.position = nn.Parameter(torch.empty(1, CELLS + 1, width))
    nn.init.trunc_normal_(self.position, std=0.1)
    self.layers = nn.ModuleList(
      [
        nn.TransformerEncoderLayer(
          width,
          heads,
          dim_feedforward=4 * width,
          dropout=0.0,
          activation="relu",
          batch_first=True,
          norm_first=True,
        )
        for _ in range(depth)
      ]
    )
    self.norm = nn.LayerNorm(width)
    self.query = nn.Linear(width, width)
    self.key = nn.Linear(width, width)
    self.outcome = nn.Linear(width, 3)

  def _features(self, observation):
    cells = observation["cells"]
    events = observation["history"]
    support = observation.get("piece_support")
    if support is None:
      support = cells.new_full(cells.shape[:2], (1 << PIECE_KINDS) - 1)
    terrain = F.one_hot(cells[..., 0].long().clamp(0, 3), 4)
    owner = F.one_hot((cells[..., 1].long() + 1).clamp(0, 2), 3)
    own_kind = F.one_hot((cells[..., 2].long() + 1).clamp(0, PIECE_KINDS), PIECE_KINDS + 1)
    public_kind = F.one_hot((cells[..., 3].long() + 1).clamp(0, PIECE_KINDS), PIECE_KINDS + 1)
    support = ((support.long().unsqueeze(-1) & self.kind_bits) != 0).to(cells.dtype)
    positions = self.cell_ids[None, :, None]
    origin = positions == events[:, None, :, 1]
    destination = positions == events[:, None, :, 2]
    moves = destination.float() - origin.float()
    battles = destination * (events[:, None, :, 3].clamp_min(0) / 3)
    return torch.cat(
      (
        terrain,
        owner,
        own_kind,
        public_kind,
        cells[..., 4:6],
        (cells[..., 6:8].float() - 8) / 8,
        support,
        moves,
        battles,
      ),
      dim=-1,
    )

  def _encode(self, observation):
    _cells, events, state = observation["cells"], observation["history"], observation["global"]
    if events.shape[1] != self.history_length:
      raise ValueError("history width does not match the two-dark network")
    board = self._features(observation)
    phase = state[:, 2:4].float() / torch.tensor([1000, 200], device=state.device)
    alive = state[:, 6:8].float()
    first = F.one_hot(state[:, 11].long().clamp(0, 1), 2).float()
    value = self.value_projection(torch.cat((phase, alive, first), dim=-1))
    tokens = torch.cat((value[:, None], self.cell_projection(board.float())), dim=1)
    tokens = tokens + self.position
    for layer in self.layers:
      tokens = layer(tokens)
    return self.norm(tokens)

  def forward_distribution(self, observation, legal_ids):
    tokens = self._encode(observation)
    cells = tokens[:, 1:]
    products = self.query(cells) @ self.key(cells).transpose(-2, -1)
    logits = products.flatten(start_dim=1).gather(1, legal_ids.long().clamp_min(0))
    logits = logits / math.sqrt(self.width)
    valid = legal_ids >= 0
    logits = logits.masked_fill(~valid, -torch.inf)
    first = torch.arange(legal_ids.shape[1], device=legal_ids.device) == 0
    logits = logits.masked_fill(~valid.any(dim=1, keepdim=True) & first, 0.0)
    return logits, self.outcome(tokens[:, 0])

  def forward(self, observation, legal_ids, *, return_outcome_logits=False):
    logits, outcome = self.forward_distribution(observation, legal_ids)
    if return_outcome_logits:
      return logits, outcome
    probabilities = outcome.softmax(dim=-1)
    return logits, probabilities[:, 2] - probabilities[:, 0]


__all__ = ["AtaraxosTwoMoveNet"]
