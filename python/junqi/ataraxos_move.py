"""Ataraxos-style board-token encoder for the four-dark information state."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import CELLS, KINDS, MAX_HISTORY, SEATS


class AtaraxosMoveNet(nn.Module):
    """Encode canonical board cells and a value token with pre-norm attention.

    The policy is a source/destination query-key product indexed by legal IDs.
    The value head classifies the acting team's loss, draw, or win. Each public
    history event contributes a signed displacement and a battle-outcome plane.
    Optional per-cell kind support is derived by the engine for this seat only.
    """

    def __init__(self, *, width=384, history_length=32, depth=8, heads=8):
        super().__init__()
        if width < 8 or heads < 1 or width % heads or depth < 1:
            raise ValueError("require depth and heads >= 1 and width >= 8 divisible by heads")
        if not 0 <= history_length <= MAX_HISTORY:
            raise ValueError("invalid history length")
        self.width = width
        self.history_length = history_length
        self.depth = depth
        self.heads = heads
        self.register_buffer("cell_ids", torch.arange(CELLS), persistent=False)
        self.register_buffer("kind_bits", 1 << torch.arange(KINDS), persistent=False)
        self.register_buffer("phase_scale", torch.tensor([1024, 70], dtype=torch.int32),
                             persistent=False)

        cell_features = 4 + (SEATS + 1) + 2 * (KINDS + 1) + 4 + KINDS + 2 * history_length
        self.cell_projection = nn.Linear(cell_features, width)
        self.value_token_projection = nn.Linear(2 + SEATS + SEATS, width)
        self.position = nn.Parameter(torch.empty(1, CELLS + 1, width))
        nn.init.trunc_normal_(self.position, std=0.1)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, dropout=0.0,
                                       activation="relu", batch_first=True, norm_first=True)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.outcome = nn.Linear(width, 3)

    def _board_features(self, cells, events, piece_support):
        terrain = F.one_hot(cells[..., 0].long(), 4)
        owner = F.one_hot(cells[..., 1].long() + 1, SEATS + 1)
        own_kind = F.one_hot(cells[..., 2].long() + 1, KINDS + 1)
        public_kind = F.one_hot(cells[..., 3].long() + 1, KINDS + 1)
        piece_properties = cells[..., 4:6]
        coordinates = (cells[..., 6:8] - 8) / 8
        if piece_support is None:
            piece_support = cells.new_zeros(cells.shape[:2])
        support = (piece_support.long().unsqueeze(-1) & self.kind_bits) != 0

        origin = self.cell_ids[:, None] == events[:, None, :, 1]
        destination = self.cell_ids[:, None] == events[:, None, :, 2]
        moves = destination.float() - origin.float()
        battles = destination * (events[:, None, :, 3].clamp_min(0) / 3)
        return torch.cat((terrain, owner, own_kind, public_kind, piece_properties, coordinates,
                          support, moves, battles), dim=-1)

    def _encode(self, observation):
        cells, events, state = (observation[name] for name in ("cells", "history", "global"))
        if events.shape[1] != self.history_length:
            raise ValueError("history width does not match the policy configuration")
        board = self._board_features(cells, events, observation.get("piece_support"))
        phase = state[:, 2:4].float() / self.phase_scale
        alive = state[:, 6:10]
        first = F.one_hot(state[:, 11].long(), SEATS)
        dtype = self.cell_projection.weight.dtype
        value = self.value_token_projection(torch.cat((phase, alive, first), dim=-1).to(dtype))
        tokens = torch.cat((value[:, None], self.cell_projection(board.to(dtype))), dim=1)
        tokens = tokens + self.position
        for layer in self.layers:
            tokens = layer(tokens)
        return self.norm(tokens)

    def forward_distribution(self, observation, legal_ids):
        """Return legal action logits and raw outcome logits in loss/draw/win order."""
        tokens = self._encode(observation)
        cells = tokens[:, 1:]
        products = self.query(cells) @ self.key(cells).transpose(-2, -1)
        logits = products.flatten(start_dim=1).gather(1, legal_ids.long().clamp_min(0))
        logits = logits / math.sqrt(self.width)
        valid = legal_ids >= 0
        logits = logits.masked_fill(~valid, -torch.inf)
        # A finished environment contributes the same finite dummy as PolicyValueNet.
        first_column = torch.arange(legal_ids.shape[1], device=legal_ids.device) == 0
        logits = logits.masked_fill(~valid.any(dim=1, keepdim=True) & first_column, 0.0)
        return logits, self.outcome(tokens[:, 0])

    def forward(self, observation, legal_ids, *, return_outcome_logits=False):
        logits, outcome = self.forward_distribution(observation, legal_ids)
        if return_outcome_logits:
            return logits, outcome
        probabilities = outcome.softmax(dim=-1)
        return logits, probabilities[:, 2] - probabilities[:, 0]
