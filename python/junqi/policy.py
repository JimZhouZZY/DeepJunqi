"""Compact policy and team value for canonical four-dark observations."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import CELLS, KINDS, MAX_HISTORY, NO_ACTION, SEATS, board


def tensor_observation(observation, device):
    """Copy numeric observation arrays to the model device without expanding dtypes."""
    tensors = {
        key: torch.as_tensor(observation[key], device=device)
        for key in ("cells", "history", "global")
    }
    if "piece_support" in observation:
        tensors["piece_support"] = torch.as_tensor(
            np.asarray(observation["piece_support"], dtype=np.int32), device=device
        )
    return tensors


def make_move_network(architecture="graph", **config):
    if architecture == "graph":
        return PolicyValueNet(**config)
    if architecture == "ataraxos":
        from .ataraxos_move import AtaraxosMoveNet

        return AtaraxosMoveNet(**config)
    raise ValueError(f"unknown move architecture: {architecture}")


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


def sample_actions(logits, legal_ids):
    """Sample action IDs and return their local indices and exact log probabilities."""
    logprobs = F.log_softmax(logits, dim=1)
    # An exponential random variable's negative log has the standard Gumbel law.
    noise = torch.empty_like(logits).exponential_().log_()
    index = (logits - noise).argmax(dim=1)
    action = legal_ids.gather(1, index[:, None]).squeeze(1)
    selected_logprob = logprobs.gather(1, index[:, None]).squeeze(1)
    return action, index, selected_logprob


def _adjacency():
    topology = board()
    matrix = torch.zeros((CELLS, CELLS))
    for name in ("road_edges", "rail_edges"):
        first, second = torch.from_numpy(topology[name]).long().T
        matrix[first, second] = 1.0
        matrix[second, first] = 1.0
    return matrix / matrix.sum(dim=1, keepdim=True).clamp_min(1.0)


class _GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.local = nn.Linear(width, width)
        self.neighbors = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)

    def forward(self, cells, adjacency):
        update = self.local(cells) + self.neighbors(adjacency @ cells)
        return self.norm(cells + F.relu(update))


class PolicyValueNet(nn.Module):
    """Score only supplied legal moves and predict signed team outcome.

    Inputs use the acting player's canonical coordinates. ID -1 denotes padding.
    Empty rows have one finite dummy logit, and sampling returns NO_ACTION.
    """

    def __init__(self, width=48, history_length=16):
        super().__init__()
        if width < 8 or not 0 <= history_length <= MAX_HISTORY:
            raise ValueError("require width >= 8 and a valid history length")
        self.width = width
        self.history_length = history_length
        self.register_buffer("adjacency", _adjacency(), persistent=False)
        self.register_buffer("cell_ids", torch.arange(CELLS), persistent=False)
        self.register_buffer("owner_ids", torch.arange(SEATS), persistent=False)
        self.cell_embed = nn.Linear(4 + 5 + 2 * (KINDS + 1) + 4 + 3, width)
        self.cell_position = nn.Parameter(torch.zeros(CELLS, width))
        self.blocks = nn.ModuleList([_GraphBlock(width), _GraphBlock(width)])
        self.event_positions = nn.Embedding(CELLS + 1, 12)
        self.event_embed = nn.Linear(24 + 5 + 5 + 6, width)
        self.event_recency = nn.Parameter(torch.zeros(history_length, width))
        self.event_attention = nn.Linear(width, 1)
        self.context = nn.Sequential(
            nn.Linear((SEATS + 1) * width + 8, width),
            nn.ReLU(),
            nn.Linear(width, width),
        )
        self.action_norm = nn.LayerNorm(width)
        key_width = max(8, width // 2)
        self.source = nn.Linear(width, key_width)
        self.target = nn.Linear(width, key_width)
        self.source_score = nn.Linear(width, 1)
        self.target_score = nn.Linear(width, 1)
        self.value = nn.Linear(width, 1)
        self.score_scale = 1 / math.sqrt(key_width)

    def _cell_features(self, cells, events):
        own_kind = cells[:, :, 2].long() + 1
        public_kind = cells[:, :, 3].long() + 1
        terrain = F.one_hot(cells[:, :, 0].long(), 4)
        owner = F.one_hot(cells[:, :, 1].long() + 1, SEATS + 1)
        own_piece = F.one_hot(own_kind, KINDS + 1)
        public_piece = F.one_hot(public_kind, KINDS + 1)
        properties = cells[:, :, 4:8].float()
        properties = torch.cat((properties[:, :, :2], (properties[:, :, 2:] - 8) / 8), dim=2)
        last_from = self.cell_ids == events[:, -1, 1:2]
        last_to = self.cell_ids == events[:, -1, 2:3]
        last_attack = last_to & (events[:, -1, 3:4] > 0)
        recent = torch.stack((last_from, last_to, last_attack), dim=2)
        inputs = torch.cat((terrain, owner, own_piece, public_piece, properties, recent), dim=2)
        return self.cell_embed(inputs) + self.cell_position

    def _history_features(self, events):
        mask = events[:, :, 0] >= 0
        src = self.event_positions(events[:, :, 1].long() + 1)
        dst = self.event_positions(events[:, :, 2].long() + 1)
        actor = F.one_hot(events[:, :, 0].long() + 1, SEATS + 1)
        outcome = F.one_hot(events[:, :, 3].long() + 1, 5)
        other = events[:, :, 4:].float() / 16
        encoding = self.event_embed(torch.cat((src, dst, actor, outcome, other), dim=2))
        encoding = torch.tanh(encoding + self.event_recency)
        scores = self.event_attention(encoding).squeeze(-1).masked_fill(~mask, -100.0)
        weights = F.softmax(scores, dim=1) * mask
        return (encoding * weights[:, :, None]).sum(dim=1)

    def _encode(self, observation):
        cells, events, global_features = (
            observation["cells"], observation["history"], observation["global"]
        )
        if events.shape[1] != self.history_length:
            raise ValueError("history width does not match the policy configuration")
        last_event = events if self.history_length else cells.new_full((cells.size(0), 1, 10), -1)
        state = self._cell_features(cells, last_event)
        for block in self.blocks:
            state = block(state, self.adjacency)
        ownership = (cells[:, None, :, 1] == self.owner_ids[:, None]).to(state.dtype)
        per_seat = (ownership @ state / 25.0).flatten(start_dim=1)
        history = self._history_features(events) if self.history_length else state.new_zeros(
            (state.size(0), self.width)
        )
        game_phase = torch.stack((
            global_features[:, 2].float().clamp_max(1024) / 1024,
            global_features[:, 3].float() / 70,
            global_features[:, 10].float() / max(1, self.history_length),
            global_features[:, 11].float() / 3,
        ), dim=1)
        context = self.context(torch.cat(
            (per_seat, history, game_phase, global_features[:, 6:10].float()), dim=1
        ))
        return self.action_norm(state + context[:, None, :]), context

    def forward(self, observation, legal_ids):
        cells, context = self._encode(observation)
        valid = legal_ids >= 0
        ids = legal_ids.long().clamp_min(0)
        src = torch.div(ids, CELLS, rounding_mode="floor")
        dst = ids.remainder(CELLS)
        batch = torch.arange(ids.shape[0], device=ids.device)[:, None]
        source = self.source(cells)[batch, src]
        target = self.target(cells)[batch, dst]
        logits = (source * target).sum(dim=-1) * self.score_scale
        logits = logits + self.source_score(cells).squeeze(-1)[batch, src]
        logits = logits + self.target_score(cells).squeeze(-1)[batch, dst]
        logits = logits.masked_fill(~valid, -torch.inf)
        dummy = ~valid.any(dim=1, keepdim=True) & (torch.arange(ids.shape[1], device=ids.device) == 0)
        logits = logits.masked_fill(dummy, 0.0)
        return logits, self.value(context).squeeze(-1).tanh()
