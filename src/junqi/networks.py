"""图网络、Ataraxos 行棋网络和因果布阵网络的完整定义。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import CELLS, KINDS, LAYOUT_SIZE, MAX_HISTORY, SEATS, board

DEFAULT_ATARAXOS_HISTORY = 64


# 轻量图网络：格点消息传递、公开历史与队伍价值。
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

  # 输入列序、特征缩放和层属性名与既有 checkpoint 一致。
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
      observation["cells"],
      observation["history"],
      observation["global"],
    )
    if events.shape[1] != self.history_length:
      raise ValueError("history width does not match the policy configuration")
    last_event = events if self.history_length else cells.new_full((cells.size(0), 1, 10), -1)
    state = self._cell_features(cells, last_event)
    for block in self.blocks:
      state = block(state, self.adjacency)
    ownership = (cells[:, None, :, 1] == self.owner_ids[:, None]).to(state.dtype)
    per_seat = (ownership @ state / 25.0).flatten(start_dim=1)
    history = (
      self._history_features(events)
      if self.history_length
      else state.new_zeros((state.size(0), self.width))
    )
    game_phase = torch.stack(
      (
        global_features[:, 2].float().clamp_max(1024) / 1024,
        global_features[:, 3].float() / 70,
        global_features[:, 10].float() / max(1, self.history_length),
        global_features[:, 11].float() / 3,
      ),
      dim=1,
    )
    context = self.context(
      torch.cat((per_seat, history, game_phase, global_features[:, 6:10].float()), dim=1)
    )
    return self.action_norm(state + context[:, None, :]), context

  # 只评分调用方提供的合法动作；终局行保留一个有限的占位 logit。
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


# Ataraxos 行棋：格点 token、合法动作评分与胜和负价值头。
class AtaraxosMoveNet(nn.Module):
  """Encode canonical board cells and a value token with pre-norm attention.

  The policy is a source/destination query-key product indexed by legal IDs.
  The value head classifies the acting team's loss, draw, or win. Each public
  history event contributes a signed displacement and a battle-outcome plane.
  Optional per-cell kind support is derived by the engine for this seat only.
  """

  def __init__(
    self,
    *,
    width=384,
    history_length=DEFAULT_ATARAXOS_HISTORY,
    depth=8,
    heads=8,
    use_capture_counts=False,
  ):
    super().__init__()
    if width < 8 or heads < 1 or width % heads or depth < 1:
      raise ValueError("require depth and heads >= 1 and width >= 8 divisible by heads")
    if not 0 <= history_length <= MAX_HISTORY:
      raise ValueError("invalid history length")
    if type(use_capture_counts) is not bool:
      raise ValueError("use_capture_counts must be a boolean")
    self.width = width
    self.history_length = history_length
    self.depth = depth
    self.heads = heads
    self.use_capture_counts = use_capture_counts
    self.register_buffer("cell_ids", torch.arange(CELLS), persistent=False)
    self.register_buffer("kind_bits", 1 << torch.arange(KINDS), persistent=False)
    self.register_buffer(
      "phase_scale", torch.tensor([1024, 70], dtype=torch.int32), persistent=False
    )

    cell_features = 4 + (SEATS + 1) + 2 * (KINDS + 1) + 4 + KINDS + 2 * history_length
    self.cell_projection = nn.Linear(cell_features, width)
    self.value_token_projection = nn.Linear(2 + SEATS + SEATS, width)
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
    if use_capture_counts:
      self.capture_count_projection = nn.Linear(1, width, bias=False)
      # 热启动时保留原模型的初始输出，同时允许新权重学习吃子计数的作用。
      nn.init.zeros_(self.capture_count_projection.weight)

  # 身份候选集是本席可推断的约束；队友私有等级不进入输入。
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
    return torch.cat(
      (
        terrain,
        owner,
        own_kind,
        public_kind,
        piece_properties,
        coordinates,
        support,
        moves,
        battles,
      ),
      dim=-1,
    )

  # 第一个 token 表示队伍价值，其余 token 按固定格点编号排列。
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
    board_tokens = self.cell_projection(board.to(dtype))
    if self.use_capture_counts:
      counts = observation.get("capture_counts")
      if counts is None:
        raise RuntimeError("Ataraxos model requires a Junqi observation with capture_counts")
      if counts.shape != cells.shape[:2] or counts.dtype != torch.uint8:
        raise ValueError("capture_counts must be uint8 with one value per board cell")
      board_tokens = board_tokens + self.capture_count_projection(counts.unsqueeze(-1).to(dtype))
    tokens = torch.cat((value[:, None], board_tokens), dim=1)
    tokens = tokens + self.position
    for layer in self.layers:
      tokens = layer(tokens)
    return self.norm(tokens)

  def _forward_with_value_features(self, observation, legal_ids):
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
    features = tokens[:, 0]
    return logits, self.outcome(features), features

  # 三分类价值头的顺序固定为负、和、胜。
  def forward_distribution(self, observation, legal_ids):
    """Return legal action logits and raw outcome logits in loss/draw/win order."""
    logits, outcome, _ = self._forward_with_value_features(observation, legal_ids)
    return logits, outcome

  def forward(self, observation, legal_ids, *, return_outcome_logits=False):
    logits, outcome = self.forward_distribution(observation, legal_ids)
    if return_outcome_logits:
      return logits, outcome
    probabilities = outcome.softmax(dim=-1)
    return logits, probabilities[:, 2] - probabilities[:, 0]


class _AtaraxosQuietDrawNet(AtaraxosMoveNet):
  """Expose the training-only auxiliary head through the DDP forward pass."""

  def forward(
    self, observation, legal_ids, *, return_outcome_logits=False, return_quiet_draw_value=False
  ):
    if not return_quiet_draw_value:
      return super().forward(observation, legal_ids, return_outcome_logits=return_outcome_logits)
    logits, outcome, features = self._forward_with_value_features(observation, legal_ids)
    cap = observation["quiet_draw_cap"].to(features.dtype)
    # 辅助头学习预估扣分，保持胜和负头及共享编码器的梯度契约。
    quiet = self.quiet_draw_value(torch.cat((features.detach(), cap[:, None]), dim=1))
    return logits, outcome, quiet.squeeze(-1)


# 因果布阵：同一组层用于整段训练和 K/V 缓存增量解码。
class _CausalBlock(nn.Module):
  def __init__(self, width, heads):
    super().__init__()
    self.heads = heads
    self.attention_norm = nn.LayerNorm(width)
    self.qkv = nn.Linear(width, 3 * width)
    self.attention_out = nn.Linear(width, width)
    self.ffn = nn.Sequential(
      nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width)
    )

  def forward(self, inputs, cache=None):
    batch, length, width = inputs.shape
    qkv = self.qkv(self.attention_norm(inputs))
    query, key, value = (
      qkv.reshape(batch, length, 3, self.heads, width // self.heads)
      .permute(2, 0, 3, 1, 4)
      .unbind(0)
    )
    # 逐格解码复用历史 K/V；整段训练使用同一组层和因果注意力。
    if cache is not None:
      key = torch.cat((cache[0], key), dim=2)
      value = torch.cat((cache[1], value), dim=2)
    attended = F.scaled_dot_product_attention(query, key, value, is_causal=cache is None)
    inputs = inputs + self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))
    return inputs + self.ffn(inputs), (key, value)


class AtaraxosSetupNet(nn.Module):
  """Predict next kind, loss/draw/win and remaining entropy at each prefix."""

  def __init__(self, width=512, depth=4, heads=8):
    super().__init__()
    if min(width, depth, heads) < 1 or width % heads:
      raise ValueError(
        "require positive setup width, depth and heads with width divisible by heads"
      )
    self.config = dict(width=width, depth=depth, heads=heads)
    self.embed = nn.Linear(KINDS, width)
    self.position = nn.Parameter(torch.empty(LAYOUT_SIZE, width))
    nn.init.trunc_normal_(self.position, std=0.1)
    self.blocks = nn.ModuleList(_CausalBlock(width, heads) for _ in range(depth))
    self.output_norm = nn.LayerNorm(width)
    self.policy = nn.Linear(width, KINDS)
    self.outcome = nn.Linear(width, 3)
    self.entropy = nn.Linear(width, 1)

  def _tokens(self, previous, offset):
    # The first token has zero kind features. Later tokens encode the
    # preceding placement, so each prediction excludes the current kind.
    one_hot = F.one_hot(previous, KINDS + 1)[..., :KINDS].to(self.position.dtype)
    return self.embed(one_hot) + self.position[offset : offset + previous.size(1)]

  def forward(self, layouts):
    previous = F.pad(layouts[:, :-1], (1, 0), value=KINDS)
    features = self._tokens(previous, 0)
    for block in self.blocks:
      features, _ = block(features)
    features = self.output_norm(features)
    return self.policy(features), self.outcome(features), self.entropy(features).squeeze(-1)

  def next_logits(self, previous, slot, caches):
    features = self._tokens(previous, slot)
    for i, block in enumerate(self.blocks):
      features, caches[i] = block(features, caches[i])
    return self.policy(self.output_norm(features[:, 0]))
