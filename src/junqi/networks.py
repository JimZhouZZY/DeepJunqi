"""图网络、Ataraxos 行棋网络、因果布阵网络和信念网络的完整定义。"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from . import (
  CELLS,
  KINDS,
  LAYOUT_SIZE,
  MAX_HISTORY,
  PASS_ACTION,
  PASS_LIMIT,
  RULESET,
  SEATS,
  board_adjacency,
  judge,
)

DEFAULT_ATARAXOS_HISTORY = 64


def _score_pass(logits, pass_actions, remaining, policy=None, features=None):
  # 兼容旧权重的推理先验。额度充足时，跳过的权重至多是最佳走法的 1/100。
  best_move = logits.masked_fill(pass_actions, -torch.inf).amax(dim=1)
  if policy is None:
    margin = math.log(100 * PASS_LIMIT) - remaining[:, 0].float().clamp_min(1).log()
  else:
    margin = policy.margins[remaining[:, 0].long()]
  score = torch.where(best_move == -torch.inf, 0.0, best_move - margin.to(logits.dtype))
  if policy is not None:
    score = score + policy.score(features).squeeze(-1)
  return torch.where(pass_actions, score[:, None], logits)


# 轻量图网络：格点消息传递、公开历史与队伍价值。
def _adjacency():
  matrix = torch.as_tensor(board_adjacency(), dtype=torch.get_default_dtype())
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
    remaining = observation.get("pass_remaining")
    if remaining is not None:
      pass_actions = legal_ids == PASS_ACTION
      ids = ids.masked_fill(pass_actions, 0)
    src = torch.div(ids, CELLS, rounding_mode="floor")
    dst = ids.remainder(CELLS)
    batch = torch.arange(ids.shape[0], device=ids.device)[:, None]
    source = self.source(cells)[batch, src]
    target = self.target(cells)[batch, dst]
    logits = (source * target).sum(dim=-1) * self.score_scale
    logits = logits + self.source_score(cells).squeeze(-1)[batch, src]
    logits = logits + self.target_score(cells).squeeze(-1)[batch, dst]
    logits = logits.masked_fill(~valid, -torch.inf)
    if remaining is not None:
      logits = _score_pass(logits, pass_actions, remaining)
    dummy = ~valid.any(dim=1, keepdim=True) & (torch.arange(ids.shape[1], device=ids.device) == 0)
    logits = logits.masked_fill(dummy, 0.0)
    return logits, self.value(context).squeeze(-1).tanh()


class _PassPolicy(nn.Module):
  def __init__(self, width, history_length):
    super().__init__()
    # 两层都从零开始，构造它们也不改变旧网络使用的 CPU 随机序列。
    with torch.random.fork_rng(devices=[]):
      self.value_projection = nn.Linear(SEATS * (history_length + 1), width, bias=False)
      self.score = nn.Linear(width, 1)
    for parameter in self.parameters():
      nn.init.zeros_(parameter)
    self.register_buffer("seat_ids", torch.arange(SEATS), persistent=False)
    quotas = torch.arange(PASS_LIMIT + 1, dtype=torch.float32).clamp_min(1)
    self.register_buffer("margins", math.log(100 * PASS_LIMIT) - quotas.log(), persistent=False)

  def forward(self, history, remaining, dtype):
    actors = (history[..., None] == self.seat_ids).flatten(start_dim=1)
    features = torch.cat((actors.to(dtype), remaining.to(dtype) / PASS_LIMIT), dim=1)
    return self.value_projection(features)


# Ataraxos 行棋：格点 token、合法动作评分与胜和负价值头。
class AtaraxosMoveNet(nn.Module):
  """按规则集构造行棋网络；动作头和负、和、胜价值头共用同一编码器。"""

  def __init__(
    self,
    *,
    width=384,
    history_length=None,
    depth=8,
    heads=8,
    ruleset=RULESET,
    use_capture_counts=False,
    use_pass_policy=False,
  ):
    super().__init__()
    cells, self.seats, kinds, _ = judge.geometry(ruleset)
    self.ruleset = ruleset
    two = ruleset == judge.two_dark.RULESET
    if history_length is None:
      history_length = 32 if two else DEFAULT_ATARAXOS_HISTORY
    if type(use_capture_counts) is not bool or (use_capture_counts and two):
      raise ValueError("capture counts are supported by the four-dark move network")
    if type(use_pass_policy) is not bool or (use_pass_policy and two):
      raise ValueError("the learned pass policy requires the four-dark move network")
    self.use_capture_counts = use_capture_counts
    if width < 8 or heads < 1 or width % heads or depth < 1:
      raise ValueError("require depth and heads >= 1 and width >= 8 divisible by heads")
    if (two and history_length < 1) or (not two and not 0 <= history_length <= MAX_HISTORY):
      raise ValueError("invalid history length")
    self.width, self.depth, self.heads = width, depth, heads
    self.history_length = history_length
    self.register_buffer("cell_ids", torch.arange(cells), persistent=False)
    self.register_buffer("kind_bits", 1 << torch.arange(kinds), persistent=False)
    if not two:
      self.register_buffer(
        "phase_scale", torch.tensor([1024, 70], dtype=torch.int32), persistent=False
      )
    coordinate_offset = 4 + self.seats + 1 + 2 * (kinds + 1) + 2
    self.coordinate_columns = slice(coordinate_offset, coordinate_offset + 2)
    self.legacy_zero_coordinates = False
    features = coordinate_offset + 2 + kinds + 2 * history_length
    self.cell_projection = nn.Linear(features, width)
    # 历史 checkpoint 以各自的属性名保存价值投影，避免同一层注册两次。
    projection = nn.Linear(2 + 2 * self.seats, width)
    if two:
      self.value_projection = projection
    else:
      self.value_token_projection = projection
    self.position = nn.Parameter(torch.empty(1, cells + 1, width))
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
    self.pass_policy = _PassPolicy(width, history_length) if use_pass_policy else None

  def _encode_tokens(self, board_tokens, value):
    tokens = torch.cat((value[:, None], board_tokens), dim=1) + self.position
    for layer in self.layers:
      tokens = layer(tokens)
    return self.norm(tokens)

  def _forward_with_value_features(self, observation, legal_ids):
    tokens = self._encode(observation)
    cells = tokens[:, 1:]
    products = self.query(cells) @ self.key(cells).transpose(-2, -1)
    ids = legal_ids.long().clamp_min(0)
    remaining = observation.get("pass_remaining")
    if remaining is not None:
      pass_actions = legal_ids == PASS_ACTION
      ids = ids.masked_fill(pass_actions, 0)
    logits = products.flatten(start_dim=1).gather(1, ids)
    logits = logits / math.sqrt(self.width)
    valid = legal_ids >= 0
    logits = logits.masked_fill(~valid, -torch.inf)
    features = tokens[:, 0]
    if remaining is not None:
      logits = _score_pass(logits, pass_actions, remaining, self.pass_policy, features)
    # A finished environment contributes the same finite dummy as PolicyValueNet.
    first_column = torch.arange(legal_ids.shape[1], device=legal_ids.device) == 0
    logits = logits.masked_fill(~valid.any(dim=1, keepdim=True) & first_column, 0.0)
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

  def _board_features(self, cells, events, piece_support):
    """按席数展开本席棋面；双人快照沿用饱和编码与缺省全候选。"""

    def categorical(values, classes):
      indices = values.long()
      if bounded:
        indices = indices.clamp(0, classes - 1)
      return F.one_hot(indices, classes)

    seats = self.seats
    bounded = self.ruleset == judge.two_dark.RULESET
    kinds = self.kind_bits.numel()
    if piece_support is None:
      piece_support = cells.new_full(cells.shape[:2], (1 << kinds) - 1 if bounded else 0)
    candidates = (piece_support.long().unsqueeze(-1) & self.kind_bits) != 0
    origin = self.cell_ids[:, None] == events[:, None, :, 1]
    destination = self.cell_ids[:, None] == events[:, None, :, 2]
    coords = cells[..., 6:8].float() if bounded else cells[..., 6:8]
    # 旧权重只在本模型的输入处代入全零坐标，其他对手仍读取原始观测。
    if self.legacy_zero_coordinates:
      coords = torch.zeros_like(coords)
    return torch.cat(
      (
        categorical(cells[..., 0], 4),
        categorical(cells[..., 1].long() + 1, seats + 1),
        categorical(cells[..., 2].long() + 1, kinds + 1),
        categorical(cells[..., 3].long() + 1, kinds + 1),
        cells[..., 4:6],
        (coords - 8) / 8,
        candidates,
        destination.float() - origin.float(),
        destination * (events[:, None, :, 3].clamp_min(0) / 3),
      ),
      dim=-1,
    )

  def _features(self, observation):
    return self._board_features(
      observation["cells"], observation["history"], observation.get("piece_support")
    )

  def _encode(self, observation):
    state = observation["global"]
    if observation["history"].shape[1] != self.history_length:
      raise ValueError("history width does not match the policy configuration")
    board = self._features(observation)
    two = self.ruleset == judge.two_dark.RULESET
    phase_scale = torch.tensor([1000, 200], device=state.device) if two else self.phase_scale
    phase = state[:, 2:4].float() / phase_scale
    alive = state[:, 6 : 6 + self.seats]
    first = state[:, 11].long()
    if two:
      first = first.clamp(0, 1)
      dtype = torch.float32
      projection = self.value_projection
    else:
      dtype = self.cell_projection.weight.dtype
      projection = self.value_token_projection
    global_features = torch.cat((phase, alive, F.one_hot(first, self.seats)), dim=-1)
    value = projection(global_features.to(dtype))
    if self.pass_policy is not None and "pass_remaining" in observation:
      history = observation.get("pass_history")
      remaining = observation["pass_remaining"]
      if (
        history is None
        or history.shape != (state.shape[0], self.history_length)
        or remaining.shape != (state.shape[0], self.seats)
      ):
        raise ValueError("invalid shape for the four-dark pass history or remaining allowance")
      value = value + self.pass_policy(history, remaining, value.dtype)
    board_tokens = self.cell_projection(board.to(dtype))
    if self.use_capture_counts:
      counts = observation.get("capture_counts")
      if counts is None:
        raise RuntimeError("Ataraxos model requires a Junqi observation with capture_counts")
      if counts.shape != board.shape[:2] or counts.dtype != torch.uint8:
        raise ValueError("capture_counts must be uint8 with one value per board cell")
      board_tokens = board_tokens + self.capture_count_projection(counts.unsqueeze(-1).to(dtype))
    return self._encode_tokens(board_tokens, value)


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


class AtaraxosTwoMoveNet(AtaraxosMoveNet):
  """双人旧网络名，供既有调用方加载同一结构。"""

  def __init__(self, *, width=384, history_length=32, depth=8, heads=8):
    super().__init__(
      ruleset=judge.two_dark.RULESET,
      width=width,
      history_length=history_length,
      depth=depth,
      heads=heads,
    )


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


class TwoDarkBeliefNet(nn.Module):
  """Score each enemy origin token using the current public board and history."""

  def __init__(self, history=32, width=96, depth=2, heads=4):
    super().__init__()
    cells, _, kinds, pieces = judge.geometry(judge.two_dark.RULESET)
    self.history = history
    self.register_buffer("kind_bits", 1 << torch.arange(kinds), persistent=False)
    self.register_buffer("cell_ids", torch.arange(cells), persistent=False)
    self.cell_input = nn.Linear(8 + kinds + 2 * history, width)
    self.candidate_input = nn.Linear(kinds, width)
    self.board_position = nn.Embedding(cells, width)
    self.token_position = nn.Parameter(torch.randn(pieces, width) * 0.05)
    self.dead = nn.Parameter(torch.zeros(1, 1, width))
    self.layers = nn.Sequential(
      *(
        nn.TransformerEncoderLayer(
          width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True
        )
        for _ in range(depth)
      ),
      nn.LayerNorm(width),
    )
    self.head = nn.Linear(width, kinds)

  def forward(self, observation, positions, masks):
    cells, events = observation["cells"], observation["history"]
    squares = self.cell_ids[None, :, None]
    history = (squares == events[:, None, :, 2]).float()
    origins = (squares == events[:, None, :, 1]).float()
    support = (observation["piece_support"][..., None].long() & self.kind_bits) != 0
    scaled = cells.float() / 12
    board = self.cell_input(
      torch.cat(
        (
          scaled,
          support.float(),
          history - origins,
          history * events[:, None, :, 3].clamp_min(0) / 3,
        ),
        dim=-1,
      )
    )
    board = board + self.board_position(self.cell_ids)
    seen = board.gather(1, positions.clamp_min(0)[..., None].expand(-1, -1, board.shape[-1]))
    seen = torch.where(positions[..., None] >= 0, seen, self.dead)
    allowed = (masks[..., None].long() & self.kind_bits) != 0
    tokens = seen + self.token_position + self.candidate_input(allowed.float())
    return self.head(
      self.layers(torch.cat((board, tokens), dim=1))[:, -self.token_position.size(0) :]
    )


# 自回归信念：编码行棋席的可见局面，按固定顺序解码其余三席的初始棋种。
BELIEF_PIECES = (SEATS - 1) * LAYOUT_SIZE
# 每枚棋子保留最近几次碰子。编码为「角色与战果 × 对方棋子」，对方先排 75 枚暗子，
# 再排本席 25 枚；末项是填充。
BELIEF_BATTLES = 4
BELIEF_BATTLE_CODES = 6 * SEATS * LAYOUT_SIZE


class _BeliefBlock(nn.Module):
  """因果自注意力、对局面编码的交叉注意力和前馈层；自注意力可用 K/V 缓存逐枚解码。"""

  def __init__(self, width, heads, dropout):
    super().__init__()
    self.heads = heads
    self.attention_norm = nn.LayerNorm(width)
    self.qkv = nn.Linear(width, 3 * width)
    self.attention_out = nn.Linear(width, width)
    self.cross_norm = nn.LayerNorm(width)
    self.cross = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
    self.ffn = nn.Sequential(
      nn.LayerNorm(width),
      nn.Linear(width, 4 * width),
      nn.ReLU(),
      nn.Dropout(dropout),
      nn.Linear(4 * width, width),
    )
    self.dropout = nn.Dropout(dropout)

  def forward(self, inputs, memory, cache=None):
    batch, length, width = inputs.shape
    qkv = self.qkv(self.attention_norm(inputs))
    query, key, value = (
      qkv.reshape(batch, length, 3, self.heads, width // self.heads)
      .permute(2, 0, 3, 1, 4)
      .unbind(0)
    )
    if cache is not None:
      key = torch.cat((cache[0], key), dim=2)
      value = torch.cat((cache[1], value), dim=2)
    attended = F.scaled_dot_product_attention(query, key, value, is_causal=cache is None)
    attended = self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))
    inputs = inputs + self.dropout(attended)
    context = self.cross_norm(inputs)
    inputs = inputs + self.dropout(self.cross(context, memory, memory, need_weights=False)[0])
    return inputs + self.dropout(self.ffn(inputs)), (key, value)


class AtaraxosBeliefNet(nn.Module):
  """四暗信念网络：以行棋席的模型观测为条件，逐枚给出其余三席初始棋种的评分。

  `pieces` 的三项都按解码顺序排列，每局 75 枚：`cells` 是棋子当前所在的模型格点，
  阵亡为 -1；`domains` 是候选棋种位图；`battles` 是最近几次碰子的编码。
  输出未做候选或库存掩码，由调用方按规则屏蔽。
  """

  def __init__(
    self,
    *,
    width=384,
    history_length=DEFAULT_ATARAXOS_HISTORY,
    depth=6,
    decoder_depth=4,
    heads=8,
    dropout=0.2,
    use_capture_counts=True,
  ):
    super().__init__()
    if decoder_depth < 1 or not 0 <= dropout < 1:
      raise ValueError("require decoder depth >= 1 and dropout in [0, 1)")
    self.config = dict(
      width=width,
      history_length=history_length,
      depth=depth,
      decoder_depth=decoder_depth,
      heads=heads,
      dropout=dropout,
      use_capture_counts=use_capture_counts,
    )
    self.history_length = history_length
    # 编码器与行棋网络同构，行棋权重可以直接载入做热启动；它的动作头和价值头不参与信念。
    self.encoder = AtaraxosMoveNet(
      width=width,
      history_length=history_length,
      depth=depth,
      heads=heads,
      use_capture_counts=use_capture_counts,
    )
    for module in self.encoder.modules():
      if isinstance(module, nn.Dropout):
        module.p = dropout
    self.register_buffer("kind_bits", 1 << torch.arange(KINDS), persistent=False)
    self.piece = nn.Parameter(torch.empty(BELIEF_PIECES, width))
    nn.init.trunc_normal_(self.piece, std=0.1)
    self.dead = nn.Parameter(torch.zeros(width))
    self.domain = nn.Linear(KINDS, width)
    self.previous = nn.Linear(KINDS, width, bias=False)
    self.battle = nn.Embedding(BELIEF_BATTLE_CODES + 1, width, padding_idx=BELIEF_BATTLE_CODES)
    self.blocks = nn.ModuleList(_BeliefBlock(width, heads, dropout) for _ in range(decoder_depth))
    self.output_norm = nn.LayerNorm(width)
    self.head = nn.Linear(width, KINDS)

  def encode(self, observation, pieces):
    """返回局面编码，以及尚未加入前一枚棋种的 75 个棋子 token。"""
    memory = self.encoder._encode(observation)
    board = memory[:, 1:]
    cells = pieces["cells"].long()
    seen = board.gather(1, cells.clamp_min(0)[..., None].expand(-1, -1, board.shape[-1]))
    seen = torch.where(cells[..., None] >= 0, seen, self.dead.to(seen.dtype))
    candidates = (pieces["domains"].long()[..., None] & self.kind_bits) != 0
    tokens = seen + self.piece + self.domain(candidates.to(seen.dtype))
    return memory, tokens + self.battle(pieces["battles"].long()).sum(dim=2)

  def _previous(self, kinds):
    # 首枚没有前一枚棋种，独热编码为全零。
    one_hot = F.one_hot(kinds.long(), KINDS + 1)[..., :KINDS]
    return self.previous(one_hot.to(self.previous.weight.dtype))

  def forward(self, observation, pieces, kinds, *, return_tokens=False):
    """教师强制：`kinds` 是解码顺序上的真实棋种，返回每一枚的棋种评分。"""
    memory, tokens = self.encode(observation, pieces)
    features = tokens + self._previous(F.pad(kinds[:, :-1], (1, 0), value=KINDS))
    for block in self.blocks:
      features, _ = block(features, memory)
    logits = self.head(self.output_norm(features))
    # 附加监督只读取注入真实棋种之前的表征。
    return (logits, tokens) if return_tokens else logits

  def next_logits(self, memory, tokens, previous, index, caches):
    """逐枚解码：`previous` 是上一枚已定的棋种，首枚传 `KINDS`；`caches` 原地更新。"""
    features = tokens[:, index : index + 1] + self._previous(previous[:, None])
    for i, block in enumerate(self.blocks):
      features, caches[i] = block(features, memory, caches[i])
    return self.head(self.output_norm(features[:, 0]))
