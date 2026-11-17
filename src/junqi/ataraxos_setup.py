"""因果 Transformer 布阵网络与合法前缀的增量采样。"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KINDS, LAYOUT_SIZE, SEATS, Kind, deployment_mask
from .checkpoint import SETUP_FORMAT, read_setup_checkpoint
from .setup_policy import _choices, _geometry

FORMAT = SETUP_FORMAT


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


class AtaraxosSetupPolicy:
  """Place seat-local pieces causally using the engine's deployment masks."""

  def __init__(self, model, device="cpu"):
    self.device = torch.device(device)
    self.model = model.to(self.device).eval()

  @torch.inference_mode()
  def _draw(self, rng, count):
    if count < 0:
      raise ValueError("layout count must be nonnegative")
    # 掩码保证每个前缀都能补全；Gumbel 噪声由调用方 RNG 决定。
    choices = _choices()
    _, columns, mirror = _geometry()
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

  def sample(self, rng, count=None):
    layouts, _, _ = self._draw(rng, 1 if count is None else count)
    return layouts[0] if count is None else layouts

  def sample_layouts(self, rng, count):
    return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

  @classmethod
  def load(cls, path, device="cpu"):
    checkpoint = read_setup_checkpoint(path)
    model = AtaraxosSetupNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    return cls(model, device)
