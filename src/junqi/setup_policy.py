"""合法布阵的表格策略、镜像几何与统一文件加载。"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import KINDS, LAYOUT_SIZE, RULESET, SEATS, Kind, board, deployment_mask
from .utils import write_json

FORMAT = "junqi-setup-v1"


def load_setup_policy(path, device="cpu"):
  path = Path(path)
  # JSON 对应表格策略或人类阵型池；张量文件对应神经布阵。
  if path.suffix.lower() == ".json":
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("format") == FORMAT:
      return SetupPolicy.from_data(data)
    from .human_layouts import HumanLayoutPolicy

    return HumanLayoutPolicy.from_data(data)
  from .ataraxos_setup import AtaraxosSetupPolicy

  return AtaraxosSetupPolicy.load(path, device=device)


@lru_cache(maxsize=1)
def _geometry():
  # 四席布阵沿同一本席格点顺序，镜像只交换左右列。
  cells = board()["deployment_cells"][0].astype(np.int64)
  rows, cols = np.divmod(cells, 5)
  slots = {int(cell): i for i, cell in enumerate(cells)}
  mirror = np.array([slots[5 * r + 4 - c] for r, c in zip(rows, cols)])
  return rows, cols, mirror


@lru_cache(maxsize=1)
def _choices():
  masks = np.arange(1 << KINDS)[:, None]
  return (masks & (1 << np.arange(KINDS))) != 0


def _probabilities(logits, choices):
  legal = np.where(choices, logits, -np.inf)
  weights = np.exp(legal - legal.max(axis=-1, keepdims=True))
  return weights / weights.sum(axis=-1, keepdims=True)


class SetupPolicy:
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
    row, col, _ = _geometry()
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
    _, _, mirror = _geometry()
    lookup = _choices()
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

  def sample(self, rng, count=None):
    """Sample one seat-local layout or an array of shape [count, 25]."""
    layouts, _, _ = self._draw(rng, 1 if count is None else count)
    return layouts[0] if count is None else layouts

  def sample_layouts(self, rng, count):
    """Sample one independent deployment per seat in each game."""
    return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

  def save(self, path):
    write_json(
      path,
      {
        "format": FORMAT,
        "ruleset": RULESET,
        "logits": self.logits.tolist(),
      },
    )

  @classmethod
  def load(cls, path):
    return cls.from_data(json.loads(Path(path).read_text(encoding="utf-8")))

  @classmethod
  def from_data(cls, data):
    if not isinstance(data, dict) or data.get("format") != FORMAT or data.get("ruleset") != RULESET:
      raise ValueError("incompatible deployment policy format or ruleset")
    return cls(data.get("logits"))
