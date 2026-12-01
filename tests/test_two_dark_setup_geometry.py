import numpy as np

from junqi import INVENTORY
from junqi.two_dark import Environment
from junqi.two_dark_setup import (
  _TWO_DARK_CAMP_CELLS,
  _TWO_DARK_DEPLOYMENT_CELLS,
  _TWO_DARK_HQ_SLOTS,
  _legal_masks,
  canonical_to_engine_layouts,
)


def test_two_dark_deployment_geometry_matches_native_topology():
  assert len(_TWO_DARK_DEPLOYMENT_CELLS) == 25
  assert set(_TWO_DARK_DEPLOYMENT_CELLS) == set(range(30)) - _TWO_DARK_CAMP_CELLS
  assert _TWO_DARK_HQ_SLOTS == {1, 3}


def test_restricted_pieces_always_have_a_legal_completion():
  rng = np.random.default_rng(20261127)
  prefixes = [[] for _ in range(1024)]
  choices = np.arange(1 << 12)[:, None]
  choices = (choices & (1 << np.arange(12))) != 0
  for slot in range(25):
    masks = _legal_masks(prefixes, slot)
    assert np.all(masks != 0)
    legal = choices[masks]
    for index, prefix in enumerate(prefixes):
      prefix.append(int(rng.choice(np.flatnonzero(legal[index]))))
  counts = np.stack([np.bincount(prefix, minlength=12) for prefix in prefixes])
  np.testing.assert_array_equal(counts, np.broadcast_to(np.asarray(INVENTORY), counts.shape))
  native_types = np.array([*range(10, 100, 10), 1, 2, 3])
  paired = canonical_to_engine_layouts(np.array(prefixes, dtype=np.uint8).reshape(-1, 2, 25))
  black_cells = sorted(set(range(30)) - {6, 8, 12, 16, 18})
  environment = Environment()
  for pair in paired:
    red = np.zeros(30, dtype=int)
    black = np.zeros(30, dtype=int)
    red[_TWO_DARK_DEPLOYMENT_CELLS] = native_types[pair[0]]
    black[black_cells] = native_types[pair[1]]
    environment.reset(red.tolist(), black.tolist())


def test_black_layout_is_vertically_mirrored_for_cuda_order():
  layouts = np.broadcast_to(np.arange(25, dtype=np.uint8), (1, 2, 25))
  converted = canonical_to_engine_layouts(layouts)
  np.testing.assert_array_equal(converted[:, 0], layouts[:, 0])
  black_cells = sorted(set(range(30)) - {6, 8, 12, 16, 18})
  reflected = [25 - 5 * (cell // 5) + cell % 5 for cell in black_cells]
  np.testing.assert_array_equal(
    _TWO_DARK_DEPLOYMENT_CELLS[converted[0, 1]], reflected
  )
