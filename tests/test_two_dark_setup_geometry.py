import numpy as np

from junqi.judge import two_dark
from junqi.setup_train import canonical_to_engine_layouts

RED_CELLS = np.asarray(two_dark.DEPLOYMENT_CELLS)


def test_two_dark_deployment_geometry_matches_native_topology():
  assert len(RED_CELLS) == 25
  assert set(RED_CELLS) == set(range(30)) - {11, 13, 17, 21, 23}
  assert not (two_dark.deployment_masks([[]], 0)[0] & (1 << 11))
  assert two_dark.deployment_masks([[0]], 1)[0] & (1 << 11)


def test_restricted_pieces_always_have_a_legal_completion():
  rng = np.random.default_rng(20261127)
  prefixes = [[] for _ in range(1024)]
  choices = np.arange(1 << 12)[:, None]
  choices = (choices & (1 << np.arange(12))) != 0
  for slot in range(25):
    masks = two_dark.deployment_masks(prefixes, slot)
    assert np.all(masks != 0)
    legal = choices[masks]
    for index, prefix in enumerate(prefixes):
      prefix.append(int(rng.choice(np.flatnonzero(legal[index]))))
  counts = np.stack([np.bincount(prefix, minlength=12) for prefix in prefixes])
  np.testing.assert_array_equal(
    counts, np.broadcast_to(np.asarray(two_dark.INVENTORY), counts.shape)
  )
  native_types = np.array([*range(10, 100, 10), 1, 2, 3])
  paired = canonical_to_engine_layouts(np.array(prefixes, dtype=np.uint8).reshape(-1, 2, 25))
  black_cells = sorted(set(range(30)) - {6, 8, 12, 16, 18})
  environment = two_dark.Environment()
  for pair in paired:
    red = np.zeros(30, dtype=int)
    black = np.zeros(30, dtype=int)
    red[RED_CELLS] = native_types[pair[0]]
    black[black_cells] = native_types[pair[1]]
    environment.reset(red.tolist(), black.tolist())


def test_black_layout_is_vertically_mirrored_for_cuda_order():
  layouts = np.broadcast_to(np.arange(25, dtype=np.uint8), (1, 2, 25))
  converted = canonical_to_engine_layouts(layouts)
  np.testing.assert_array_equal(converted[:, 0], layouts[:, 0])
  black_cells = sorted(set(range(30)) - {6, 8, 12, 16, 18})
  reflected = [25 - 5 * (cell // 5) + cell % 5 for cell in black_cells]
  np.testing.assert_array_equal(RED_CELLS[converted[0, 1]], reflected)
