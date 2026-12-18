import json
import unittest
from pathlib import Path

import numpy as np

import junqi
from junqi import judge


def compare_observations(test, actual, expected):
  for key in ("cells", "history", "global", "piece_support", "capture_counts"):
    np.testing.assert_array_equal(actual[key], expected[key])


class JunqiTests(unittest.TestCase):
  def test_flag_capture_eliminates_seat_before_identity_propagation(self):
    # 实战回归：工兵夺旗后，被夺席先退场，不能再把军旗推断到另一座大本营。
    path = Path(__file__).with_name("fixtures") / "flag-capture-inventory.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    final = record["actions"].pop()
    game = judge.replay(**record)
    before = judge.observe_for(game, 0, history_limit=0)
    self.assertFalse(before["piece_support"][118] & (1 << junqi.Kind.MINE))
    self.assertEqual(
      np.count_nonzero(
        (before["cells"][:, 1] == 3) & ((before["piece_support"] & (1 << junqi.Kind.FLAG)) != 0)
      ),
      2,
    )
    self.assertTrue(game.check_action(final)["legal"])
    game.step(final)
    self.assertEqual(game.status()["elimination_reasons"][3], "FLAG_CAPTURED")
    self.assertTrue(game.done)
    self.assertEqual(game.winner, 0)
    for viewer in range(junqi.SEATS):
      view = judge.observe_for(game, viewer, history_limit=0)
      self.assertFalse(np.any(view["cells"][:, 1] == 3))
      self.assertTrue(np.all(view["piece_support"][view["cells"][:, 1] < 0] == 0))

  def test_inferred_flag_survives_replay_without_public_reveal(self):
    # 固定对局中，东席在第 493 步可以确定尚未公开的北席军旗。
    game = junqi.Game(seed=3)
    rng = np.random.default_rng(29)
    for _ in range(493):
      game.step(int(rng.choice(game.legal_actions())))

    replay = judge.replay(**judge.record(game))
    for viewer in range(junqi.SEATS):
      absolute = judge.observe_for(game, viewer, history_limit=0)
      self.assertEqual(absolute["cells"][28, 1], 0)
      if viewer == 1:
        self.assertEqual(absolute["piece_support"][28], 1 << junqi.Kind.FLAG)
      self.assertEqual(absolute["cells"][28, 3], -1)
      canonical = judge.observe_for(game, viewer, history_limit=0, canonical=True)
      rotated = junqi.board()["rotations"][-viewer, 28]
      self.assertEqual(canonical["piece_support"][rotated], absolute["piece_support"][28])
      compare_observations(self, absolute, judge.observe_for(replay, viewer, history_limit=0))
    self.assertEqual(judge.snapshot(game)["revealed_flags"][0], -1)
    self.assertEqual(game.status(), replay.status())

  def test_action_diagnostics_and_coordinate_conventions(self):
    for first in range(junqi.SEATS):
      game = junqi.Game(seed=71, first=first)
      before = game.observe(history_limit=0)
      cells = before["cells"]
      own = np.flatnonzero(cells[:, 1] == first)
      other = np.flatnonzero((cells[:, 1] >= 0) & (cells[:, 1] != first))[0]
      empty = np.flatnonzero(cells[:, 1] < 0)[0]
      mine = next(cell for cell in own if cells[cell, 2] == junqi.Kind.MINE)
      legal = int(game.legal_actions()[0])
      examples = (
        (legal, "OK"),
        (-2, "ACTION_OUT_OF_RANGE"),
        (junqi.CELLS**2, "ACTION_OUT_OF_RANGE"),
        (int(own[0]) * junqi.CELLS + int(own[0]), "SAME_SQUARE"),
        (junqi.action_id(int(empty), int(own[0])), "EMPTY_SOURCE"),
        (junqi.action_id(int(other), int(empty)), "NOT_YOUR_TURN"),
        (junqi.action_id(int(mine), int(empty)), "IMMOBILE_PIECE"),
      )
      for action, code in examples:
        with self.subTest(first=first, action=action):
          result = game.check_action(action)
          self.assertEqual(result["code"], code)
          self.assertEqual(result["legal"], code == "OK")
          if 0 <= action < junqi.CELLS**2:
            source, target = divmod(action, junqi.CELLS)
            rotations = junqi.board()["rotations"][-first]
            canonical = int(rotations[source]) * junqi.CELLS + int(rotations[target])
          else:
            canonical = action
          rotated = game.check_action(canonical, canonical=True)
          self.assertEqual(rotated["code"], code)
          self.assertEqual(rotated["action"], canonical)
          expected_cells = (
            divmod(canonical, junqi.CELLS) if 0 <= canonical < junqi.CELLS**2 else (-1, -1)
          )
          self.assertEqual((rotated["src"], rotated["dst"]), expected_cells)
          if code != "OK":
            with self.assertRaisesRegex(ValueError, code):
              game.step(canonical, canonical=True)
      compare_observations(self, game.observe(history_limit=0), before)
      for invalid in (True, 1.5):
        with self.assertRaises(TypeError):
          game.check_action(invalid)

  def test_batch_diagnostics_are_readonly_and_transactional(self):
    batch = junqi.Batch(4, seed=17)
    before = batch.observe(history_limit=0)
    statuses = batch.status()
    ids, offsets = batch.legal_actions(canonical=True)
    valid = ids[offsets[:-1]]
    self.assertTrue(all(item["legal"] for item in batch.check_actions(valid, canonical=True)))
    invalid = valid.copy()
    invalid[-1] = junqi.NO_ACTION
    result = batch.check_actions(invalid, canonical=True)
    self.assertEqual([item["environment"] for item in result], list(range(4)))
    self.assertEqual(result[-1]["code"], "ACTION_OUT_OF_RANGE")
    self.assertTrue(all(item["legal"] for item in result[:-1]))
    with self.assertRaisesRegex(ValueError, "environment 3: ACTION_OUT_OF_RANGE"):
      batch.step(invalid, canonical=True)
    compare_observations(self, batch.observe(history_limit=0), before)
    self.assertEqual(batch.status(), statuses)
    with self.assertRaises(ValueError):
      batch.check_actions(valid[:-1])
    with self.assertRaises(ValueError):
      batch.check_actions(valid.reshape(2, 2))
    with self.assertRaises(TypeError):
      batch.check_actions(valid.astype(np.float32))

  def test_observations_and_legal_actions(self):
    game = junqi.Game(seed=17, first=2)
    observation = game.observe(history_limit=3)
    self.assertEqual(observation["cells"].shape, (junqi.CELLS, 8))
    self.assertEqual(observation["history"].shape, (3, 10))
    self.assertEqual(observation["global"].shape, (12,))
    self.assertEqual(observation["piece_support"].shape, (junqi.CELLS,))
    self.assertEqual(observation["capture_counts"].shape, (junqi.CELLS,))
    self.assertEqual(observation["cells"].dtype, np.int16)
    self.assertEqual(observation["history"].dtype, np.int16)
    self.assertEqual(observation["global"].dtype, np.int32)
    self.assertEqual(observation["piece_support"].dtype, np.uint16)
    self.assertEqual(observation["capture_counts"].dtype, np.uint8)
    self.assertFalse(observation["capture_counts"].any())
    self.assertTrue(np.all(observation["history"] == -1))
    self.assertEqual(observation["global"][0], 2)
    self.assertEqual(np.count_nonzero(observation["cells"][:, 2] >= 0), junqi.LAYOUT_SIZE)
    own = observation["cells"][:, 2] >= 0
    np.testing.assert_array_equal(
      observation["piece_support"][own], 1 << observation["cells"][own, 2]
    )
    np.testing.assert_array_equal(
      observation["piece_support"] == 0, observation["cells"][:, 1] == -1
    )
    self.assertEqual(game.observe(history_limit=0)["history"].shape, (0, 10))
    with self.assertRaises(ValueError):
      game.observe(history_limit=junqi.MAX_HISTORY + 1)

    ids = game.legal_actions()
    self.assertEqual(ids.dtype, np.int32)
    self.assertTrue(np.all(np.diff(ids) > 0))
    self.assertEqual(game.legal_mask().dtype, np.bool_)
    np.testing.assert_array_equal(np.flatnonzero(game.legal_mask()), ids)
    self.assertFalse(hasattr(game, "state"))
    self.assertFalse(hasattr(game, "layouts"))
    self.assertFalse(hasattr(game, "snapshot"))
    self.assertFalse(hasattr(game, "observe_for"))
    self.assertFalse(hasattr(junqi, "snapshot"))
    self.assertFalse(hasattr(junqi, "record"))

  def test_capture_counts_keep_credit_older_than_the_observed_history(self):
    layouts = judge.random_layouts(3)
    game = judge.game_from_layouts(layouts)
    batch = junqi.Batch(1)
    judge.reset_layouts(batch, [layouts])
    rng = np.random.default_rng(29)
    expected = np.zeros(junqi.CELLS, dtype=np.uint8)
    last_capture = np.zeros(junqi.CELLS, dtype=np.int32)
    for ply in range(1, 494):
      action = int(rng.choice(game.legal_actions()))
      game.step(action)
      batch.step([action])
      view = game.observe(history_limit=1)
      _, src, dst, outcome = view["history"][0, :4]
      if outcome == 0:  # Quiet
        expected[dst] = expected[src]
        last_capture[dst] = last_capture[src]
      elif outcome == 1:  # Attacker wins
        expected[dst] = expected[src] + 1
        last_capture[dst] = ply
      elif outcome == 2:  # Defender wins
        expected[dst] += 1
        last_capture[dst] = ply
      expected[view["cells"][:, 1] < 0] = 0
      if np.any((expected > 0) & (ply - last_capture >= 64)):
        break
    else:
      self.fail("no surviving capture predates the observed history")

    replay = judge.replay(**judge.record(game))
    np.testing.assert_array_equal(judge.snapshot(replay)["capture_counts"], expected)
    for viewer, rotation in enumerate(junqi.board()["rotations"][(-np.arange(junqi.SEATS)) % 4]):
      absolute = judge.observe_for(game, viewer, history_limit=64)
      canonical = judge.observe_for(game, viewer, history_limit=64, canonical=True)
      np.testing.assert_array_equal(absolute["capture_counts"], expected)
      np.testing.assert_array_equal(canonical["capture_counts"][rotation], expected)
    counts = batch.observe(history_limit=64)["capture_counts"]
    self.assertEqual(counts.dtype, np.uint8)
    np.testing.assert_array_equal(counts, expected[None])
    np.testing.assert_array_equal(judge.fork(batch, [0]).observe()["capture_counts"], counts)
    np.testing.assert_array_equal(judge.snapshot_at(batch, 0)["capture_counts"], expected)
    batch.reset(seed=3)
    self.assertFalse(batch.observe()["capture_counts"].any())

  def test_absolute_and_canonical_paths_match(self):
    game = junqi.Game(seed=92, first=3)
    absolute = junqi.Game(seed=92, first=3)
    for _ in range(12):
      view = game.observe(canonical=True)
      self.assertEqual(view["global"][0], 0)
      self.assertEqual(view["global"][1], 0)
      ids = game.legal_actions(canonical=True)
      np.testing.assert_array_equal(np.flatnonzero(game.legal_mask(canonical=True)), ids)
      action = int(ids[0])
      absolute_action = junqi.transform_action(action, game.turn)
      self.assertIn(absolute_action, absolute.legal_actions())
      self.assertEqual(junqi.action_id(*junqi.decode_action(absolute_action)), absolute_action)
      game.step(action, canonical=True)
      absolute.step(absolute_action)
      compare_observations(self, game.observe(), absolute.observe())

  def test_four_dark_public_enums_roundtrip(self):
    import pickle
    from enum import IntEnum

    for enum, count in ((junqi.Kind, 12), (junqi.Terrain, 4), (junqi.Outcome, 4)):
      self.assertTrue(issubclass(enum, IntEnum))
      self.assertEqual(enum.__module__, "junqi")
      self.assertEqual(list(enum), list(range(count)))
      for member in enum:
        self.assertIs(pickle.loads(pickle.dumps(member)), member)

  def test_adjacency_matches_all_road_and_rail_edges(self):
    topology = junqi.board()
    expected = np.zeros((junqi.CELLS, junqi.CELLS), dtype=bool)
    for key in ("road_edges", "rail_edges"):
      first, second = topology[key].T
      expected[first, second] = expected[second, first] = True
    np.testing.assert_array_equal(junqi.board_adjacency(), expected)

  def test_board_and_deployment(self):
    board = junqi.board()
    self.assertEqual(board["deployment_cells"].shape, (4, 25))
    self.assertEqual(board["coordinates"].shape, (junqi.CELLS, 2))
    for quarter_turn in range(4):
      np.testing.assert_array_equal(
        np.sort(board["rotations"][quarter_turn]), np.arange(junqi.CELLS)
      )
    for graph in ("road_edges", "rail_edges"):
      edges = board[graph]
      self.assertEqual(edges.shape[1], 2)
      self.assertTrue(np.all(edges[:, 0] < edges[:, 1]))
      self.assertTrue(np.all(edges < junqi.CELLS))
    layouts = judge.random_layouts(123)
    self.assertEqual(layouts.dtype, np.uint8)
    self.assertEqual(layouts.shape, (4, 25))
    for seat, layout in enumerate(layouts):
      for index, kind in enumerate(layout):
        self.assertTrue(junqi.deployment_mask(seat, layout[:index]) & (1 << int(kind)))
      self.assertEqual(junqi.deployment_mask(seat, layout), 0)
    game = judge.game_from_layouts(layouts, first=2)
    record = judge.record(game)
    np.testing.assert_array_equal(record["layouts"], layouts)
    self.assertEqual(record["ruleset"], junqi.RULESET)
    with self.assertRaises(ValueError):
      judge.replay(**{**record, "ruleset": "unknown"})
    with self.assertRaises(TypeError):
      judge.game_from_layouts(layouts.astype(np.float32))

  def test_hidden_information_isolation(self):
    layouts = judge.random_layouts(123)
    other_layouts = judge.random_layouts(456)
    other_layouts[0] = layouts[0]
    game = judge.game_from_layouts(layouts)
    other = judge.game_from_layouts(other_layouts)
    self.assertFalse(np.array_equal(judge.snapshot(game)["board"], judge.snapshot(other)["board"]))
    compare_observations(self, game.observe(), other.observe())
    self.assertEqual(game.status(), other.status())
    np.testing.assert_array_equal(game.legal_actions(), other.legal_actions())
    for action in (0, 129**2, int(game.legal_actions()[0])):
      self.assertEqual(game.check_action(action), other.check_action(action))

  def test_transaction_and_independent_branches(self):
    batch = junqi.Batch(2, seed=27)
    ids, offsets = batch.legal_actions()
    self.assertEqual(ids.dtype, np.int32)
    self.assertEqual(offsets.dtype, np.int64)
    self.assertEqual(offsets.shape, (3,))
    self.assertEqual(offsets[0], 0)
    self.assertEqual(offsets[-1], len(ids))
    for index, dense in enumerate(batch.legal_mask()):
      np.testing.assert_array_equal(np.flatnonzero(dense), ids[offsets[index] : offsets[index + 1]])
    before = batch.observe()
    valid = ids[offsets[:-1]]
    invalid = valid.copy()
    invalid[-1] = junqi.NO_ACTION
    with self.assertRaises(ValueError):
      batch.step(invalid)
    compare_observations(self, batch.observe(), before)
    with self.assertRaises(ValueError):
      batch.step(valid[:1])
    with self.assertRaises(ValueError):
      batch.step(valid.reshape(2, 1))
    with self.assertRaises(TypeError):
      batch.step(valid.astype(np.float32))
    compare_observations(self, batch.observe(), before)
    misaligned = np.ndarray(
      valid.shape, dtype=valid.dtype, buffer=bytearray(valid.nbytes + 1), offset=1
    )
    misaligned[:] = valid
    self.assertFalse(misaligned.flags.aligned)
    batch.step(misaligned)
    after = batch.observe()
    np.testing.assert_array_equal(after["global"][:, 2], [1, 1])
    np.testing.assert_array_equal(before["global"][:, 2], [0, 0])

    branch = judge.fork(batch, [1, 1])
    self.assertEqual(len(branch), 2)
    for key, array in branch.observe().items():
      np.testing.assert_array_equal(array, after[key][[1, 1]])
    branch_ids, offsets = branch.legal_actions()
    branch.step([branch_ids[0], branch_ids[offsets[2] - 1]])
    compare_observations(self, batch.observe(), after)
    self.assertNotEqual(
      judge.record_at(branch, 0)["actions"][-1], judge.record_at(branch, 1)["actions"][-1]
    )
    self.assertEqual(len(judge.record_at(batch, 1)["actions"]), 1)
    batch.reset_at(1, seed=99, first=3)
    np.testing.assert_array_equal(batch.observe()["global"][:, 2], [1, 0])
    compare_observations(
      self,
      {key: array[1] for key, array in batch.observe().items()},
      junqi.Game(99, first=3).observe(),
    )

  def test_batch_finishes_and_replays(self):
    batch = junqi.Batch(4)
    layouts = [judge.random_layouts(seed) for seed in (1, 2, 3, 4)]
    judge.reset_layouts(batch, layouts)
    rng = np.random.default_rng(400)
    for _ in range(8_000):
      obs = batch.observe(history_limit=2, canonical=True)
      if obs["global"][:, 4].all():
        break
      ids, offsets = batch.legal_actions(canonical=True)
      actions = np.full(len(batch), junqi.NO_ACTION, dtype=np.int32)
      for index, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        if begin != end:
          actions[index] = rng.choice(ids[begin:end])
      batch.step(actions, canonical=True)
    else:
      self.fail("four random games did not finish within 8,000 steps")

    final = batch.observe(history_limit=2)
    statuses = batch.status()
    self.assertTrue(np.all(final["global"][:, 1] == -1))
    self.assertFalse(batch.legal_mask().any())
    for index in range(len(batch)):
      replay = judge.replay(**judge.record_at(batch, index))
      self.assertTrue(replay.done)
      self.assertEqual(replay.turn, -1)
      self.assertEqual(replay.status(), statuses[index])
      self.assertIn(statuses[index]["terminal_reason"], ("TEAM_ELIMINATED", "NO_COLLISION_LIMIT"))
      self.assertEqual(replay.check_action(0)["code"], "GAME_FINISHED")
      snapshot = judge.snapshot_at(batch, index)
      for key, value in statuses[index].items():
        self.assertEqual(snapshot[key], value)
      compare_observations(
        self,
        replay.observe(history_limit=2),
        {key: array[index] for key, array in final.items()},
      )
    self.assertTrue(
      all(item["legal"] for item in batch.check_actions([junqi.NO_ACTION] * len(batch)))
    )
    self.assertTrue(
      all(item["code"] == "GAME_FINISHED" for item in batch.check_actions([0] * len(batch)))
    )
    branches = judge.fork(batch, [1, 1])
    self.assertEqual(branches.status(), [statuses[1], statuses[1]])
    batch.step([junqi.NO_ACTION] * len(batch))
    self.assertEqual(batch.status(), statuses)
    compare_observations(self, batch.observe(history_limit=2), final)
    batch.reset(seed=8)
    self.assertTrue(np.all(batch.observe()["global"][:, 4] == 0))
    self.assertTrue(all(item["terminal_reason"] == "NONE" for item in batch.status()))
    self.assertTrue(all(item["elimination_reasons"] == ["NONE"] * 4 for item in batch.status()))
    branches.reset_at(0, seed=8)
    self.assertEqual(branches.status()[0]["terminal_reason"], "NONE")
    self.assertEqual(branches.status()[1], statuses[1])


if __name__ == "__main__":
  unittest.main()


class CudaDirectionTests(unittest.TestCase):
  """设备裁判的方向参数在上传前就该把取值问题挡掉，不依赖有没有 CUDA。"""

  def test_rejects_directions_outside_the_two_rotations(self):
    for value in (0, 2, -2, 1.0, [1, 0]):
      with self.assertRaises(ValueError):
        judge._batch_direction(value, False)

  def test_two_dark_keeps_its_single_rotation(self):
    self.assertIsNone(judge._batch_direction(1, True))
    with self.assertRaises(ValueError):
      judge._batch_direction(-1, True)

  def test_clockwise_stays_on_the_original_entry_point(self):
    self.assertIsNone(judge._batch_direction(1, False))
    self.assertIsNone(judge._batch_direction([1, 1], False))

  def test_counterclockwise_becomes_a_signed_byte_array(self):
    mixed = judge._batch_direction([1, -1], False)
    self.assertEqual(mixed.dtype, np.int8)
    self.assertEqual(mixed.tolist(), [1, -1])
