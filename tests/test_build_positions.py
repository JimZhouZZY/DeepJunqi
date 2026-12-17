"""局面库：从裁判生成的合成对局建，不用真人复盘。"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

from junqi import PASS_ACTION, RESIGN_ACTION, judge
from utils import build_positions

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_import_replays import encode_jgs  # noqa: E402


def playout(seed, *, plies=320, direction=-1):
  """造一局够长的合成对局，席位轮转与真人复盘一致。"""
  game = judge.game_from_layouts(
    judge.random_layouts(seed), first=seed % 4, direction=direction, allow_pass=True
  )
  rng = np.random.default_rng(seed)
  for _ in range(plies):
    if game.done:
      break
    actions = game.legal_actions()
    game.step(int(actions[rng.integers(len(actions))]))
  return game


def write_archive(folder, seeds):
  folder.mkdir(parents=True, exist_ok=True)
  names = []
  for seed in seeds:
    name = f"game-{seed}"
    (folder / f"{name}.jgs").write_bytes(encode_jgs(playout(seed)))
    names.append(name)
  return names


class CleanPrefixTests(unittest.TestCase):
  def test_cut_falls_on_the_first_skip(self):
    self.assertEqual(build_positions.clean_prefix_length([5, 7, PASS_ACTION, 9]), 2)

  def test_a_game_without_skips_keeps_every_ply(self):
    self.assertEqual(build_positions.clean_prefix_length([5, 7, 9]), 3)

  def test_a_leading_skip_leaves_nothing(self):
    self.assertEqual(build_positions.clean_prefix_length([PASS_ACTION, 7]), 0)

  def test_a_resignation_cuts_the_prefix_too(self):
    """认输编的是绝对席位，换到行动席视角没有对应的着法。"""
    self.assertEqual(build_positions.clean_prefix_length([5, RESIGN_ACTION, 9]), 1)
    self.assertEqual(build_positions.clean_prefix_length([5, RESIGN_ACTION + 3, 9]), 1)


class SamplePlyTests(unittest.TestCase):
  def test_the_window_is_clipped_by_the_clean_prefix(self):
    rng = np.random.default_rng(0)
    for _ in range(20):
      ply = build_positions.sample_ply(rng, 120, 100, 250)
      self.assertTrue(100 <= ply < 120)

  def test_a_game_shorter_than_the_window_yields_nothing(self):
    self.assertIsNone(build_positions.sample_ply(np.random.default_rng(0), 80, 100, 250))


class BuildTests(unittest.TestCase):
  def setUp(self):
    import tempfile

    self.temporary = tempfile.TemporaryDirectory()
    self.root = Path(self.temporary.name)
    self.addCleanup(self.temporary.cleanup)
    self.names = write_archive(self.root / "jgs", range(6))
    (self.root / "index.json").write_text(
      json.dumps({"splits": {"train": self.names}}), encoding="utf-8"
    )

  def build(self, **overrides):
    options = {"low": 40, "high": 120, "seed": 3, "wanted": 0, **overrides}
    paths = build_positions.replay_paths(self.root / "jgs", self.root / "index.json", "train")
    return build_positions.collect_positions(paths, **options)

  def test_every_stored_prefix_replays_to_a_live_position(self):
    rows, _ = self.build()
    self.assertTrue(rows)
    for row in rows:
      record = {
        "layouts": row["layouts"],
        "first": row["first"],
        "direction": row["direction"],
        "actions": row["prefix"].tolist(),
        "allow_pass": True,
      }
      game = build_positions.replay_prefix(record, row["plies"])
      self.assertFalse(game.done)
      self.assertEqual(game.ply, row["plies"])

  def test_the_sampled_ply_stays_inside_the_window(self):
    rows, _ = self.build(low=40, high=90)
    for row in rows:
      self.assertTrue(40 <= row["plies"] < 90)

  def test_one_position_per_archive(self):
    rows, skipped = self.build()
    self.assertLessEqual(len(rows) + sum(skipped.values()), len(self.names))

  def test_packing_pads_prefixes_and_keeps_their_lengths(self):
    rows, _ = self.build()
    packed = build_positions.pack(rows)
    self.assertEqual(packed["layouts"].shape[1:], (4, 25))
    self.assertEqual(len(packed["plies"]), len(rows))
    for index, row in enumerate(rows):
      stored = packed["prefix"][index]
      self.assertEqual(stored[: row["plies"]].tolist(), row["prefix"].tolist())
      self.assertTrue((stored[row["plies"] :] == -1).all())

  def test_wanted_stops_the_scan_early(self):
    rows, _ = self.build(wanted=2)
    self.assertEqual(len(rows), 2)

  def test_the_library_reproduces_the_position_the_replay_reached(self):
    """存下来的布阵加前缀，要和原档重放到同一手的局面逐字段相同。"""
    paths = build_positions.replay_paths(self.root / "jgs", self.root / "index.json", "train")
    rows, _ = self.build()
    self.assertTrue(rows)
    originals = {}
    for path in paths:
      record = build_positions.scenario_record(
        build_positions.decode_jgs(path.read_bytes()), path.stem
      )
      originals[tuple(np.asarray(record["layouts"], dtype=np.uint8).ravel().tolist())] = record

    for row in rows:
      record = originals[tuple(row["layouts"].ravel().tolist())]
      expected = build_positions.replay_prefix(record, row["plies"])
      rebuilt = build_positions.replay_prefix(
        {
          "layouts": row["layouts"],
          "first": row["first"],
          "direction": row["direction"],
          "actions": row["prefix"].tolist(),
          "allow_pass": True,
        },
        row["plies"],
      )
      self.assertEqual(rebuilt.turn, expected.turn)
      self.assertEqual(rebuilt.ply, expected.ply)
      left, right = rebuilt.observe(history_limit=8), expected.observe(history_limit=8)
      for key in ("cells", "global", "piece_support", "capture_counts"):
        np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]))


class TrainerIntegrationTests(unittest.TestCase):
  """训练侧只验纯逻辑；设备采样器的那一段在有 CUDA 的机器上核对。"""

  def setUp(self):
    import tempfile

    from junqi import move_train

    self.move_train = move_train
    self.temporary = tempfile.TemporaryDirectory()
    self.addCleanup(self.temporary.cleanup)
    root = Path(self.temporary.name)
    self.names = write_archive(root / "jgs", range(4))
    paths = build_positions.replay_paths(root / "jgs", None, None)
    rows, _ = build_positions.collect_positions(paths, low=40, high=120, seed=1, wanted=0)
    self.assertTrue(rows)
    self.path = root / "midgame.npz"
    np.savez_compressed(self.path, **build_positions.pack(rows))
    self.library = move_train.MidgameLibrary(self.path)

  def config(self, **overrides):
    settings = {"replay_start_library": str(self.path), "replay_start_fraction": 0.25, **overrides}
    return self.move_train.Config(**settings)

  def test_the_library_round_trips_through_the_npz(self):
    self.assertEqual(len(self.library), len(self.library.plies))
    self.assertTrue((self.library.plies > 0).all())
    self.assertEqual(self.library.layouts.shape[1:], (4, 25))

  def test_draws_stay_inside_the_library(self):
    picks = self.library.draw(np.random.default_rng(0), 50)
    self.assertEqual(len(picks), 50)
    self.assertTrue((picks >= 0).all() and (picks < len(self.library)).all())

  def test_the_knob_is_off_without_a_path_or_a_fraction(self):
    self.assertIsNone(self.move_train.load_midgame_library(self.config(replay_start_fraction=0.0)))
    self.assertIsNone(
      self.move_train.load_midgame_library(
        self.move_train.Config(replay_start_library="", replay_start_fraction=0.25)
      )
    )

  def test_an_out_of_range_fraction_is_refused(self):
    with self.assertRaises(ValueError):
      self.move_train.load_midgame_library(self.config(replay_start_fraction=1.5))

  def test_only_the_chosen_rows_take_a_midgame_opening(self):
    envs = 8
    layouts = np.zeros((envs, 4, 25), dtype=np.uint8)
    first = np.arange(envs) % 4
    rows = np.array([1, 5])
    picks = np.array([0, min(1, len(self.library) - 1)])
    direction = self.move_train.midgame_openings(self.library, rows, picks, layouts, first)

    self.assertEqual(direction.tolist().count(-1), (self.library.direction[picks] == -1).sum())
    for row in range(envs):
      if row in rows:
        continue
      self.assertTrue((layouts[row] == 0).all())
      self.assertEqual(first[row], row % 4)
      self.assertEqual(direction[row], 1)
    for row, pick in zip(rows, picks, strict=True):
      np.testing.assert_array_equal(layouts[row], self.library.layouts[pick])
      self.assertEqual(first[row], self.library.first[pick])

  def test_the_cpu_sampler_refuses_replay_starts(self):
    with self.assertRaises(ValueError):
      self.move_train.collect(None, self.config(), np.random.default_rng(0), "cpu")


class CanonicalPrefixTests(BuildTests):
  """设备采样器只认行动席视角的着法，所以这一列必须和绝对那一列走到同一个局面。"""

  def test_the_canonical_column_walks_the_same_line(self):
    rows, _ = self.build()
    self.assertTrue(rows)
    for row in rows:
      options = {
        "layouts": row["layouts"],
        "first": row["first"],
        "direction": row["direction"],
        "allow_pass": True,
      }
      absolute = build_positions.replay_prefix({**options, "actions": row["prefix"]}, row["plies"])
      walked = judge.replay(**options, actions=[])
      for move in row["canonical"]:
        walked.step(int(move), canonical=True)
      self.assertEqual(walked.turn, absolute.turn)
      self.assertEqual(walked.ply, absolute.ply)
      left, right = walked.observe(history_limit=8), absolute.observe(history_limit=8)
      for key in ("cells", "global", "piece_support"):
        np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]))

  def test_both_columns_are_packed_to_the_same_width(self):
    packed = build_positions.pack(self.build()[0])
    self.assertEqual(packed["canonical"].shape, packed["prefix"].shape)
    for index, plies in enumerate(packed["plies"]):
      self.assertTrue((packed["canonical"][index, plies:] == -1).all())
