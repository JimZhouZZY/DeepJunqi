"""局面库：从裁判生成的合成对局建，不用真人复盘。"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

from junqi import PASS_ACTION, judge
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
