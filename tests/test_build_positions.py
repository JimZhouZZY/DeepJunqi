"""局面库：从裁判生成的合成对局建，不用真人复盘。"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from junqi import PASS_ACTION, RESIGN_ACTION, RULESET, judge
from junqi.agent import four_dark_policy_inputs
from tests.test_import_replays import encode_jgs, scripted_game
from utils import build_positions
from utils.import_replays import read_record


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


class BuildTests(unittest.TestCase):
  low, high = 40, 120

  def setUp(self):
    self.temporary = tempfile.TemporaryDirectory()
    self.root = Path(self.temporary.name)
    self.addCleanup(self.temporary.cleanup)
    self.names = write_archive(self.root / "jgs", range(6))
    (self.root / "index.json").write_text(
      json.dumps({"splits": {"train": self.names}}), encoding="utf-8"
    )
    self.rows, self.skipped = self.build()
    self.assertTrue(self.rows)

  def build(self, **overrides):
    options = {"low": self.low, "high": self.high, "seed": 3, "wanted": 0, **overrides}
    paths = build_positions.replay_paths(self.root / "jgs", self.root / "index.json", "train")
    return build_positions.collect_games(paths, **options)

  def options(self, row):
    return {
      "layouts": row["layouts"],
      "first": row["first"],
      "direction": row["direction"],
      "allow_pass": True,
    }


class GameRowTests(BuildTests):
  def test_rejects_inconsistent_result_even_after_the_cut(self):
    # 只取前四手，仍需核验切点后的终局声明。
    path = self.root / "invalid.jgs"
    path.write_bytes(encode_jgs(scripted_game(plies=8), end=4))
    rows, skipped = build_positions.collect_games([path], low=1, high=4, seed=0, wanted=0)
    self.assertEqual(rows, [])
    self.assertEqual(skipped["illegal"], 1)

  def test_every_game_keeps_a_usable_cut_range(self):
    for row in self.rows:
      self.assertTrue(self.low < row["limit"] <= self.high)
      self.assertEqual(len(row["prefix"]), row["limit"])
      self.assertEqual(len(row["canonical"]), row["limit"])

  def test_actions_stop_at_the_upper_bound(self):
    """切点取不到上界之后，那一段存了也用不上。"""
    for row in self.build(high=60)[0]:
      self.assertLessEqual(row["limit"], 60)

  def test_a_game_shorter_than_the_lower_bound_is_dropped(self):
    rows, skipped = self.build(low=10**6, high=10**6 + 1)
    self.assertEqual(rows, [])
    self.assertEqual(skipped["no_window"], len(self.names))

  def test_one_row_per_archive_at_most(self):
    self.assertLessEqual(len(self.rows) + sum(self.skipped.values()), len(self.names))

  def test_wanted_stops_the_scan_early(self):
    self.assertEqual(len(self.build(wanted=2)[0]), 2)


class PackTests(BuildTests):
  def test_packing_pads_both_columns_and_keeps_the_window(self):
    packed = build_positions.pack(self.rows, low=self.low, high=self.high)
    self.assertEqual(packed["layouts"].shape[1:], (4, 25))
    self.assertEqual(packed["canonical"].shape, packed["prefix"].shape)
    self.assertEqual(packed["window"].tolist(), [self.low, self.high])
    for index, row in enumerate(self.rows):
      for name in ("prefix", "canonical"):
        stored = packed[name][index]
        self.assertEqual(stored[: row["limit"]].tolist(), row[name].tolist())
        self.assertTrue((stored[row["limit"] :] == -1).all())


class PrefixTests(BuildTests):
  def test_the_stored_prefix_reproduces_the_recorded_position(self):
    """布阵加前缀走到任一手，要和原档走到同一手的局面逐字段相同。"""
    paths = build_positions.replay_paths(self.root / "jgs", self.root / "index.json", "train")
    originals = {}
    for path in paths:
      record = read_record(path)
      originals[tuple(np.asarray(record["layouts"], dtype=np.uint8).ravel().tolist())] = record

    for row in self.rows:
      record = originals[tuple(row["layouts"].ravel().tolist())]
      for plies in (self.low, row["limit"] // 2, row["limit"]):
        expected = judge.replay(**{**record, "actions": record["actions"][:plies]})
        rebuilt = judge.replay(**self.options(row), actions=row["prefix"][:plies].tolist())
        self.assertEqual(rebuilt.turn, expected.turn)
        self.assertEqual(rebuilt.ply, expected.ply)
        left = rebuilt.observe(history_limit=8)
        right = expected.observe(history_limit=8)
        for key in ("cells", "global", "piece_support"):
          np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]))

  def test_the_canonical_column_walks_the_same_line(self):
    """设备采样器只认行动席视角的着法，这一列必须走到同一个局面。"""
    for row in self.rows:
      for plies in (self.low, row["limit"]):
        absolute = judge.replay(**self.options(row), actions=row["prefix"][:plies].tolist())
        walked = judge.replay(**self.options(row), actions=[])
        for move in row["canonical"][:plies]:
          walked.step(int(move), canonical=True)
        self.assertEqual(walked.turn, absolute.turn)
        self.assertEqual(walked.ply, absolute.ply)
        left, right = walked.observe(history_limit=8), absolute.observe(history_limit=8)
        for key in ("cells", "global", "piece_support"):
          np.testing.assert_array_equal(np.asarray(left[key]), np.asarray(right[key]))


class TrainerIntegrationTests(BuildTests):
  """训练侧只验纯逻辑；设备采样器的那一段在有 CUDA 的机器上核对。"""

  def setUp(self):
    from junqi import move_train

    super().setUp()
    self.move_train = move_train
    self.path = self.root / "midgame.npz"
    np.savez_compressed(self.path, **build_positions.pack(self.rows, low=self.low, high=self.high))
    self.library = move_train.MidgameLibrary(self.path)

  def config(self, **overrides):
    settings = {"replay_start_library": str(self.path), "replay_start_fraction": 0.25, **overrides}
    return self.move_train.Config(**settings)

  def test_the_library_round_trips_through_the_npz(self):
    self.assertEqual(len(self.library), len(self.rows))
    self.assertEqual((self.library.low, self.library.high), (self.low, self.high))
    self.assertEqual(self.library.cut_points(), sum(row["limit"] - self.low for row in self.rows))

  def test_a_library_whose_games_have_no_cut_point_is_refused(self):
    packed = build_positions.pack(self.rows, low=self.low, high=self.high)
    packed["window"] = np.array([10**6, 10**6 + 1], dtype=np.int32)
    broken = self.root / "broken.npz"
    np.savez_compressed(broken, **packed)
    with self.assertRaises(ValueError):
      self.move_train.MidgameLibrary(broken)

  def test_draws_land_inside_each_game_s_own_range(self):
    picks, cuts = self.library.draw(np.random.default_rng(0), 400)
    self.assertEqual(len(picks), 400)
    self.assertTrue((picks >= 0).all() and (picks < len(self.library)).all())
    self.assertTrue((cuts >= self.low).all())
    self.assertTrue((cuts < self.library.limit[picks]).all())

  def test_draws_reach_well_past_one_cut_per_game(self):
    """按局存的意义就在这里：同一局要能给出许多不同的起手。"""
    picks, cuts = self.library.draw(np.random.default_rng(1), 2000)
    distinct = len(set(zip(picks.tolist(), cuts.tolist(), strict=True)))
    self.assertGreater(distinct, 4 * len(self.library))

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

  def test_training_matches_inference_after_takeover(self):
    # 在同一批次混入顺时针开局，重复抽取逆时针棋谱，检验不同切点和库的复用。
    library = self.library
    library.direction[0] = 1
    picks = np.array([1, 0, 1, 1])
    rows = np.array([4, 1, 3, 0])
    cuts = np.array([self.low, 1, self.low - 1, 0])
    first = np.arange(5) % 4
    layouts = np.stack([judge.random_layouts(i) for i in range(5)])
    originals = library.canonical.copy()
    prefixes = self.move_train.midgame_openings(library, rows, picks, layouts, first)
    np.testing.assert_array_equal(library.canonical, originals)
    np.testing.assert_array_equal(layouts[2], judge.random_layouts(2))
    self.assertEqual(first[2], 2)
    np.testing.assert_array_equal(prefixes[1], originals[0])

    for row, pick, prefix, cut in zip(rows, picks, prefixes, cuts, strict=True):
      original = judge.game_from_layouts(
        library.layouts[pick],
        first=int(library.first[pick]),
        direction=int(library.direction[pick]),
        allow_pass=True,
      )
      training = judge.game_from_layouts(layouts[row], first=int(first[row]), allow_pass=True)
      for action, move in zip(library.prefix[pick, :cut], prefix[:cut], strict=True):
        original.step(int(action))
        training.step(int(move), canonical=True)

      # 接管后按相同的模型动作继续走，逐手核对所有观测、合法动作和队伍。
      for step in range(8):
        expected, actions, physical = four_dark_policy_inputs(original, 32)
        actual = training.observe(history_limit=32, canonical=True)
        for name, value in expected.items():
          np.testing.assert_array_equal(actual[name], value, err_msg=name)
        np.testing.assert_array_equal(training.legal_actions(canonical=True), actions)
        self.assertEqual(training.turn % 2, original.turn % 2)
        choice = -1 if step == 0 else 0
        original.step(int(physical[choice]), canonical=True)
        training.step(int(actions[choice]), canonical=True)

  def test_partial_replay_advances_only_active_games(self):
    # 用 CPU 张量走实际的批次重排和回填逻辑，只替代底层 CUDA 步进入口。
    batch = judge.CudaBatch.__new__(judge.CudaBatch)
    batch.ruleset, batch.device, batch.size = RULESET, torch.device("cpu"), 6
    batch.games = torch.zeros(6, dtype=torch.int32)
    batch._stream_pointer = lambda: 0

    def advance(games, actions):
      self.assertTrue(actions.is_contiguous())
      self.assertTrue((actions >= 0).all())
      games[: len(actions), 0] += actions

    batch._advance = advance
    batch.replay_at([4, 2, 0, 3], [[1, -1], [2, 3], [4, 5], [-1, -1]], [1, 2, 2, 0])
    self.assertEqual(batch.games.tolist(), [9, 0, 5, 0, 1, 0])
    with self.assertRaises(ValueError):
      batch.replay_at([0, 0], [[1], [2]], [1, 1])
    with self.assertRaises(ValueError):
      batch.replay_at([0], [[1]], [2])

  def test_the_cpu_sampler_refuses_replay_starts(self):
    with self.assertRaises(ValueError):
      self.move_train.collect(None, self.config(), np.random.default_rng(0), "cpu")

  def test_the_absolute_column_is_only_read_when_asked_for(self):
    """每个 rank 一份要三十多兆，训练这条路不该碰它。"""
    library = self.move_train.MidgameLibrary(self.path)
    self.assertNotIn("prefix", vars(library))
    library.draw(np.random.default_rng(0), 16)
    self.assertNotIn("prefix", vars(library))
    np.testing.assert_array_equal(
      library.prefix[0][: self.rows[0]["limit"]], self.rows[0]["prefix"]
    )
