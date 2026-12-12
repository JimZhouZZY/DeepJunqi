"""Checks for observation-only opponents and paired match accounting."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from junqi import CELLS, NO_ACTION, QUIET_LIMIT, Batch, Kind, Outcome, Terrain, board, judge
from junqi.agent import make_policy
from junqi.agent import select_rows as _select_rows
from junqi.arena import (
  _paired_layouts,
  evaluate,
)
from junqi.checkpoint import latest_snapshots as _latest_snapshots
from junqi.heuristics import HEURISTICS, _rail_danger, choose_heuristic, heuristic_scores
from junqi.heuristics import quiet_reversal_mask as _quiet_reversal_mask


class EvaluationTests(unittest.TestCase):
  def test_heuristics_only_choose_supplied_actions(self):
    batch = Batch(4, seed=63)
    obs = batch.observe(history_limit=0, canonical=True)
    ids, offsets = batch.legal_actions(canonical=True)
    rng = np.random.default_rng(71)
    for name in HEURISTICS:
      actions = choose_heuristic(name, obs, ids, offsets, rng)
      for row, action in enumerate(actions):
        self.assertIn(action, ids[offsets[row] : offsets[row + 1]])
      empty = choose_heuristic(name, obs, ids[:0], np.zeros(5, dtype=np.int64), rng)
      np.testing.assert_array_equal(empty, np.full(4, NO_ACTION))

  def test_visible_flag_capture_is_preferred(self):
    topology = board()
    observations = {
      "cells": np.full((1, CELLS, 8), -1, dtype=np.int16),
      "history": np.full((1, 8, 10), -1, dtype=np.int16),
    }
    cells = observations["cells"][0]
    cells[:, 0] = topology["terrain"]
    flag = int(np.flatnonzero(cells[:, 0] == Terrain.HEADQUARTERS)[2])
    quiet_dst, src = 36, 51
    cells[flag, 1:5] = (1, -1, Kind.FLAG, 0)
    cells[src, 1:5] = (0, Kind.COMPANY, -1, 1)
    ids = np.array([src * CELLS + quiet_dst, src * CELLS + flag], dtype=np.int32)
    offsets = np.array([0, len(ids)])
    for name in ("greedy", "tactical", "strategic", "railguard"):
      values = heuristic_scores(name, observations, ids, offsets)
      self.assertGreater(values[1], values[0])

  def test_rail_danger_checks_visible_blockers_and_vacated_origin(self):
    cells = np.full((1, CELLS, 8), -1, dtype=np.int16)
    cells[0, :, 0] = board()["terrain"]
    # From North's right edge, the rail arc reaches East's left edge.
    cells[0, 35, 1:5] = (1, -1, -1, 1)
    cells[0, 4, 1:5] = (0, Kind.MARSHAL, -1, 1)
    row, src, dst, kind = map(np.array, ([0], [4], [9], [Kind.MARSHAL]))
    self.assertEqual(_rail_danger(cells, row, src, dst, kind)[0], 1.0)
    cells[0, 30, 1] = 2
    self.assertEqual(_rail_danger(cells, row, src, dst, kind)[0], 0.0)
    cells[0, 30, 1] = -1
    cells[0, 35, 3] = Kind.ENGINEER
    self.assertEqual(_rail_danger(cells, row, src, dst, kind)[0], 0.0)

  def test_quiet_reversal_requires_no_intervening_public_progress(self):
    cells = np.full((6, CELLS, 8), -1, dtype=np.int16)
    history = np.full((6, 3, 10), -1, dtype=np.int16)
    history[:, 1] = [0, 4, 9, Outcome.QUIET, -1, -1, -1, -1, 0, -1]
    history[:, 2] = [1, 35, 30, Outcome.QUIET, -1, -1, -1, -1, 0, -1]
    history[1, 2, 3] = Outcome.ATTACKER_WINS
    history[2, 2, 8] = 1 << 2
    cells[3, 4, 1] = 1
    history[4, 1, 0] = 2
    history[5, 1, 3] = Outcome.ATTACKER_WINS
    legal = np.tile([9 * CELLS + 4, 9 * CELLS + 14, NO_ACTION], (6, 1))
    mask = _quiet_reversal_mask({"cells": cells, "history": history}, legal)
    np.testing.assert_array_equal(np.argwhere(mask), [[0, 0]])

  def test_checkpoint_inference_options_use_legal_public_information(self):
    import torch

    from junqi.networks import PolicyValueNet

    class FixedLogits(PolicyValueNet):
      def forward(self, observation, legal_ids):
        assert observation["history"].shape[1] == 0
        logits = torch.tensor([0.5, 0.0, -1.0]).expand(len(legal_ids), -1)
        return logits.masked_fill(legal_ids < 0, -torch.inf), None

    model = FixedLogits(width=8, history_length=0)
    with TemporaryDirectory() as folder:
      checkpoint = Path(folder) / "checkpoint.pt"
      torch.save(
        {"model": model.state_dict(), "model_config": {"width": 8, "history_length": 0}},
        checkpoint,
      )
      default = make_policy(checkpoint)
      greedy = make_policy(checkpoint, greedy=True)
      colder = make_policy(checkpoint, temperature=0.5)
      guarded = make_policy(checkpoint, temperature=0, reversal_penalty=1, take_last_flag=True)
      for policy in (default, greedy, colder, guarded):
        policy.model = model

    reverse, quiet, flag = 9 * CELLS + 4, 9 * CELLS + 14, 9 * CELLS + 58
    ids = np.tile([reverse, quiet, flag], 3)
    offsets = np.arange(4) * 3
    observation = {
      "cells": np.full((3, CELLS, 8), -1, dtype=np.int16),
      "history": np.full((3, guarded.history_length, 10), -1, dtype=np.int16),
      "global": np.zeros((3, 12), dtype=np.int32),
    }
    observation["cells"][:2, 58, 1] = 1
    observation["cells"][:2, 58, 3] = Kind.FLAG
    observation["history"][:, -1] = [0, 4, 9, Outcome.QUIET, -1, -1, -1, -1, 0, -1]
    observation["global"][:, 6:10] = [[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 0]]
    rng = np.random.default_rng(71)
    np.testing.assert_array_equal(greedy(observation, ids, offsets, rng), [reverse] * 3)
    np.testing.assert_array_equal(guarded(observation, ids, offsets, rng), [flag, quiet, quiet])

    for policy in (default, colder):
      expected_rng = np.random.default_rng(71)
      generator = torch.Generator().manual_seed(int(expected_rng.integers(np.iinfo(np.int64).max)))
      noise = torch.empty((3, 3)).exponential_(generator=generator).log_()
      expected = (torch.tensor([0.5, 0.0, -1.0]) / policy.temperature - noise).argmax(1)
      np.testing.assert_array_equal(
        policy(observation, ids, offsets, np.random.default_rng(71)), ids[expected]
      )

  def test_row_selection_packs_legal_actions_in_order(self):
    obs = {"cells": np.arange(5)}
    ids = np.arange(10)
    offsets = np.array([0, 0, 3, 5, 5, 10])
    rows = np.array([0, 4, 1])
    selection, selected_ids, selected_offsets = _select_rows(obs, ids, offsets, rows)
    np.testing.assert_array_equal(selection["cells"], rows)
    np.testing.assert_array_equal(selected_ids, [5, 6, 7, 8, 9, 0, 1, 2])
    np.testing.assert_array_equal(selected_offsets, [0, 0, 5, 8])

  def test_paired_match_accounts_for_every_leg(self):
    candidate, opponent = make_policy("greedy"), make_policy("random")
    kwargs = {"pairs": 3, "batch_size": 2, "seed": 59}
    result = evaluate(candidate, opponent, **kwargs)
    repeated = evaluate(candidate, opponent, **kwargs)
    self.assertEqual(result["games"], 6)
    self.assertEqual(result["candidate_starts"]["games"], 3)
    self.assertEqual(result["candidate_moves_second"]["games"], 3)
    self.assertEqual(result["games"], result["wins"] + result["draws"] + result["losses"])
    lo, hi = result["paired_bootstrap_95"]
    self.assertLessEqual(lo, result["score"])
    self.assertLessEqual(result["score"], hi)
    del result["wall_seconds"], repeated["wall_seconds"]
    self.assertEqual(result, repeated)

  def test_diagnostics_leave_legacy_policy_observations_and_results_unchanged(self):
    class NoHistoryPolicy:
      name = "no-history"
      history_length = 0

      def __call__(self, observation, ids, offsets, rng):
        if observation["history"].shape[1] != 0:
          raise AssertionError("diagnostics changed the policy's history")
        row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        quiet = observation["cells"][row, ids % CELLS, 1] == -1
        keys = rng.random(len(ids)) + quiet
        return np.array(
          [ids[start + keys[start:stop].argmax()] for start, stop in zip(offsets[:-1], offsets[1:])]
        )

    plain, measured = NoHistoryPolicy(), NoHistoryPolicy()
    kwargs = {"pairs": 2, "batch_size": 2, "seed": 59}
    result = evaluate(plain, NoHistoryPolicy(), **kwargs)
    repeated = evaluate(measured, NoHistoryPolicy(), diagnostics=True, **kwargs)
    diagnostics = json.loads(json.dumps(repeated.pop("diagnostics")))
    self.assertEqual(set(diagnostics), {"quiet_limit_draws", "median_max_quiet_plies"})
    self.assertGreater(diagnostics["quiet_limit_draws"], 0)
    self.assertLessEqual(diagnostics["quiet_limit_draws"], repeated["draws"])
    self.assertEqual(diagnostics["median_max_quiet_plies"], QUIET_LIMIT)
    del result["wall_seconds"], repeated["wall_seconds"]
    self.assertEqual(result, repeated)

  def test_paired_setup_rotates_draws_with_each_team(self):
    base = np.array([judge.random_layouts(3), judge.random_layouts(7)])
    candidate = np.array(
      [
        judge.random_layouts(13)[0],
        judge.random_layouts(17)[0],
        judge.random_layouts(19)[0],
        judge.random_layouts(23)[0],
      ]
    )

    class FixedSetup:
      def sample(self, rng, count):
        self.count = count
        return candidate

    policy = FixedSetup()
    first, second = _paired_layouts(base, policy, None, np.random.default_rng(4))
    self.assertEqual(policy.count, 4)
    np.testing.assert_array_equal(first[:, ::2], candidate.reshape(2, 2, 25))
    np.testing.assert_array_equal(first[:, 1::2], base[:, 1::2])
    np.testing.assert_array_equal(second[:, 1::2], first[:, ::2])
    np.testing.assert_array_equal(second[:, ::2], first[:, (3, 1)])
    judge.reset_layouts(Batch(2), first)
    judge.reset_layouts(Batch(2), second)

  def test_layout_seed_changes_only_the_deployment_draw(self):
    from junqi.agent import HumanLayoutPolicy

    bank = HumanLayoutPolicy([judge.random_layouts(i)[0] for i in range(30)])
    policy = make_policy("random")
    draws = []

    def play(candidate, opponent, layouts, side, rng, **kwargs):
      draws.append(rng.random(len(layouts)).tolist())
      return np.zeros(len(layouts)), np.ones(len(layouts))

    with patch("junqi.arena.play_leg", side_effect=play):

      def sample(seed):
        return evaluate(
          policy,
          policy,
          pairs=4,
          batch_size=4,
          seed=42,
          shared_setup=bank,
          layout_seed=seed,
          record_layouts=True,
        )["layout_pairs"]

      first = sample(101)
      self.assertEqual(first, sample(101))
      self.assertNotEqual(first, sample(102))
    self.assertEqual(draws[:2], draws[4:])
    self.assertTrue(all(pair["winners"] == [-1, -1] for pair in first))

  def test_shared_setup_keeps_all_four_absolute_seats_across_legs(self):
    sampled = np.stack([judge.random_layouts(seed)[0] for seed in range(12)])

    class FixedSetup:
      layouts = sampled

      def sample(self, rng, count):
        self.asserted_count = count
        return sampled

    setup = FixedSetup()
    policy = make_policy("random")
    with patch("junqi.arena.play_leg") as play:
      play.side_effect = lambda candidate, opponent, layouts, side, rng, **kwargs: (
        np.full(len(layouts), 1 if side == 0 else -1),
        np.full(len(layouts), 8),
      )
      result = evaluate(
        policy, policy, pairs=3, batch_size=2, seed=59, shared_setup=setup, record_layouts=True
      )

    self.assertEqual(setup.asserted_count, 12)
    self.assertEqual(play.call_count, 4)
    fixed_layouts = sampled.reshape(3, 4, -1)
    for batch, rows in enumerate((slice(None, 2), slice(2, None))):
      for side in range(2):
        args = play.call_args_list[batch * 2 + side].args
        np.testing.assert_array_equal(args[2], fixed_layouts[rows])
        self.assertEqual(args[3], side)
    self.assertEqual(result["deployment"], "paired_shared_setups")
    self.assertEqual(
      result["layout_pairs"],
      [{"seats": list(range(i, i + 4)), "winners": [0, 0]} for i in (0, 4, 8)],
    )
    self.assertEqual(result["score"], 0.5)
    with self.assertRaisesRegex(ValueError, "shared setup is incompatible"):
      evaluate(
        policy,
        policy,
        pairs=3,
        batch_size=2,
        seed=59,
        shared_setup=setup,
        opponent_setup=setup,
      )

  def test_snapshot_selection_uses_update_numbers_and_excludes_latest(self):
    with TemporaryDirectory() as folder:
      root = Path(folder)
      for name in (
        "checkpoint_001.pt",
        "checkpoint_009.pt",
        "checkpoint_1000.pt",
        "checkpoint_final.pt",
        "latest.pt",
      ):
        (root / name).touch()
      self.assertEqual(
        _latest_snapshots(root, 2),
        [root / "checkpoint_009.pt", root / "checkpoint_1000.pt"],
      )


if __name__ == "__main__":
  unittest.main()
