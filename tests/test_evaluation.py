"""Checks for observation-only opponents and paired match accounting."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from junqi import CELLS, NO_ACTION, Batch, Kind, Terrain, board, judge
from junqi.evaluation import _latest_snapshots, _paired_layouts, _select_rows, evaluate, make_policy
from junqi.heuristics import HEURISTICS, _rail_danger, choose_heuristic, heuristic_scores


class EvaluationTests(unittest.TestCase):
    def test_heuristics_only_choose_supplied_actions(self):
        batch = Batch(4, seed=63)
        obs = batch.observe(history_limit=0, canonical=True)
        ids, offsets = batch.legal_actions(canonical=True)
        rng = np.random.default_rng(71)
        for name in HEURISTICS:
            actions = choose_heuristic(name, obs, ids, offsets, rng)
            for row, action in enumerate(actions):
                self.assertIn(action, ids[offsets[row]:offsets[row + 1]])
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

    def test_paired_setup_rotates_draws_with_each_team(self):
        base = np.array([judge.random_layouts(3), judge.random_layouts(7)])
        candidate = np.array([judge.random_layouts(13)[0], judge.random_layouts(17)[0],
                              judge.random_layouts(19)[0], judge.random_layouts(23)[0]])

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

    def test_snapshot_selection_uses_update_numbers_and_excludes_latest(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("checkpoint_001.pt", "checkpoint_009.pt", "checkpoint_1000.pt",
                         "checkpoint_final.pt", "latest.pt"):
                (root / name).touch()
            self.assertEqual(
                _latest_snapshots(root, 2),
                [root / "checkpoint_009.pt", root / "checkpoint_1000.pt"],
            )


if __name__ == "__main__":
    unittest.main()
