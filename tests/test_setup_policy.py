"""Deployment policy legality, serialization and outcome updates."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from junqi import LAYOUT_SIZE, deployment_mask, judge
from junqi.setup_policy import SetupPolicy, _reinforce_step


class SetupPolicyTests(unittest.TestCase):
    def test_determinism_diversity_and_validity(self):
        policy = SetupPolicy.prior()
        layouts = policy.sample_layouts(np.random.default_rng(215), 20)
        self.assertEqual(layouts.shape, (20, 4, LAYOUT_SIZE))
        np.testing.assert_array_equal(layouts, policy.sample_layouts(np.random.default_rng(215), 20))
        self.assertGreater(len(np.unique(layouts.reshape(-1, LAYOUT_SIZE), axis=0)), 60)
        for lineups in layouts:
            judge.game_from_layouts(lineups)
            for seat, layout in enumerate(lineups):
                self.assertEqual(deployment_mask(seat, layout), 0)
        self.assertEqual(policy.sample(np.random.default_rng(0)).shape, (LAYOUT_SIZE,))
        self.assertEqual(policy.sample(np.random.default_rng(0), 0).shape, (0, LAYOUT_SIZE))

    def test_round_trip(self):
        policy = SetupPolicy.prior()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "setup.json"
            policy.save(path)
            restored = SetupPolicy.load(path)
        np.testing.assert_array_equal(restored.logits, policy.logits)

    def test_team_outcome_updates_distribution_without_breaking_mask(self):
        policy = SetupPolicy.prior()
        initial = policy.logits.copy()
        _, kinds, masks = policy._draw(np.random.default_rng(6), 16)
        _reinforce_step(policy, kinds, masks, np.array([0, 1] * 4), 1.0, initial)
        self.assertGreater(np.linalg.norm(policy.logits - initial), 0.01)
        for lineups in policy.sample_layouts(np.random.default_rng(6), 8):
            judge.game_from_layouts(lineups)


if __name__ == "__main__":
    unittest.main()
