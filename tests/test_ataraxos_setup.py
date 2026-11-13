"""Regression tests for causal setup decoding, legality and PPO training."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from junqi import KINDS, LAYOUT_SIZE, SEATS, deployment_mask
from junqi.ataraxos_setup import AtaraxosSetupNet, AtaraxosSetupPolicy, _optimize, _save_checkpoint


class AtaraxosSetupTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(41)
        self.policy = AtaraxosSetupPolicy(AtaraxosSetupNet(width=32, depth=2, heads=4))

    def test_sampling_is_seeded_and_every_reflection_is_legal(self):
        layouts = self.policy.sample_layouts(np.random.default_rng(47), 16)
        self.assertEqual(layouts.shape, (16, SEATS, LAYOUT_SIZE))
        np.testing.assert_array_equal(
            layouts, self.policy.sample_layouts(np.random.default_rng(47), 16)
        )
        self.assertGreater(len(np.unique(layouts.reshape(-1, LAYOUT_SIZE), axis=0)), 40)
        for layout in layouts:
            for seat, pieces in enumerate(layout):
                self.assertEqual(deployment_mask(seat, pieces), 0)
        self.assertEqual(self.policy.sample(np.random.default_rng(47), 0).shape, (0, LAYOUT_SIZE))

    def test_incremental_decoding_matches_teacher_forcing(self):
        _, draws, _ = self.policy._draw(np.random.default_rng(47), 8)
        model = self.policy.model
        layouts = torch.from_numpy(draws).long()
        with torch.inference_mode():
            logits, values, entropy = model(layouts)
            caches = [None] * len(model.blocks)
            previous = torch.full((len(layouts), 1), KINDS)
            for slot in range(LAYOUT_SIZE):
                torch.testing.assert_close(model.next_logits(previous, slot, caches), logits[:, slot])
                previous = layouts[:, slot:slot + 1]
        self.assertEqual(values.shape, (len(layouts), LAYOUT_SIZE, 3))
        self.assertEqual(entropy.shape, (len(layouts), LAYOUT_SIZE))

    def test_paired_team_outcomes_update_and_restore_setup_policy(self):
        rng = np.random.default_rng(47)
        optimizer = torch.optim.Adam(self.policy.model.parameters(), lr=5e-5)
        _, draws, masks = self.policy._draw(rng, 8)
        before = self.policy.model.policy.weight.detach().clone()
        outcomes = np.array([[1, -1], [1, 0], [1, 1], [-1, -1]])
        metrics = _optimize(self.policy, optimizer, rng, draws, masks, outcomes, 4, 2, 0.1)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertFalse(torch.equal(before, self.policy.model.policy.weight))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "setup.pt"
            _save_checkpoint(path, self.policy, optimizer, rng, iteration=1, config={})
            restored = AtaraxosSetupPolicy.load(path)
        np.testing.assert_array_equal(
            self.policy.sample(np.random.default_rng(51), 16),
            restored.sample(np.random.default_rng(51), 16),
        )


if __name__ == "__main__":
    unittest.main()
