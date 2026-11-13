"""Checks for the board-token move encoder and categorical team value."""

import unittest

import numpy as np
import torch

from junqi import Batch, KINDS, NO_ACTION
from junqi.ataraxos_move import AtaraxosMoveNet
from junqi.policy import pad_legal, sample_actions, tensor_observation


class AtaraxosMoveTests(unittest.TestCase):
    def test_default_encoder_has_classic_scale(self):
        model = AtaraxosMoveNet()
        self.assertEqual((model.width, model.depth, model.heads, model.history_length), (384, 8, 8, 32))
        count = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(count, 14_000_000)
        self.assertLess(count, 15_000_000)

    def test_legal_logits_and_categorical_value_backpropagate(self):
        model = AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=4)
        batch = Batch(2, seed=61)
        observation = tensor_observation(batch.observe(history_limit=4, canonical=True), "cpu")
        ids, offsets = batch.legal_actions(canonical=True)
        legal = torch.from_numpy(pad_legal(ids[:offsets[1]], np.array([0, offsets[1], offsets[1]])))
        logits, outcome = model(observation, legal, return_outcome_logits=True)
        expected_logits, value = model(observation, legal)
        probabilities = outcome.softmax(dim=-1)
        torch.testing.assert_close(logits, expected_logits)
        torch.testing.assert_close(value, probabilities[:, 2] - probabilities[:, 0])
        actions, _, logprobs = sample_actions(logits, legal)
        self.assertIn(actions[0], legal[0])
        self.assertEqual(actions[1], NO_ACTION)
        self.assertTrue(logprobs.isfinite().all())
        self.assertTrue(logits[1, 1:].isneginf().all())

        zero_support = torch.zeros(observation["cells"].shape[:2], dtype=torch.int32)
        legacy_observation = {key: value for key, value in observation.items() if key != "piece_support"}
        zero_logits, _ = model({**observation, "piece_support": zero_support}, legal)
        torch.testing.assert_close(model(legacy_observation, legal)[0], zero_logits)
        piece_support = torch.full_like(zero_support, (1 << KINDS) - 1)
        supported_logits, supported_outcome = model.forward_distribution(
            {**observation, "piece_support": piece_support}, legal
        )
        self.assertFalse(torch.allclose(supported_logits[0], logits[0]))
        loss = -supported_logits[0].log_softmax(dim=-1)[0] - supported_outcome[0].log_softmax(dim=-1)[2]
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(parameter.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
