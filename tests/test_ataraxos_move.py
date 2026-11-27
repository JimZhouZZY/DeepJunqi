"""Checks for the board-token move encoder and categorical team value."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from junqi import KINDS, NO_ACTION, Batch, Game
from junqi.agent import CheckpointPolicy, pad_legal, sample_actions, tensor_observation
from junqi.networks import AtaraxosMoveNet


class AtaraxosMoveTests(unittest.TestCase):
  def test_default_encoder_has_classic_scale(self):
    model = AtaraxosMoveNet()
    self.assertEqual(
      (model.width, model.depth, model.heads, model.history_length), (384, 8, 8, 64)
    )
    self.assertEqual(model.cell_projection.in_features, 179)
    extended = AtaraxosMoveNet(width=16, depth=1, heads=2, history_length=128)
    self.assertEqual(extended.cell_projection.in_features, 307)
    with self.assertRaisesRegex(ValueError, "invalid history length"):
      AtaraxosMoveNet(history_length=129)
    count = sum(parameter.numel() for parameter in model.parameters())
    self.assertGreater(count, 14_000_000)
    self.assertLess(count, 15_000_000)

  def test_legal_logits_and_categorical_value_backpropagate(self):
    model = AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=4)
    batch = Batch(2, seed=61)
    observation = tensor_observation(batch.observe(history_limit=4, canonical=True), "cpu")
    ids, offsets = batch.legal_actions(canonical=True)
    legal = torch.from_numpy(pad_legal(ids[: offsets[1]], np.array([0, offsets[1], offsets[1]])))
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
    legacy_observation = {
      key: value for key, value in observation.items() if key != "piece_support"
    }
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

  def test_frozen_32_step_model_can_use_shared_128_step_observation(self):
    rng = np.random.default_rng(17)
    game = Game(seed=42)
    for _ in range(128):
      game.step(int(rng.choice(game.legal_actions())))
    short = game.observe(history_limit=32, canonical=True)
    long = game.observe(history_limit=128, canonical=True)
    ids = game.legal_actions(canonical=True)
    offsets = np.array([0, len(ids)])
    old = AtaraxosMoveNet(width=16, depth=1, heads=2, history_length=32)
    saved = {
      "model_config": {
        "architecture": "ataraxos",
        "width": 16,
        "depth": 1,
        "heads": 2,
        "history_length": 32,
      },
      "history_limit": 32,
      "model": old.state_dict(),
    }
    with TemporaryDirectory() as directory:
      path = Path(directory) / "frozen.pt"
      torch.save(saved, path)
      frozen = CheckpointPolicy(path, "cpu")
      self.assertEqual(frozen.history_length, 32)
      for short_input, long_input in zip(
        frozen.predict(short, ids, offsets),
        frozen.predict(long, ids, offsets),
      ):
        np.testing.assert_array_equal(short_input, long_input)


if __name__ == "__main__":
  unittest.main()
