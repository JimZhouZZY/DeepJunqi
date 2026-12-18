"""Checks for the board-token move encoder and categorical team value."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from junqi import CELLS, KINDS, NO_ACTION, Batch, Game
from junqi.agent import CheckpointPolicy, pad_legal, sample_actions, tensor_observation
from junqi.networks import AtaraxosMoveNet


class AtaraxosMoveTests(unittest.TestCase):
  def test_default_encoder_has_classic_scale(self):
    model = AtaraxosMoveNet()
    self.assertEqual((model.width, model.depth, model.heads, model.history_length), (384, 8, 8, 64))
    self.assertEqual(model.cell_projection.in_features, 179)
    extended = AtaraxosMoveNet(width=16, depth=1, heads=2, history_length=128)
    self.assertEqual(extended.cell_projection.in_features, 307)
    longest = AtaraxosMoveNet(width=16, depth=1, heads=2, history_length=256)
    self.assertEqual(longest.cell_projection.in_features, 563)
    with self.assertRaisesRegex(ValueError, "invalid history length"):
      AtaraxosMoveNet(history_length=257)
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

  def test_capture_count_projection_is_opt_in_and_starts_at_zero(self):
    torch.manual_seed(43)
    architecture = dict(width=16, depth=1, heads=2, history_length=4)
    legacy = AtaraxosMoveNet(**architecture).eval()
    enhanced = AtaraxosMoveNet(**architecture, use_capture_counts=True).eval()
    new_weight = "capture_count_projection.weight"
    self.assertNotIn(new_weight, legacy.state_dict())
    keep_old = enhanced.load_state_dict(legacy.state_dict(), strict=False)
    self.assertEqual(keep_old.missing_keys, [new_weight])
    self.assertEqual(keep_old.unexpected_keys, [])
    self.assertEqual(enhanced.cell_projection.in_features, legacy.cell_projection.in_features)
    self.assertIsNone(enhanced.capture_count_projection.bias)
    self.assertTrue(torch.all(enhanced.capture_count_projection.weight == 0))

    batch = Batch(2, seed=62)
    raw = batch.observe(history_limit=4, canonical=True)
    without_counts = {key: value for key, value in raw.items() if key != "capture_counts"}
    ids, offsets = batch.legal_actions(canonical=True)
    legal = torch.from_numpy(pad_legal(ids, offsets))
    counts = np.zeros((2, CELLS), dtype=np.uint8)
    counts[0, ids[0] // CELLS] = 3
    with_counts = tensor_observation({**without_counts, "capture_counts": counts}, "cpu")
    self.assertEqual(with_counts["capture_counts"].dtype, torch.uint8)
    without_counts = tensor_observation(without_counts, "cpu")
    legacy_output = legacy.forward_distribution(without_counts, legal)
    for evaluated in (legacy.forward_distribution, enhanced.forward_distribution):
      for value, reference in zip(evaluated(with_counts, legal), legacy_output, strict=True):
        torch.testing.assert_close(value, reference, rtol=0, atol=0)

    with self.assertRaisesRegex(RuntimeError, "requires .*capture_counts"):
      enhanced.forward_distribution(without_counts, legal)
    with self.assertRaisesRegex(ValueError, "capture_counts must be uint8"):
      enhanced.forward_distribution(
        {**with_counts, "capture_counts": with_counts["capture_counts"].float()}, legal
      )

    logits, outcomes = enhanced.forward_distribution(with_counts, legal)
    loss = -logits[0].log_softmax(dim=-1)[0] + outcomes[0].square().sum()
    optimizer = torch.optim.Adam(enhanced.parameters(), lr=1e-3)
    loss.backward()
    self.assertTrue(torch.any(enhanced.capture_count_projection.weight.grad != 0))
    optimizer.step()
    new_counts = torch.zeros_like(with_counts["capture_counts"])
    no_captures = enhanced.forward_distribution(
      {**with_counts, "capture_counts": new_counts}, legal
    )
    has_captures = enhanced.forward_distribution(with_counts, legal)
    self.assertFalse(torch.equal(no_captures[0], has_captures[0]))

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
      # 精度在载入阶段校验：未知取值与没有原生 BF16 的设备都不进入前向。
      with self.assertRaisesRegex(ValueError, "precision"):
        CheckpointPolicy(path, "cpu", precision="fp16")
      with self.assertRaisesRegex(ValueError, "bf16"):
        CheckpointPolicy(path, "cpu", precision="bf16")
      for short_input, long_input in zip(
        frozen.predict(short, ids, offsets),
        frozen.predict(long, ids, offsets),
      ):
        np.testing.assert_array_equal(short_input, long_input)


if __name__ == "__main__":
  unittest.main()
