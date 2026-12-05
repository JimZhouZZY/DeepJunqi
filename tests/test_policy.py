"""Unit tests for sparse legal action scoring and sampling."""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from junqi import NO_ACTION, Batch
from junqi.agent import analyze_policy, make_policy, pad_legal, sample_actions, tensor_observation
from junqi.heuristics import HEURISTICS, HeuristicPolicy
from junqi.networks import PolicyValueNet


class PolicyTests(unittest.TestCase):
  def test_strong_uses_its_own_window_for_scoring_and_play(self):
    batch = Batch(2, seed=19, allow_pass=True)
    observation = batch.observe(history_limit=64, canonical=True)
    observation["history"][:, :, 0] = np.arange(64)
    observation["pass_history"][:] = np.arange(64)
    observation["global"][:, 10] = [10, 40]
    ids, offsets = batch.legal_actions(canonical=True)

    def score(name, view, ids, offsets):
      self.assertEqual(name, "strong")
      np.testing.assert_array_equal(view["history"], observation["history"][:, 32:])
      np.testing.assert_array_equal(view["pass_history"], observation["pass_history"][:, 32:])
      np.testing.assert_array_equal(view["global"][:, 10], [10, 32])
      return np.zeros(len(ids))

    policy = make_policy("strong")
    with patch("junqi.heuristics.heuristic_scores", side_effect=score) as scorer:
      policy.score_actions(observation, ids, offsets)
      policy(observation, ids, offsets, np.random.default_rng(17))
      self.assertEqual(scorer.call_count, 2)
    np.testing.assert_array_equal(observation["global"][:, 10], [10, 40])

  def test_builtin_analysis_and_choice_share_one_policy_interface(self):
    batch = Batch(3, seed=19)
    observation = batch.observe(history_limit=32, canonical=True)
    original_ids, original_offsets = batch.legal_actions(canonical=True)
    ids = np.concatenate((original_ids[: original_offsets[1]], original_ids[original_offsets[2] :]))
    offsets = np.array([0, original_offsets[1], original_offsets[1], len(ids)], dtype=np.int64)
    for name in HEURISTICS:
      policy = make_policy(name)
      self.assertIsInstance(policy, HeuristicPolicy)
      scores, probabilities, value = analyze_policy(policy, observation, ids, offsets)
      self.assertIsNone(value)
      actions = policy(observation, ids, offsets, np.random.default_rng(23))
      self.assertEqual(actions[1], NO_ACTION)
      for row in (0, 2):
        begin, end = offsets[row : row + 2]
        self.assertAlmostEqual(probabilities[begin:end].sum(), 1.0)
        selected = np.flatnonzero(ids[begin:end] == actions[row])[0] + begin
        self.assertGreater(probabilities[selected], 0.0)
      self.assertTrue(np.isfinite(scores).all())

  def test_neural_analysis_unpacks_only_valid_actions(self):
    ids = np.array([7, 9, 12], dtype=np.int32)
    offsets = np.array([0, 2, 2, 3])

    class Prediction:
      def predict(self, observation, ids, offsets):
        return (
          pad_legal(ids, offsets),
          np.array([[1.0, 2.0], [0.0, -np.inf], [3.0, -np.inf]]),
          np.array([0.1, 0.2, 0.3]),
        )

    scores, probabilities, value = analyze_policy(Prediction(), {}, ids, offsets)
    np.testing.assert_array_equal(scores, [1.0, 2.0, 3.0])
    self.assertAlmostEqual(probabilities[:2].sum(), 1.0)
    self.assertEqual(probabilities[-1], 1.0)
    np.testing.assert_array_equal(value, [0.1, 0.2, 0.3])

  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(1)

  def test_padded_legal_order_and_empty_rows(self):
    ids = np.array([7, 9, 12], dtype=np.int32)
    offsets = np.array([0, 2, 2, 3], dtype=np.int64)
    padded = pad_legal(ids, offsets)
    self.assertEqual(padded.dtype, np.int32)
    np.testing.assert_array_equal(padded, [[7, 9], [NO_ACTION, NO_ACTION], [12, NO_ACTION]])
    np.testing.assert_array_equal(
      pad_legal(ids[:0], np.zeros(3, dtype=np.int64)), [[NO_ACTION], [NO_ACTION]]
    )

  def test_padding_invariance_and_terminal_sampling(self):
    batch = Batch(3, seed=5)
    observation = tensor_observation(batch.observe(history_limit=2, canonical=True), "cpu")
    ids = torch.from_numpy(pad_legal(*batch.legal_actions(canonical=True)))
    ids[-1].fill_(NO_ACTION)
    policy = PolicyValueNet(width=16, history_length=2)
    logits, values = policy(observation, ids)
    padded_ids = F.pad(ids, (0, 9), value=NO_ACTION)
    padded_logits, padded_values = policy(observation, padded_ids)

    torch.testing.assert_close(padded_logits[:, : ids.shape[1]], logits)
    torch.testing.assert_close(padded_values, values)
    self.assertTrue(torch.isneginf(padded_logits[:, ids.shape[1] :]).all())
    torch.testing.assert_close(padded_logits[-1, :1], torch.zeros(1))
    self.assertTrue(torch.isneginf(padded_logits[-1, 1:]).all())

    action, local, logprob = sample_actions(padded_logits, padded_ids)
    torch.testing.assert_close(action, padded_ids.gather(1, local[:, None]).squeeze(1))
    torch.testing.assert_close(
      logprob, padded_logits.log_softmax(dim=1).gather(1, local[:, None]).squeeze(1)
    )
    self.assertTrue(torch.all(action[:-1] >= 0))
    self.assertEqual(action[-1], NO_ACTION)
    self.assertEqual(local[-1], 0)
    self.assertEqual(logprob[-1], 0)
    self.assertTrue(torch.isfinite(logprob).all())

    loss = -logprob.mean() + values.square().mean()
    loss.backward()
    self.assertTrue(
      all(
        torch.isfinite(param.grad).all() for param in policy.parameters() if param.grad is not None
      )
    )

  def test_zero_history_and_sampled_actions_play(self):
    batch = Batch(3, seed=42)
    observation = tensor_observation(batch.observe(history_limit=0, canonical=True), "cpu")
    ids = torch.from_numpy(pad_legal(*batch.legal_actions(canonical=True)))
    policy = PolicyValueNet(width=16, history_length=0)
    with torch.inference_mode():
      logits, values = policy(observation, ids)
      action, _, _ = sample_actions(logits, ids)
    self.assertEqual(values.shape, (3,))
    self.assertTrue(torch.all(values.abs() <= 1))
    batch.step(action.numpy(), canonical=True)
    np.testing.assert_array_equal(batch.observe()["global"][:, 2], [1, 1, 1])


if __name__ == "__main__":
  unittest.main()
