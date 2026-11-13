"""Unit tests for sparse legal action scoring and sampling."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from junqi import Batch, NO_ACTION
from junqi.policy import PolicyValueNet, pad_legal, sample_actions, tensor_observation


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_padded_legal_order_and_empty_rows(self):
        ids = np.array([7, 9, 12], dtype=np.int32)
        offsets = np.array([0, 2, 2, 3], dtype=np.int64)
        padded = pad_legal(ids, offsets)
        self.assertEqual(padded.dtype, np.int32)
        np.testing.assert_array_equal(padded, [[7, 9], [NO_ACTION, NO_ACTION], [12, NO_ACTION]])
        np.testing.assert_array_equal(pad_legal(ids[:0], np.zeros(3, dtype=np.int64)),
                                      [[NO_ACTION], [NO_ACTION]])

    def test_padding_invariance_and_terminal_sampling(self):
        batch = Batch(3, seed=5)
        observation = tensor_observation(batch.observe(history_limit=2, canonical=True), "cpu")
        ids = torch.from_numpy(pad_legal(*batch.legal_actions(canonical=True)))
        ids[-1].fill_(NO_ACTION)
        policy = PolicyValueNet(width=16, history_length=2)
        logits, values = policy(observation, ids)
        padded_ids = F.pad(ids, (0, 9), value=NO_ACTION)
        padded_logits, padded_values = policy(observation, padded_ids)

        torch.testing.assert_close(padded_logits[:, :ids.shape[1]], logits)
        torch.testing.assert_close(padded_values, values)
        self.assertTrue(torch.isneginf(padded_logits[:, ids.shape[1]:]).all())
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
        self.assertTrue(all(torch.isfinite(param.grad).all()
                            for param in policy.parameters() if param.grad is not None))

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
