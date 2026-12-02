import numpy as np
import torch

from junqi import KINDS, LAYOUT_SIZE
from junqi.joint_train import (
  _deserialize_setup_replay,
  _replace_setup_samples,
  _serialize_setup_replay,
  _setup_outcomes,
  _subset_setup_samples,
)
from junqi.networks import AtaraxosSetupNet
from junqi.setup_train import SetupSamples, sample_layouts, sample_setup_pool, setup_loss


def test_setup_loss_has_finite_linear_entropy_target_and_gradients():
  model = AtaraxosSetupNet(width=64, depth=2, heads=8)
  batch = 4
  samples = SetupSamples(
    layouts=np.zeros((batch, LAYOUT_SIZE), dtype=np.uint8),
    selected_log_probs=torch.full((batch, LAYOUT_SIZE), -2.0),
    behavior_log_probs=torch.full((batch, LAYOUT_SIZE, KINDS), -4.0),
    legal_masks=torch.ones((batch, LAYOUT_SIZE, KINDS), dtype=torch.bool),
    outcome_logits=torch.randn(batch, LAYOUT_SIZE, 3),
    entropy=torch.randn(batch, LAYOUT_SIZE),
  )
  loss, stats = setup_loss(
    model,
    samples,
    torch.tensor([1.0, -1.0, 0.0, 1.0]),
    update=100,
    td_lambda=1.0,
    gae_lambda=1.0,
  )
  assert torch.isfinite(loss)
  assert all(torch.isfinite(torch.tensor(value)) for value in stats.values())
  loss.backward()
  assert any(parameter.grad is not None for parameter in model.parameters())


def test_completed_games_keep_paired_setups_and_sampling_order():
  model = AtaraxosSetupNet(width=16, depth=1, heads=2)
  samples = sample_setup_pool(model, 6, np.random.default_rng(17), "cpu")
  indices = np.array([2, 0], dtype=np.int32)
  slots = [4, 5, 0, 1]
  selected = _subset_setup_samples(samples, indices)
  np.testing.assert_array_equal(selected.layouts, samples.layouts[slots])
  for field in (
    "selected_log_probs",
    "behavior_log_probs",
    "legal_masks",
    "outcome_logits",
    "entropy",
    "policy_entropy",
  ):
    torch.testing.assert_close(getattr(selected, field), getattr(samples, field)[slots])
  samples.policy_entropy = None
  assert _subset_setup_samples(samples, indices).policy_entropy is None


def test_setup_outcomes_use_board_seat_and_include_draws():
  state = torch.zeros((4, 12), dtype=torch.int32)
  state[:, 4] = torch.tensor([1, 1, 1, 0])
  state[:, 5] = torch.tensor([0, 0, -1, -1])
  terminal, outcomes = _setup_outcomes(state, [0, 1, 0, 0], torch.device("cpu"))
  assert terminal.tolist() == [True, True, True, False]
  assert outcomes.tolist() == [[1, -1], [-1, 1], [0, 0], [0, 0]]


def test_frozen_move_setup_training_can_update_sampled_policy():
  torch.manual_seed(113)
  model = AtaraxosSetupNet(width=16, depth=1, heads=2)
  layouts, log_prob, per_slot = sample_layouts(model, 4, np.random.default_rng(9), "cpu", 0.7)
  assert layouts.shape == per_slot.shape == (4, 25)
  assert log_prob.requires_grad
  # 同一策略温度下，逐格采样和整阵型重算的对数概率应当一致。
  torch.manual_seed(113)
  reference = AtaraxosSetupNet(width=16, depth=1, heads=2)
  samples = sample_setup_pool(reference, 4, np.random.default_rng(9), "cpu", 0.7)
  np.testing.assert_array_equal(layouts, samples.layouts)
  torch.testing.assert_close(per_slot, samples.selected_log_probs, atol=1e-5, rtol=1e-5)
  before = model.policy.weight.detach().clone()
  loss = -(log_prob * torch.tensor([1.0, -1.0, -1.0, 1.0])).mean()
  loss.backward()
  torch.optim.Adam(model.parameters(), lr=1e-3).step()
  assert torch.isfinite(model.policy.weight).all()
  assert not torch.equal(before, model.policy.weight)


def test_old_setup_replay_restores_masked_entropy_and_outcomes():
  samples = sample_setup_pool(
    AtaraxosSetupNet(width=16, depth=1, heads=2), 4, np.random.default_rng(91), "cpu"
  )
  outcomes = torch.tensor([1.0, -1.0, 0.0, 0.0])
  saved = _serialize_setup_replay([samples], [outcomes])
  expected_entropy = saved.pop("policy_entropy")
  records, targets = _deserialize_setup_replay(saved)
  restored = _serialize_setup_replay(records, targets)
  torch.testing.assert_close(restored["policy_entropy"], expected_entropy)
  torch.testing.assert_close(restored["outcomes"], outcomes)
  np.testing.assert_array_equal(restored["layouts"], samples.layouts)


def test_joint_reset_replaces_both_seats_only_for_finished_games():
  model = AtaraxosSetupNet(width=16, depth=1, heads=2)
  rng = np.random.default_rng(33)
  batch = sample_setup_pool(model, 6, rng, "cpu")
  fresh = sample_setup_pool(model, 4, rng, "cpu")
  fields = (
    "selected_log_probs",
    "behavior_log_probs",
    "legal_masks",
    "outcome_logits",
    "entropy",
    "policy_entropy",
  )
  saved = {key: getattr(batch, key)[2:4].clone() for key in fields}
  saved_layout = batch.layouts[2:4].copy()
  _replace_setup_samples(batch, np.array([2, 0]), fresh)
  replaced = [4, 5, 0, 1]
  for key in fields:
    torch.testing.assert_close(getattr(batch, key)[replaced], getattr(fresh, key))
    torch.testing.assert_close(getattr(batch, key)[2:4], saved[key])
  np.testing.assert_array_equal(batch.layouts[replaced], fresh.layouts)
  np.testing.assert_array_equal(batch.layouts[2:4], saved_layout)
