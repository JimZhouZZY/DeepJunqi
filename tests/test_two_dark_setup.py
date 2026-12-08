import numpy as np
import torch

from junqi import KINDS, LAYOUT_SIZE, setup_train
from junqi.joint_train import (
  _deserialize_setup_replay,
  _replace_setup_samples,
  _sample_setup_records,
  _serialize_setup_replay,
  _setup_outcomes,
  _subset_setup_samples,
  _trim_setup_replay,
)
from junqi.networks import AtaraxosSetupNet
from junqi.setup_train import SetupSamples, sample_layouts, sample_setup_pool, save_bank, setup_loss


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


def test_setup_draw_penalty_changes_policy_loss_but_keeps_outcome_labels():
  torch.manual_seed(17)
  model = AtaraxosSetupNet(width=16, depth=1, heads=2).eval()
  samples = sample_setup_pool(model, 2, np.random.default_rng(17), "cpu")
  outcomes = torch.tensor([[0.0, 25.0], [1.0, 40.0]])
  _, base = setup_loss(model, samples, outcomes, update=1)
  _, shaped = setup_loss(
    model, samples, outcomes, update=1, draw_penalty=0.02, draw_material_beta=0.2
  )
  assert shaped["setup_policy_loss"] > base["setup_policy_loss"]
  assert shaped["setup_value_loss"] == base["setup_value_loss"]

  # 只有和棋才计剩子罚分。胜局的剩子数变化不影响任何损失。
  outcomes[1, 1] = 5
  _, changed = setup_loss(
    model, samples, outcomes, update=1, draw_penalty=0.02, draw_material_beta=0.2
  )
  assert changed == shaped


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
  rng = np.random.default_rng(9)
  generator = torch.Generator().manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
  samples = sample_setup_pool(reference, 4, rng, "cpu", 0.7, generator=generator)
  np.testing.assert_array_equal(layouts, samples.layouts)
  torch.testing.assert_close(per_slot, samples.selected_log_probs, atol=1e-5, rtol=1e-5)
  before = model.policy.weight.detach().clone()
  loss = -(log_prob * torch.tensor([1.0, -1.0, -1.0, 1.0])).mean()
  loss.backward()
  torch.optim.Adam(model.parameters(), lr=1e-3).step()
  assert torch.isfinite(model.policy.weight).all()
  assert not torch.equal(before, model.policy.weight)


def test_standalone_setup_seed_controls_sampling_and_saved_layout_bank(tmp_path):
  model = AtaraxosSetupNet(width=16, depth=1, heads=2)
  for path, seed, torch_seed in (("a.npz", 41, 13), ("b.npz", 41, 23), ("c.npz", 42, 13)):
    torch.manual_seed(torch_seed)
    before = torch.get_rng_state()
    save_bank(model, tmp_path / path, 4, seed, "cpu", 1.0)
    assert torch.equal(before, torch.get_rng_state())

  with (
    np.load(tmp_path / "a.npz") as first,
    np.load(tmp_path / "b.npz") as repeated,
    np.load(tmp_path / "c.npz") as different,
  ):
    np.testing.assert_array_equal(first["layouts"], repeated["layouts"])
    assert not np.array_equal(first["layouts"], different["layouts"])


def test_standalone_setup_cli_repeats_checkpoint_and_bank_with_same_seed(tmp_path, monkeypatch):
  monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
  monkeypatch.setattr(setup_train, "load_move", lambda path, device: (None, 4))
  monkeypatch.setattr(
    setup_train,
    "AtaraxosSetupNet",
    lambda **kwargs: AtaraxosSetupNet(width=16, depth=1, heads=2),
  )
  game_seeds = []

  def play(left, right, layouts, first, history_limit, device, max_plies, deterministic, seed):
    game_seeds.append(seed)
    state = torch.zeros(len(layouts), 12, dtype=torch.int32)
    state[:, 4] = 1
    state[:, 5] = torch.arange(len(layouts)) % 2
    return state

  monkeypatch.setattr(setup_train, "play_batch", play)
  for prefix, global_seed in (("first", 61), ("second", 62)):
    torch.manual_seed(global_seed)
    setup_train.train_two_setup(
      [
        "--move-checkpoint",
        "unused.pt",
        "--output",
        str(tmp_path / f"{prefix}.pt"),
        "--layout-bank",
        str(tmp_path / f"{prefix}.npz"),
        "--device",
        "cpu",
        "--updates",
        "1",
        "--games",
        "4",
        "--bank-size",
        "4",
        "--seed",
        "31",
      ]
    )
  assert game_seeds == [32, 32]
  first = torch.load(tmp_path / "first.pt", weights_only=True)
  second = torch.load(tmp_path / "second.pt", weights_only=True)
  torch.testing.assert_close(first["model"], second["model"], rtol=0, atol=0)
  with (
    np.load(tmp_path / "first.npz") as first_bank,
    np.load(tmp_path / "second.npz") as second_bank,
  ):
    np.testing.assert_array_equal(first_bank["layouts"], second_bank["layouts"])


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


def test_joint_replay_samples_only_selected_rows_in_original_random_order(monkeypatch):
  model = AtaraxosSetupNet(width=16, depth=1, heads=2)
  records = [
    sample_setup_pool(model, n, np.random.default_rng(i), "cpu") for i, n in enumerate([2, 5, 1, 4])
  ]
  records[1].policy_entropy = None
  outcomes = list(torch.arange(12).split([2, 5, 1, 4]))
  reference = _serialize_setup_replay(records, outcomes)
  transfers = []
  move = SetupSamples.to

  def record_transfer(self, device):
    transfers.append(len(self.layouts))
    return move(self, device)

  monkeypatch.setattr(SetupSamples, "to", record_transfer)
  for count in (0, 1, 7, 12, 16):
    rng = np.random.default_rng(7)
    expected_rng = np.random.default_rng(7)
    samples, targets = _sample_setup_records(records, outcomes, count, rng, "cpu")
    if not count:
      assert samples is None and not targets.numel() and not transfers
      continue
    rows = expected_rng.choice(12, count, replace=False) if count < 12 else np.arange(12)
    assert transfers[-1] == len(rows)
    assert rng.random() == expected_rng.random()
    actual = _serialize_setup_replay([samples], [targets])
    for key, value in reference.items():
      np.testing.assert_array_equal(actual[key], value[rows])

  records, outcomes = _deserialize_setup_replay(reference)
  _trim_setup_replay(records, outcomes, 3)
  trimmed = _serialize_setup_replay(records, outcomes)
  for key, value in reference.items():
    np.testing.assert_array_equal(trimmed[key], value[-3:])
