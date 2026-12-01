import numpy as np
import torch

from junqi import KINDS, LAYOUT_SIZE
from junqi.networks import AtaraxosSetupNet
from junqi.two_dark_setup import SetupSamples, setup_loss
from tools.run_two_dark_coldstart_v5 import _setup_outcomes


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


def test_setup_outcomes_use_board_seat_and_include_draws():
  state = torch.zeros((4, 12), dtype=torch.int32)
  state[:, 4] = torch.tensor([1, 1, 1, 0])
  state[:, 5] = torch.tensor([0, 0, -1, -1])
  terminal, outcomes = _setup_outcomes(state, [0, 1, 0, 0], torch.device("cpu"))
  assert terminal.tolist() == [True, True, True, False]
  assert outcomes.tolist() == [[1, -1], [-1, 1], [0, 0], [0, 0]]
