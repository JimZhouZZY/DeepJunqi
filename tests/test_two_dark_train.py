import numpy as np
import torch

from junqi.two_dark_train import (
    _source_uniform_log_prior,
    _td_lambda_gae,
    _terminal_outcomes,
    _uniform_log_prior,
)


def test_two_dark_source_prior_equalizes_movable_sources():
    legal = torch.tensor([[1, 2, 60 + 2, -1]])
    prior = _source_uniform_log_prior(legal, torch.float32).exp()
    torch.testing.assert_close(prior[0, :3], torch.tensor([0.25, 0.25, 0.50]))


def test_two_dark_uniform_magnet_equalizes_legal_actions():
    legal = torch.tensor([[1, 2, 60 + 2, -1]])
    prior = _uniform_log_prior(legal, torch.float32).exp()
    torch.testing.assert_close(prior[0, :3], torch.tensor([1 / 3, 1 / 3, 1 / 3]))


def test_two_dark_terminal_outcome_is_relative_to_acting_seat():
    winner_relative_to_first = torch.tensor([0, 0, 1, -1])
    done = torch.tensor([True, True, True, False])
    relative_first = torch.tensor([0, 1, 1, 0])
    outcomes = _terminal_outcomes(winner_relative_to_first, done, relative_first)
    torch.testing.assert_close(outcomes, torch.tensor([1.0, -1.0, 1.0, 0.0]))


def test_two_dark_td_lambda_uses_same_seat_successors_and_terminal_targets():
    outcomes = torch.tensor([1.0, -1.0, 1.0])
    outcome_probs = torch.tensor(
        [[0.2, 0.6, 0.2], [0.4, 0.2, 0.4], [0.1, 0.4, 0.5]]
    )
    trajectories = np.array([0, 1, 0])
    game_done = torch.tensor([True, True, True])
    advantages, returns = _td_lambda_gae(
        outcomes, outcome_probs, trajectories, game_done, td_lambda=0.8, gae_lambda=0.5
    )
    assert returns.shape == (3, 3)
    torch.testing.assert_close(returns[2], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(returns[1], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.isfinite(advantages).all()


def test_two_dark_td_lambda_does_not_bootstrap_across_terminal_episode_boundary():
    outcomes = torch.tensor([1.0, -1.0])
    outcome_probs = torch.tensor([[0.2, 0.6, 0.2], [0.1, 0.2, 0.7]])
    trajectories = np.array([0, 0])
    game_done = torch.tensor([True, False])
    _, returns = _td_lambda_gae(
        outcomes, outcome_probs, trajectories, game_done, td_lambda=0.8, gae_lambda=0.5
    )
    torch.testing.assert_close(returns[0], torch.tensor([0.0, 0.0, 1.0]))
