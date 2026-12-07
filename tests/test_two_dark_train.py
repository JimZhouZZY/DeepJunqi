import json
from pathlib import Path

import numpy as np
import pytest
import torch

from junqi import judge
from junqi.checkpoint import reconcile_metrics, training_output
from junqi.move_train import (
  SegmentConfig,
  _load_policy_checkpoint,
  _td_lambda_gae,
  _uniform_log_prior,
  source_uniform_log_prior,
)
from junqi.networks import AtaraxosMoveNet
from junqi.rewards import two_dark_outcomes


@pytest.mark.parametrize("version", ["v1", "v2", "v5"])
def test_frozen_opponent_reuses_raw_move_weights(tmp_path, version):
  config = dict(width=16, depth=1, heads=2, history_limit=4)
  model = AtaraxosMoveNet(
    ruleset=judge.two_dark.RULESET, width=16, depth=1, heads=2, history_length=4
  ).eval()
  weights = model.state_dict()
  path = tmp_path / "opponent.pt"
  torch.save(
    {
      "format": f"two-dark-ataraxos-{version}",
      "config": config,
      "model": weights,
      "ema_model": {**weights, "outcome.bias": weights["outcome.bias"] + 1},
    },
    path,
  )
  opponent = _load_policy_checkpoint(path, SegmentConfig(history_limit=4), "cpu")
  assert not opponent.training and not any(p.requires_grad for p in opponent.parameters())
  obs = {
    "cells": torch.zeros(1, judge.two_dark.CELLS, 8, dtype=torch.int16),
    "global": torch.zeros(1, 12, dtype=torch.int32),
    "history": torch.full((1, 4, 10), -1),
  }
  legal = torch.tensor([[1, 2]])
  with torch.inference_mode():
    torch.testing.assert_close(
      opponent.forward_distribution(obs, legal),
      model.forward_distribution(obs, legal),
      rtol=0,
      atol=0,
    )
  with pytest.raises(ValueError, match="history length"):
    _load_policy_checkpoint(path, SegmentConfig(history_limit=8), "cpu")


def test_two_dark_source_prior_equalizes_movable_sources():
  legal = torch.tensor([[1, 2, 60 + 2, -1]])
  prior = source_uniform_log_prior(legal, torch.float32, cells=60).exp()
  torch.testing.assert_close(prior[0, :3], torch.tensor([0.25, 0.25, 0.50]))


def test_two_dark_uniform_magnet_equalizes_legal_actions():
  legal = torch.tensor([[1, 2, 60 + 2, -1]])
  prior = _uniform_log_prior(legal, torch.float32).exp()
  torch.testing.assert_close(prior[0, :3], torch.tensor([1 / 3, 1 / 3, 1 / 3]))


def test_two_dark_terminal_outcome_is_relative_to_acting_seat():
  winner_relative_to_first = torch.tensor([0, 0, 1, -1])
  done = torch.tensor([True, True, True, False])
  relative_first = torch.tensor([0, 1, 1, 0])
  outcomes = two_dark_outcomes(winner_relative_to_first, done, relative_first)
  torch.testing.assert_close(outcomes, torch.tensor([1.0, -1.0, 1.0, 0.0]))


def test_two_dark_td_lambda_uses_same_seat_successors_and_terminal_targets():
  outcomes = torch.tensor([1.0, -1.0, 1.0])
  outcome_probs = torch.tensor([[0.2, 0.6, 0.2], [0.4, 0.2, 0.4], [0.1, 0.4, 0.5]])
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


def test_training_directory_blocks_overwrite_and_concurrent_resume(tmp_path):
  latest = tmp_path / "latest.pt"
  latest.write_bytes(b"stored checkpoint")
  old_snapshot = tmp_path / "checkpoint_1.pt"
  old_snapshot.write_bytes(b"older checkpoint")
  for source in (None, old_snapshot):
    with pytest.raises(ValueError, match="resume its latest.pt"):
      with training_output(tmp_path, source):
        pytest.fail("an existing checkpoint must be protected")
  with training_output(tmp_path, latest):
    with pytest.raises(ValueError, match="cannot lock training output"):
      with training_output(tmp_path, latest):
        pytest.fail("another writer owns the directory")
  with training_output(tmp_path, latest):
    assert latest.read_bytes() == b"stored checkpoint"


def test_training_directory_preserves_metrics_and_reconciles_on_resume(tmp_path):
  metrics = tmp_path / "metrics.jsonl"
  original = b'{"update":1}\n{"update":2}\n{"update":3}\n{"update":'
  metrics.write_bytes(original)
  with pytest.raises(ValueError, match="metrics without latest.pt"):
    with training_output(tmp_path):
      pytest.fail("existing metrics must be protected")
  assert metrics.read_bytes() == original

  latest = tmp_path / "latest.pt"
  latest.touch()
  with training_output(tmp_path, latest):
    reconcile_metrics(metrics, 2)
  assert [json.loads(line)["update"] for line in metrics.read_text().splitlines()] == [1, 2]


def test_two_dark_uses_the_documented_cuda_library(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  monkeypatch.delenv("JUNQI_TWO_CUDA_LIBRARY", raising=False)
  stale = tmp_path / "build-cuda-two-fixed" / "libjunqi_two_cuda_rollout.so"
  stale.parent.mkdir()
  stale.touch()
  default = judge.rollout_library_path(judge.two_dark.RULESET)
  assert default == Path("build-cuda-two/libjunqi_two_cuda_rollout.so")
  monkeypatch.setenv("JUNQI_TWO_CUDA_LIBRARY", str(stale))
  assert judge.rollout_library_path(judge.two_dark.RULESET) == str(stale)
