from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import move_train


class ScriptedBatch:
  """单局裁判替身，复用观测缓冲并按 CUDA 的席位视角报告胜者。"""

  size = 1

  def __init__(self, first, winner, length=3):
    self.first = np.array([first])
    self.length = length
    self.winner = winner
    self.ply = 0
    self.state = torch.zeros((1, 12), dtype=torch.int32)
    self.cells = torch.zeros((1, 60, 8), dtype=torch.int16)
    self.legal = torch.ones((1, 1), dtype=torch.int32)
    self.counts = torch.ones(1, dtype=torch.int32)

  def read(self):
    first = int(self.first[0])
    done = self.ply == self.length
    self.state[0, 2] = self.ply
    self.state[0, 4] = done
    self.state[0, 5] = (self.winner + first) % 2 if done and self.winner >= 0 else -1
    self.state[0, 11] = 0 if done else self.ply % 2
    self.cells[:, :, 1] = -1
    self.cells[:, : 50 - self.ply, 1] = 0
    return {"global": self.state, "cells": self.cells}, self.legal, self.counts

  def step(self, actions):
    assert self.ply < self.length and actions.tolist() == [1]
    self.ply += 1

  def check(self):
    pass


@pytest.fixture(autouse=True)
def choose_only_action(monkeypatch):
  def policy_step(model, observation, legal, counts, mask, device):
    return (
      torch.zeros(1, dtype=torch.long),
      torch.zeros(1),
      torch.tensor([[0.2, 0.5, 0.3]]),
      torch.zeros(1, 1),
    )

  monkeypatch.setattr(move_train, "_policy_step", policy_step)


def _collect(batch, count, decisions, frozen_seat=-1):
  config = SimpleNamespace(max_plies=1000, train_every_per_player=decisions)
  model = torch.nn.Identity()
  frozen = model if frozen_seat >= 0 else None
  segments = []
  for update in range(count):
    segment, _, _, _, final = move_train.collect_segment(
      model, frozen, batch, config, "cpu", batch.first, torch.tensor([frozen_seat]), update
    )
    segments.append(segment)
  return segments, final


def _targets(rollout):
  _, values = move_train._td_lambda_gae(
    rollout["outcomes"],
    rollout["td_outcome_probs"],
    rollout["td_trajectories"],
    rollout["td_game_done"],
    td_lambda=1.0,
    gae_lambda=1.0,
  )
  return values


@pytest.mark.parametrize("first,winner", [(0, 0), (1, 1), (0, -1)])
def test_terminal_targets_match_when_game_ends_on_first_ply_of_next_segment(first, winner):
  whole, final = _collect(ScriptedBatch(first, winner), 1, 2)
  expected = move_train.join_segments(whole, final, 1)
  split, final = _collect(ScriptedBatch(first, winner), 2, 1)
  merged = move_train.join_segments(split, final, 2)

  assert merged["td_game_done"].tolist() == [False, True, True]
  assert merged["td_remaining_pieces"].tolist() == [47, 47, 47]
  assert merged["outcomes"].tolist() == ([0.0, -1.0, 1.0] if winner >= 0 else [0.0] * 3)
  torch.testing.assert_close(_targets(merged), _targets(expected))


def test_frozen_opponent_can_end_an_empty_segment_without_linking_reset_game():
  segments, final = _collect(ScriptedBatch(first=0, winner=0), 2, 1, frozen_seat=0)
  assert len(segments[0]["actions"]) == 1
  assert len(segments[1]["actions"]) == 0
  terminal = move_train.join_segments(segments, final, 2)
  assert terminal["td_game_done"].tolist() == [True]
  torch.testing.assert_close(_targets(terminal), torch.tensor([[1.0, 0.0, 0.0]]))

  restarted, final = _collect(ScriptedBatch(first=1, winner=1), 1, 1, frozen_seat=0)
  merged = move_train.join_segments([*segments, *restarted], final, 3)
  assert merged["td_game_done"].tolist() == [True, False]
  assert merged["td_trajectories"][0] != merged["td_trajectories"][1]
  torch.testing.assert_close(_targets(merged), torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.5, 0.3]]))


@pytest.mark.parametrize(
  "frozen_seat,winner,games,wins,draws",
  [(1, 1, 1, 1, 0), (1, 0, 1, 0, 0), (1, -1, 1, 0, 1), (-1, 1, 0, 0, 0)],
)
def test_opponent_stats_count_each_finished_game_once(frozen_seat, winner, games, wins, draws):
  batch = ScriptedBatch(first=1, winner=winner, length=3)
  config = SimpleNamespace(max_plies=2, train_every_per_player=1)
  model = torch.nn.Identity()
  opponent = model if frozen_seat >= 0 else None

  # 三段依次覆盖尚未结束、本段首手终局、再次读到同一终局。
  for update, expected in enumerate([(0, 0, 0), (games, wins, draws), (0, 0, 0)]):
    _, _, _, stats, _ = move_train.collect_segment(
      model, opponent, batch, config, "cpu", batch.first, torch.tensor([frozen_seat]), update
    )
    assert (stats["opponent_games"], stats["opponent_wins"], stats["opponent_draws"]) == expected
    assert stats["learner_wins"] == expected[0] - expected[1] - expected[2]
