"""Cover the four-dark length cap through the CUDA collector on CPU-backed tensors."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import CELLS, LAYOUT_SIZE, NO_ACTION, QUIET_LIMIT, SEATS, move_train


class ScriptedBatch:
  def __init__(self, terminal_plies, winners, quiet_plies):
    self.terminal_plies = np.asarray(terminal_plies)
    self.winners = np.asarray(winners)
    self.quiet_plies = quiet_plies
    self.first = np.arange(len(winners)) % SEATS
    self.tick = 0
    self.read_ticks = []
    self.observation = {
      "cells": torch.full((len(winners), CELLS, 8), -1, dtype=torch.int16),
      "global": torch.zeros((len(winners), 12), dtype=torch.int32),
    }
    # 单一合法动作落在空格；保留 60 枚棋子供静默和棋扣分使用。
    self.observation["cells"][:, 2:62, 1] = 0
    self.legal = torch.full((len(winners), 1), NO_ACTION, dtype=torch.int32)
    self.counts = torch.zeros(len(winners), dtype=torch.int32)

  def read(self):
    self.read_ticks.append(self.tick)
    plies = np.minimum(self.tick, self.terminal_plies)
    done = self.tick >= self.terminal_plies
    actor = (self.first + plies) % SEATS
    viewer = np.where(done, self.first, actor)
    relative_winner = np.where(done & (self.winners >= 0), (self.winners + viewer) % 2, -1)
    state = self.observation["global"].numpy()
    state[:, 2] = plies
    state[:, 3] = np.where(done, self.quiet_plies, 0)
    state[:, 4] = done
    state[:, 5] = relative_winner
    state[:, 6:10] = 1
    state[:, 11] = (self.first - viewer) % SEATS
    self.legal[:, 0].numpy()[:] = np.where(done, NO_ACTION, 1)
    self.counts.numpy()[:] = ~done
    return self.observation, self.legal, self.counts

  def step(self, actions):
    np.testing.assert_array_equal(
      actions.numpy(), np.where(self.tick >= self.terminal_plies, NO_ACTION, 1)
    )
    self.tick += 1

  def check(self):
    assert self.read_ticks[-1] == self.tick


class MaterialBatch(ScriptedBatch):
  """每一手让行动席看到一组写死的棋种，用来核对 GPU 采样路径的逐步子力跟踪。

  四个 canonical 归属轮流占格，这样没有席位会被当成退场而被清零；棋种只填在本席那些
  格子上，跟真实观测一样——每席只看得见自己的。
  """

  def __init__(self, kinds_by_ply, terminal_ply):
    super().__init__([terminal_ply], [0], [0])
    self.kinds_by_ply = kinds_by_ply
    self.observation["cells"][:, 2:62, 1] = torch.arange(60, dtype=torch.int16) % SEATS

  def read(self):
    cells = self.observation["cells"]
    cells[:, :, 2] = -1
    for index, kind in enumerate(self.kinds_by_ply[min(self.tick, len(self.kinds_by_ply) - 1)]):
      cells[0, 2 + SEATS * index, 2] = kind
    return super().read()


def test_cuda_collection_tracks_each_seats_material_as_its_turn_comes(monkeypatch):
  # 棋种下标：1 排长 2 分、5 旅长 6 分、8 司令 9 分。席 1 在第 5 手丢掉旅长换成排长。
  batch = MaterialBatch([[8], [5], [8], [5], [8], [1], [8], [5], [8]], terminal_ply=8)
  monkeypatch.setattr(move_train, "CudaBatch", lambda *args, **kwargs: batch)
  config = move_train.Config(
    envs=1,
    architecture="ataraxos",
    greedy_fraction=0,
    quiet_draw_penalty=0.5,
    quiet_draw_penalty_basis="remaining-pieces",
    max_plies=800,
    length_penalty_start=500,
    terminal_material=1.0,
  )
  setup = SimpleNamespace(
    sample_layouts=lambda rng, count: np.zeros((count, SEATS, LAYOUT_SIZE), dtype=np.uint8)
  )

  rollout, _stats = move_train.collect_gpu(
    ZeroPolicy(), config, np.random.default_rng(12), torch.device("cpu"), None, setup
  )

  # 开局每席记 114，轮到谁才换成实测值，所以前几手两队差得很开。席 1 第 5 手丢了 4 分，
  # 第 4 手的 +6 到第 5 手就掉成 -10，差额正是那 4 分乘以两队各记一次。
  np.testing.assert_allclose(rollout.material, [-105, -3, -102, -6, 6, -10, 10, -10])


class ZeroPolicy(torch.nn.Module):
  def forward(
    self, observation, legal, *, return_quiet_draw_value=False, return_outcome_logits=False
  ):
    assert return_quiet_draw_value != return_outcome_logits
    assert ("quiet_draw_cap" in observation) == return_quiet_draw_value
    outputs = (
      torch.zeros_like(legal, dtype=torch.float32),
      torch.zeros((len(legal), 3)),
    )
    return (*outputs, torch.zeros(len(legal))) if return_quiet_draw_value else outputs


def test_cuda_collection_caps_after_the_last_step_without_changing_wdl(monkeypatch):
  limit = 800
  batch = ScriptedBatch(
    terminal_plies=[500, 650, 799, 799, 799, 800, 801],
    winners=[0, 1, 0, -1, -1, 0, -1],
    quiet_plies=[0, 0, 0, QUIET_LIMIT, 4, 0, 0],
  )
  monkeypatch.setattr(move_train, "CudaBatch", lambda *args, **kwargs: batch)
  config = move_train.Config(
    envs=len(batch.winners),
    architecture="ataraxos",
    greedy_fraction=0,
    quiet_draw_penalty=0.5,
    quiet_draw_penalty_basis="remaining-pieces",
    max_plies=limit,
    length_penalty_start=500,
  )
  setup = SimpleNamespace(
    sample_layouts=lambda rng, count: np.zeros((count, SEATS, LAYOUT_SIZE), dtype=np.uint8)
  )
  rollout, stats = move_train.collect_gpu(
    ZeroPolicy(), config, np.random.default_rng(12), torch.device("cpu"), None, setup
  )

  # 一局恰好在第 800 手分胜负，另一局仍在进行。两局都计入截断。
  assert batch.tick == limit
  assert batch.read_ticks == list(range(limit + 1))
  assert rollout.frame_lengths[-1] == 2
  assert stats["length_cutoffs"] == 2
  assert stats["draws"] == 2
  assert stats["quiet_draws"] == stats["zero_collision_quiet_draws"] == 1
  assert stats["quiet_draw_remaining_pieces"] == 60
  assert stats["plies"] == stats["samples"] == sum(np.minimum(batch.terminal_plies, limit))

  environment, actor = np.divmod(rollout.trajectories, SEATS)
  winners = batch.winners[environment]
  authentic_win = (environment < 3) & (actor % 2 == winners)
  authentic_loss = (environment < 3) & (actor % 2 != winners)
  expected_labels = authentic_win.astype(np.float32) - authentic_loss
  np.testing.assert_array_equal(rollout.targets, expected_labels)
  expected_returns = np.where(
    authentic_win,
    1 - (batch.terminal_plies[environment] - 500) / 150,
    np.select(
      [authentic_loss | (environment >= 5), environment == 3, environment == 4],
      [-1, -1 + 0.7 / 300, -299 / 300],
    ),
  )
  np.testing.assert_allclose(rollout.terminal_returns, expected_returns, atol=1e-7)
  assert rollout.obs["global"][:, 2].max() == limit - 1

  advantage, value_targets, penalty_targets = move_train.ataraxos_returns(rollout, 0.5)
  last_rows = np.unique(rollout.trajectories[::-1], return_index=True)[1]
  last_rows = len(rollout) - 1 - last_rows
  np.testing.assert_array_equal(
    value_targets[last_rows], np.eye(3)[expected_labels[last_rows].astype(int) + 1]
  )
  np.testing.assert_allclose(value_targets.sum(axis=1), 1, atol=5e-7)
  np.testing.assert_allclose(
    penalty_targets[last_rows], 2 * (expected_labels - expected_returns)[last_rows], atol=1e-6
  )
  np.testing.assert_allclose(advantage[last_rows], expected_returns[last_rows], atol=1e-7)


@pytest.mark.parametrize("penalty, limit", [(0.0, 0), (0.0, 3), (0.5, 0)])
def test_cuda_optional_penalties_use_only_the_required_head(monkeypatch, penalty, limit):
  batch = ScriptedBatch([2, 4], [-1, 0], [QUIET_LIMIT, 0])
  # 动作 1 落在已有棋子上，第一局两次交战后离目标五次还差三次。
  batch.observation["cells"][:, 1, 1] = 1
  monkeypatch.setattr(move_train, "CudaBatch", lambda *args, **kwargs: batch)
  config = move_train.Config(
    envs=2,
    architecture="ataraxos",
    greedy_fraction=0,
    quiet_draw_penalty=penalty,
    quiet_draw_collision_limit=5,
    max_plies=limit,
    length_penalty_start=1,
  )
  setup = SimpleNamespace(sample_layouts=lambda rng, n: np.zeros((n, SEATS, LAYOUT_SIZE), np.uint8))
  rollout, stats = move_train.collect_gpu(
    ZeroPolicy(), config, np.random.default_rng(8), "cpu", None, setup
  )
  assert stats["draws"] == 1
  assert rollout.outcome_probs.shape == (len(rollout), 3)
  if config.reward_penalty_scale:
    assert stats["quiet_draw_deficit"] == 3
    assert stats["collisions"] == 2 + min(limit or 4, 4)
    np.testing.assert_allclose(rollout.obs["quiet_draw_cap"], 1 - rollout.obs["global"][:, 2] / 5)
    expected = (rollout.trajectories // SEATS == 0) * (0.6 if penalty else 0)
    np.testing.assert_allclose(rollout.quiet_draw_fraction, expected)
  else:
    assert "quiet_draw_cap" not in rollout.obs and "collisions" not in stats
  if limit:
    assert stats["length_cutoffs"] == 1
    np.testing.assert_array_equal(rollout.terminal_returns[rollout.trajectories // SEATS == 1], -1)
