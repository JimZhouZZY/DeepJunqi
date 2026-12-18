import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from junqi import (
  CELLS,
  PASS_ACTION,
  QUIET_LIMIT,
  RULESET,
  SEATS,
  checkpoint,
  judge,
  move_train,
  rewards,
)
from junqi.agent import make_move_network, subset_legal
from junqi.move_train import (
  Config,
  ataraxos_returns,
  resolved_config,
  run,
  source_uniform_log_prior,
  visible_device_index,
)


class VisibleDeviceTests(unittest.TestCase):
  def test_ranks_spread_over_the_cards_that_are_visible(self):
    """卡够时一人一张；卡少时按可见卡数取模，几个 rank 共用一张。"""
    for count, expected in (
      (8, [0, 1, 2, 3, 4, 5, 6, 7]),
      (4, [0, 1, 2, 3, 0, 1, 2, 3]),
      (1, [0] * 8),
    ):
      with patch("torch.cuda.device_count", return_value=count):
        self.assertEqual([visible_device_index(rank) for rank in range(8)], expected)

  def test_every_card_carries_the_same_number_of_ranks(self):
    """收窄到整除的张数时负载必须均分，否则某张卡会先爆显存。"""
    for count in (1, 2, 4, 8):
      with patch("torch.cuda.device_count", return_value=count):
        loads = [0] * count
        for rank in range(8):
          loads[visible_device_index(rank)] += 1
        self.assertEqual(set(loads), {8 // count})

  def test_no_visible_card_is_an_error_not_a_silent_zero(self):
    with patch("torch.cuda.device_count", return_value=0):
      with self.assertRaises(ValueError):
        visible_device_index(0)


class TrainingTests(unittest.TestCase):
  def test_orphaned_output_is_rejected_before_writing_weights(self):
    with TemporaryDirectory() as tmp:
      output = Path(tmp)
      for filename in ("metrics.jsonl", "checkpoint_0093.pt", "initial.pt"):
        with self.subTest(filename=filename):
          old = output / filename
          old.write_bytes(b"old run")
          with self.assertRaisesRegex(ValueError, "output contains"):
            move_train.main(["--output-dir", tmp])
          self.assertEqual(old.read_bytes(), b"old run")
          self.assertFalse((output / "latest.pt").exists())
          old.unlink()
      with checkpoint.training_output(output):
        with self.assertRaisesRegex(ValueError, "cannot lock"):
          move_train.main(["--output-dir", tmp])

  def test_frozen_results_use_opponent_perspective_on_either_team(self):
    teams = np.array([0, 1, 1, 0, 1])
    winners = np.array([0, 1, 0, -1, -1])
    cutoffs = np.array([False, False, False, False, True])
    self.assertEqual(move_train._opponent_results(winners, teams, cutoffs), (5, 2, 1, 1, 1))

  def test_pass_prior_normalizes_and_keeps_a_small_discretionary_weight(self):
    legal = torch.tensor([[1, CELLS + 1, PASS_ACTION], [PASS_ACTION, -1, -1]])
    quota = torch.full((2, SEATS), 5, dtype=torch.uint8)
    before = source_uniform_log_prior(legal[:1, :2], torch.float32)
    prior = source_uniform_log_prior(legal, torch.float32, pass_remaining=quota)
    mass = prior.exp().masked_fill(legal < 0, 0)
    torch.testing.assert_close(mass.sum(dim=1), torch.ones(2))
    torch.testing.assert_close(prior[0, :2] - prior[0, 0], before[0] - before[0, 0])
    torch.testing.assert_close(mass[0, 2] / mass[0, 0], torch.tensor(0.01))
    self.assertEqual(mass[1, 0].item(), 1)

  def test_cpu_ppo_trains_passes_and_resumes_the_learned_policy(self):
    from argparse import Namespace

    def always_pass(logits, legal, *, logprobs=None):
      index = (legal == PASS_ACTION).long().argmax(dim=1, keepdim=True)
      action = legal.gather(1, index)
      self.assertTrue(torch.all(action == PASS_ACTION))
      if logprobs is None:
        logprobs = logits.log_softmax(dim=1)
      return action[:, 0], index[:, 0], logprobs.gather(1, index)[:, 0]

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=1,
        max_seconds=None,
        checkpoint_every=1,
        snapshot_weights_only=True,
        device="cpu",
        threads=1,
        envs=1,
        architecture="ataraxos",
        width=8,
        history_limit=4,
        transformer_depth=1,
        transformer_heads=2,
        greedy_fraction=0.0,
        quiet_draw_penalty=0.5,
        quiet_draw_penalty_basis="remaining-pieces",
        max_plies=20,
        length_penalty_start=10,
        allow_pass=True,
        minibatch=32,
        seed=27,
      )
      with patch.object(move_train, "sample_actions", side_effect=always_pass):
        run(args)
        args.resume = output / "latest.pt"
        saved = checkpoint.read_checkpoint(args.resume)
        self.assertTrue(any(torch.count_nonzero(x) for x in saved["pass_policy"].values()))
        run(args)
      saved = checkpoint.read_checkpoint(args.resume)
      self.assertTrue(saved["config"]["allow_pass"])
      self.assertEqual(saved["update"], 2)
      snapshot = checkpoint.read_checkpoint(output / "checkpoint_0002.pt", inference=True)
      self.assertIn("pass_policy", snapshot)
      self.assertFalse(any(key.startswith("pass_policy.") for key in snapshot["model"]))
      rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
      for row in rows:
        self.assertEqual(row["plies"], 19)
        self.assertEqual(row["pass_actions"], 19)
        self.assertEqual(row["pass_limit_eliminations"], 3)
        self.assertEqual(row["collisions"], 0)

  def test_ataraxos_fresh_history_default_and_explicit_limit(self):
    command = ["move_train", "--output-dir", "unused", "--architecture", "ataraxos"]
    for overrides, expected in (([], 64), (["--history-limit", "128"], 128)):
      with patch.object(sys, "argv", command + overrides):
        config = resolved_config(move_train.parse_args(), saved=None)
      self.assertEqual(config.history_limit, expected)
      self.assertTrue(config.use_capture_counts)
    with patch.object(sys, "argv", command + ["--no-capture-counts"]):
      self.assertFalse(resolved_config(move_train.parse_args(), saved=None).use_capture_counts)

  def test_teacher_keeps_inventory_while_learner_stores_only_model_inputs(self):
    def teacher(obs, ids, offsets, rng):
      self.assertEqual(obs["remaining_inventory"].shape, (1, 4, 12))
      self.assertIn("capture_counts", obs)
      return ids[offsets[:-1]]

    for use_counts in (False, True):
      with self.subTest(use_counts=use_counts):
        config = Config(
          envs=1, architecture="ataraxos", greedy_fraction=0, use_capture_counts=use_counts
        )
        rollout, _ = move_train.collect(
          torch.nn.Identity(),
          config,
          np.random.default_rng(73),
          "cpu",
          imitation=True,
          teacher=teacher,
        )
        self.assertGreater(len(rollout), 0)
        self.assertNotIn("remaining_inventory", rollout.obs)
        self.assertEqual("capture_counts" in rollout.obs, use_counts)

  def test_team_targets_are_from_acting_seat_even_if_eliminated(self):
    # Seat 2 could already be eliminated by game 0's final move. Its earlier
    # decisions have the same target as seat 0's, since their team won.
    winners = np.array([0, 1, -1])
    env = np.array([0, 0, 0, 1, 1, 2])
    seats = np.array([0, 1, 2, 3, 2, 1])
    np.testing.assert_array_equal(
      rewards.four_dark_outcomes(winners[env], seats), [1, -1, 1, 1, -1, 0]
    )

  def test_subset_legal_reorders_rows_without_shifting_local_action_indices(self):
    ids = np.arange(5, dtype=np.int32)
    packed, offsets = subset_legal(ids, np.array([0, 2, 2, 5]), np.array([2, 1, 0, 2]))
    np.testing.assert_array_equal(packed, [2, 3, 4, 0, 1, 2, 3, 4])
    np.testing.assert_array_equal(offsets, [0, 3, 3, 5, 8])

  def test_damping_prior_gives_each_movable_piece_equal_mass(self):
    actions = torch.tensor([[1, 2, CELLS + 2, -1]])
    prior = source_uniform_log_prior(actions, torch.float32).exp()
    torch.testing.assert_close(prior[0, :3], torch.tensor([0.25, 0.25, 0.50]))

  def test_ataraxos_returns_follow_the_next_decision_of_the_same_seat(self):
    from types import SimpleNamespace

    rollout = SimpleNamespace(
      targets=np.array([1, -1, 1, 1], dtype=np.float32),
      trajectories=np.array([0, 1, 2, 0]),
      outcome_probs=np.array(
        [[0.2, 0.6, 0.2], [0.4, 0.2, 0.4], [0.3, 0.4, 0.3], [0.1, 0.4, 0.5]],
        dtype=np.float32,
      ),
    )
    advantage, value = ataraxos_returns(rollout)
    np.testing.assert_allclose(advantage, [0.7, -1, 1, 0.6], atol=1e-6)
    np.testing.assert_allclose(
      value, [[0.02, 0.08, 0.9], [1, 0, 0], [0, 0, 1], [0, 0, 1]], atol=1e-6
    )

  def test_simultaneous_elimination_at_quiet_limit_has_no_training_penalty(self):
    state = np.zeros((3, 12), dtype=np.int32)
    state[:, 3:6] = [QUIET_LIMIT, 1, -1]
    state[0, 6:10] = 1
    state[2, 4] = 0
    np.testing.assert_array_equal(move_train._quiet_draw_mask(state), [True, False, False])

  def test_quiet_draw_returns_penalize_both_teams_without_changing_draw_label(self):
    from types import SimpleNamespace

    rollout = SimpleNamespace(
      targets=np.zeros(4, dtype=np.float32),
      trajectories=np.array([0, 1, 4, 0]),
      frame_lengths=[1, 2, 1],
      outcome_probs=np.tile(np.array([0.2, 0.6, 0.2], dtype=np.float32), (4, 1)),
      quiet_draw_prediction=np.array([0.1, 0.3, 0.0, 0.2], dtype=np.float32),
      quiet_draw_fraction=np.array([0.8, 0.8, 0.0, 0.8], dtype=np.float32),
    )
    advantage, value, quiet = ataraxos_returns(rollout, 0.5)
    np.testing.assert_allclose(advantage, [-0.2, -0.25, 0, -0.3], atol=1e-6)
    np.testing.assert_allclose(
      value, [[0.04, 0.92, 0.04], [0, 1, 0], [0, 1, 0], [0, 1, 0]], atol=1e-6
    )
    np.testing.assert_allclose(quiet, [0.68, 0.8, 0, 0.8], atol=1e-6)

  def test_material_delta_lands_on_the_move_that_hung_the_piece(self):
    """子力账记在放子那一手，不是记在子被吃掉之后的那一手。"""
    rollout = SimpleNamespace(
      targets=np.ones(3, dtype=np.float32),
      trajectories=np.zeros(3, dtype=np.intp),
      frame_lengths=[1, 1, 1],
      outcome_probs=np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1)),
      # 第 0 次决策把旅长放到对家司令旁，第 1 次决策时它已经没了：子力差掉 6 分。
      material=np.array([0.0, -6.0, -6.0], dtype=np.float32),
    )

    advantage, _value = ataraxos_returns(rollout, terminal_material=0.2)

    charge = 6 * 0.2 / rewards.FOUR_DARK_TEAM_WORTH
    np.testing.assert_allclose(advantage, [-charge, 0.0, 0.0], atol=1e-7)

  def test_material_charge_decays_by_half_for_each_decision_in_between(self):
    """丢子隔了一次自己的决策才发生时，前一手按 0.5 分摊——这就是自举递推的衰减。"""
    rollout = SimpleNamespace(
      targets=np.ones(3, dtype=np.float32),
      trajectories=np.zeros(3, dtype=np.intp),
      frame_lengths=[1, 1, 1],
      outcome_probs=np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1)),
      # 这次子力在第 1 次与第 2 次决策之间才掉，第 0 次决策只分到一半。
      material=np.array([0.0, 0.0, -6.0], dtype=np.float32),
    )

    advantage, _value = ataraxos_returns(rollout, terminal_material=0.2)

    charge = 6 * 0.2 / rewards.FOUR_DARK_TEAM_WORTH
    np.testing.assert_allclose(advantage, [-charge / 2, -charge, 0.0], atol=1e-7)

  def test_material_term_is_off_by_default(self):
    rollout = SimpleNamespace(
      targets=np.ones(2, dtype=np.float32),
      trajectories=np.zeros(2, dtype=np.intp),
      frame_lengths=[1, 1],
      outcome_probs=np.tile(np.array([0, 0, 1], dtype=np.float32), (2, 1)),
      material=np.array([0.0, -50.0], dtype=np.float32),
    )

    advantage, _value = ataraxos_returns(rollout)

    np.testing.assert_allclose(advantage, [0.0, 0.0], atol=1e-7)

  def test_seat_worth_follows_the_canonical_frame_and_clears_eliminated_seats(self):
    """canonical 归属栏 k 是绝对席位 (行动席 + k) % SEATS；没有棋子的席位子力归零。"""
    cells = np.full((1, CELLS, 3), -1, dtype=np.int16)
    # 行动席 1 自己还有司令和工兵；归属栏 1（绝对席 2）已经空了，归属栏 2、3 还在。
    cells[0, 0, 1], cells[0, 0, 2] = 0, 8
    cells[0, 1, 1], cells[0, 1, 2] = 0, 0
    cells[0, 2, 1] = 2
    cells[0, 3, 1] = 3
    seat_worth = np.full((1, SEATS), 114.0, dtype=np.float32)

    move_train._update_seat_worth(seat_worth, np.array([0]), np.array([1]), cells)

    np.testing.assert_allclose(seat_worth[0], [114.0, 12.0, 0.0, 114.0])
    # 席 1 的队友是席 3，对家是席 0 和席 2。
    material = move_train._team_material(seat_worth, np.array([0]), np.array([1]))
    np.testing.assert_allclose(material, [12.0 + 114.0 - 114.0 - 0.0])

  def test_headquarters_pieces_are_written_off_when_their_material_is_zero(self):
    """大本营是单向的，进去的子再也出不来；记零就是把它当成已经丢了。"""
    headquarters = rewards.FOUR_DARK_HEADQUARTERS
    # 本席的司令蹲在自己的大本营，工兵蹲在下家的大本营，另有一个军长在普通格上。
    cells = np.full((1, CELLS, 3), -1, dtype=np.int16)
    for cell, kind in ((headquarters[0], 8), (headquarters[2], 0), (5, 7)):
      cells[0, cell, 1], cells[0, cell, 2] = 0, kind

    seat_worth = np.full((1, SEATS), 114.0, dtype=np.float32)
    move_train._update_seat_worth(seat_worth, np.array([0]), np.array([0]), cells)
    self.assertAlmostEqual(float(seat_worth[0, 0]), 9.0 + 3.0 + 8.0)

    move_train._update_seat_worth(seat_worth, np.array([0]), np.array([0]), cells, 0.0)
    # 两个大本营里的子一并划掉，不论那是谁家的大本营，只剩普通格上的军长。
    self.assertAlmostEqual(float(seat_worth[0, 0]), 8.0)

  def test_walking_into_a_headquarters_is_charged_on_that_very_move(self):
    """记零之后，把子走进大本营与送掉它扣得一样多，而它后来被吃不再扣第二次。"""
    headquarters = int(rewards.FOUR_DARK_HEADQUARTERS[0])

    def observation(cell):
      cells = np.full((1, CELLS, 3), -1, dtype=np.int16)
      if cell is not None:
        cells[0, cell, 1], cells[0, cell, 2] = 0, 8
      return cells

    worth = []
    seat_worth = np.zeros((1, SEATS), dtype=np.float32)
    for cell in (5, headquarters, None):
      move_train._update_seat_worth(
        seat_worth, np.array([0]), np.array([0]), observation(cell), 0.0
      )
      worth.append(float(seat_worth[0, 0]))

    # 走进大本营那一手当场扣满司令的 9 分，之后被吃的那一手再扣零。
    self.assertEqual(worth, [9.0, 0.0, 0.0])

  def test_tracked_seat_worth_matches_the_judge_each_time_a_seat_moves(self):
    """采样器只看得到行动席自己的棋种；每席轮到时记下的子力应当与裁判的真值相等。"""
    games = [
      judge.game_from_layouts(judge.random_layouts(seed), first=seed % SEATS) for seed in range(3)
    ]
    batch = judge.batch_from_games(games)
    seat_worth = np.full((3, SEATS), rewards.FOUR_DARK_TEAM_WORTH / 2, dtype=np.float32)
    rng = np.random.default_rng(7)

    for _ in range(5 * SEATS):
      obs = batch.observe(history_limit=1, canonical=True)
      boards = [np.asarray(judge.snapshot_at(batch, i)["board"]) for i in range(3)]
      acting = np.array([int(judge.snapshot_at(batch, i)["turn"]) for i in range(3)])
      move_train._update_seat_worth(seat_worth, np.arange(3), acting, obs["cells"])
      for index, board in enumerate(boards):
        # 刚轮到的这一席是本步唯一刷新过的，它必须与真值相等——归属栏的映射错了这里就对不上。
        seat = int(acting[index])
        kinds = np.where(board[:, 0] == seat, board[:, 1], -1)
        self.assertAlmostEqual(
          float(rewards.four_dark_seat_worth(kinds)), float(seat_worth[index, seat]), places=4
        )
        # 退场的席位要清零，还在盘上的席位不能被误清。
        for other in range(SEATS):
          alive = bool((board[:, 0] == other).any())
          self.assertEqual(alive, bool(seat_worth[index, other]))
      ids, offsets = batch.legal_actions(canonical=True)
      actions = np.array(
        [ids[offsets[i] + rng.integers(offsets[i + 1] - offsets[i])] for i in range(3)],
        dtype=np.int32,
      )
      batch.step(actions, canonical=True)

  def test_length_reward_decay_and_hard_limit(self):
    plies = np.array([499, 500, 501, 650, 799, 800, 801])
    for base, expected in (
      (1, [1, 1, 149 / 150, 0, -149 / 150, -1, -1]),
      (0, [0, 0, -1 / 300, -0.5, -299 / 300, -1, -1]),
      (-1, [-1] * len(plies)),
      (-0.3, [-0.3, -0.3, -0.3 - 0.7 / 300, -0.65, -1 + 0.7 / 300, -1, -1]),
    ):
      with self.subTest(base=base):
        values = rewards.four_dark_terminal_reward(
          np.full(len(plies), base, dtype=np.float32),
          0,
          0,
          plies=plies,
          length_penalty_start=500,
          max_plies=800,
        )
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-7)

  def test_flat_length_penalty_keeps_the_win_loss_gap(self):
    """平摊口径下胜负差与棋局长度无关；旧口径会把它压到零。"""
    plies = np.array([500, 650, 800])
    kinds = {}
    for name, length_penalty in (("旧", 0.0), ("平摊", 0.4)):
      kinds[name] = {
        base: rewards.four_dark_terminal_reward(
          np.full(len(plies), base, dtype=np.float32),
          0,
          0,
          plies=plies,
          length_penalty_start=500,
          max_plies=800,
          length_penalty=length_penalty,
        )
        for base in (1.0, 0.0, -1.0)
      }
    old, flat = kinds["旧"], kinds["平摊"]
    np.testing.assert_allclose(old[1.0] - old[-1.0], [2, 1, 0], atol=1e-6)
    np.testing.assert_allclose(flat[1.0] - flat[-1.0], [2, 2, 2], atol=1e-6)
    # 旧口径负方一分不扣，平摊口径两边同扣，拖延对落后一方同样昂贵。
    np.testing.assert_allclose(old[-1.0], [-1, -1, -1], atol=1e-6)
    np.testing.assert_allclose(flat[-1.0], [-1, -1.2, -1.4], atol=1e-6)
    np.testing.assert_allclose(flat[1.0], [1, 0.8, 0.6], atol=1e-6)

  def test_length_penalty_keeps_the_quiet_draw_deduction(self):
    """静默和棋罚分仍然先扣，长度罚分叠在它上面。"""
    values = rewards.four_dark_terminal_reward(
      np.zeros(2, dtype=np.float32),
      np.array([0.2, 0.2], dtype=np.float32),
      0.5,
      plies=np.array([500, 800]),
      length_penalty_start=500,
      max_plies=800,
      length_penalty=0.4,
    )
    np.testing.assert_allclose(values, [-0.1, -0.5], atol=1e-6)

  def test_length_penalty_needs_a_ply_limit(self):
    with self.assertRaisesRegex(ValueError, "length penalty requires"):
      move_train.validate_config(Config(length_penalty=0.4), SimpleNamespace(device="cpu"))
    with self.assertRaisesRegex(ValueError, "length penalty must be"):
      move_train.validate_config(
        Config(length_penalty=1.5, max_plies=800), SimpleNamespace(device="cpu")
      )

  def test_opening_weighting_reduces_to_a_plain_mean_when_it_is_off(self):
    logprobs = torch.tensor([-0.5, -1.5, -2.5, -3.5])
    obs = {"global": torch.tensor([[0, 0, 3], [0, 0, 9], [0, 0, 40], [0, 0, 300]])}
    for config in (Config(), Config(opening_plies=20), Config(opening_weight=1.0)):
      with self.subTest(plies=config.opening_plies, weight=config.opening_weight):
        self.assertAlmostEqual(
          float(move_train._supervision_mean(logprobs, obs, config)), float(logprobs.mean())
        )

  def test_opening_weighting_charges_the_first_plies_more(self):
    logprobs = torch.tensor([-0.5, -1.5, -2.5, -3.5])
    obs = {"global": torch.tensor([[0, 0, 3], [0, 0, 19], [0, 0, 20], [0, 0, 300]])}
    config = Config(opening_plies=20, opening_weight=4.0)
    # 手数 3 和 19 在开局里，20 已经不是；权重 4、4、1、1，和为 10。
    expected = (4 * -0.5 + 4 * -1.5 + -2.5 + -3.5) / 10
    self.assertAlmostEqual(
      float(move_train._supervision_mean(logprobs, obs, config)), expected, places=6
    )
    # 归一让加权平均留在被加权样本的区间内，λ 的含义因此不随权重漂移。
    self.assertGreater(expected, float(logprobs.min()))
    self.assertLess(expected, float(logprobs.max()))

  def test_opening_weighting_needs_both_knobs(self):
    for config in (Config(opening_weight=4.0), Config(opening_plies=20, opening_weight=1.0)):
      with self.subTest(plies=config.opening_plies, weight=config.opening_weight):
        with self.assertRaisesRegex(ValueError, "opening weighting needs both"):
          move_train.validate_config(config, SimpleNamespace(device="cpu"))
    with self.assertRaisesRegex(ValueError, "opening weight must be at least 1"):
      move_train.validate_config(
        Config(opening_plies=20, opening_weight=0.5), SimpleNamespace(device="cpu")
      )

  def test_opponent_pieces_normalises_by_one_team(self):
    """对方余子按一队的开局兵力归一，和全盘余子口径同量级。"""
    np.testing.assert_allclose(
      rewards.four_dark_quiet_fraction(np.array([50.0, 25.0, 0.0]), "opponent-pieces", 10),
      [1.0, 0.5, 0.0],
    )
    # 两队各扣对方的那一半，平均下来与全盘余子除以开局总数相同。
    mine, theirs = 14.0, 13.0
    both = rewards.four_dark_quiet_fraction(np.array([theirs, mine]), "opponent-pieces", 10).mean()
    whole = rewards.four_dark_quiet_fraction(np.array([mine + theirs]), "remaining-pieces", 10)
    np.testing.assert_allclose(both, whole)

  def test_terminal_team_pieces_maps_canonical_seats_to_absolute_teams(self):
    """canonical 把行动席转到 0，旋转保奇偶，所以靠行动席的队别就能对回绝对队别。"""
    owner = np.full((2, 12), -1, dtype=np.int16)
    owner[0, :3] = 0
    owner[0, 3:5] = 2
    owner[0, 5:9] = 1
    owner[0, 9] = 3
    owner[1, :4] = 0
    owner[1, 4:6] = 2
    owner[1, 6:8] = 3
    state = np.zeros((2, 12), dtype=np.int32)
    first = np.array([0, 1])
    pieces = move_train._terminal_team_pieces(owner, state, first)
    # 第一局行动席 0（偶队），第二局行动席 1（奇队），同一组 canonical 计数换了列。
    np.testing.assert_array_equal(pieces, [[5, 5], [2, 6]])

  def test_opponent_pieces_penalty_charges_each_seat_its_rivals(self):
    config = Config(
      quiet_draw_penalty=0.5,
      quiet_draw_penalty_basis="opponent-pieces",
      max_plies=800,
      length_penalty_start=500,
    )
    finish = np.zeros((2, 12), dtype=np.int32)
    finish[:, 2] = 400
    rollout = move_train.Rollout()
    environments = np.arange(2)
    for seat in range(4):
      rollout.add(
        {},
        np.zeros(2, dtype=np.int32),
        np.arange(3),
        environments,
        np.full(2, seat),
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.float32),
        outcome_probs=np.tile(np.array([0, 1, 0, 0], dtype=np.float32), (2, 1)),
      )
    # 每局两列：第 0 队剩 0.2、第 1 队剩 0.5（已归一的比例）。
    fraction = np.array([[0.2, 0.5], [0.1, 0.4]], dtype=np.float32)
    rollout.finish(np.array([-1, -1]), fraction, finish_plies=finish[:, 2], config=config)
    # 0、2 席属第 0 队，扣的是第 1 队那一列；1、3 席反过来。
    np.testing.assert_allclose(
      rollout.quiet_draw_fraction.reshape(4, -1),
      [[0.5, 0.4], [0.2, 0.1], [0.5, 0.4], [0.2, 0.1]],
    )
    np.testing.assert_allclose(
      rollout.terminal_returns.reshape(4, -1),
      [[-0.25, -0.2], [-0.1, -0.05], [-0.25, -0.2], [-0.1, -0.05]],
      atol=1e-7,
    )

  def test_opponent_pieces_cap_counts_only_the_rival_seats(self):
    cells = np.zeros((2, CELLS, 2), dtype=np.int32)
    cells[:, :, 1] = -1
    cells[0, :6, 1] = [0, 2, 1, 3, 1, 0]  # 对家 1 和 3 共三枚
    cells[1, :4, 1] = [1, 1, 1, 2]  # 对家三枚
    config = Config(quiet_draw_penalty_basis="opponent-pieces")
    np.testing.assert_allclose(move_train._penalty_cap(config, cells, None), [3 / 50, 3 / 50])
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for device in devices:
      with self.subTest(device=device):
        tensor = torch.as_tensor(cells, device=device)
        np.testing.assert_allclose(
          move_train._penalty_cap(config, tensor, None).cpu().numpy(), [3 / 50, 3 / 50]
        )

  def test_an_unknown_penalty_basis_is_refused(self):
    with self.assertRaisesRegex(ValueError, "quiet-draw penalty basis must be"):
      move_train.validate_config(
        Config(quiet_draw_penalty_basis="material-lead"), SimpleNamespace(device="cpu")
      )

  def test_quiet_penalty_cap_on_numpy_and_torch(self):
    collisions = np.array([0, 3, 10, 17], dtype=np.int32)
    pieces = np.array([100, 50, 20, 0], dtype=np.int32)
    cells = np.zeros((4, CELLS, 2), dtype=np.int32)
    cells[:, :, 1] = np.where(np.arange(CELLS) < pieces[:, None], 0, -1)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for basis, expected in (("collisions", [1, 0.7, 0, 0]), ("remaining-pieces", [1, 0.5, 0.2, 0])):
      config = Config(quiet_draw_penalty_basis=basis, quiet_draw_collision_limit=10)
      np.testing.assert_allclose(move_train._penalty_cap(config, cells, collisions), expected)
      for device in devices:
        with self.subTest(basis=basis, device=device):
          cap = move_train._penalty_cap(
            config, torch.from_numpy(cells).to(device), torch.from_numpy(collisions).to(device)
          )
          torch.testing.assert_close(
            cap, torch.tensor(expected, device=device, dtype=torch.float32)
          )

  def test_length_cutoff_overrides_same_ply_win_for_every_seat(self):
    # Even a seat that last acted much earlier receives its team's real terminal reward.
    config = Config(max_plies=800, quiet_draw_penalty=0.5)
    finish = np.zeros((5, 12), dtype=np.int32)
    finish[:, 2] = [725, 550, 760, 800, 800]
    finish[:, 4] = [1, 1, 1, 0, 1]
    finish[:, 5] = [0, -1, -1, -1, 1]
    first = np.array([1, 0, 2, 3, 0])
    legacy_winner, legacy_capped = move_train._terminal_results(finish, first, Config())
    np.testing.assert_array_equal(legacy_winner, [1, -1, -1, -1, 1])
    self.assertFalse(legacy_capped.any())
    winner, capped = move_train._terminal_results(finish, first, config)
    np.testing.assert_array_equal(capped, [False, False, False, True, True])
    np.testing.assert_array_equal(winner, [1, -1, -1, -1, -1])

    rollout = move_train.Rollout()
    environments = np.arange(len(finish))
    for seat in range(4):
      rollout.add(
        {},
        np.zeros(len(finish), dtype=np.int32),
        np.arange(len(finish) + 1),
        environments,
        np.full(len(finish), seat),
        np.zeros(len(finish), dtype=np.int32),
        np.zeros(len(finish), dtype=np.float32),
        outcome_probs=np.tile(np.array([0, 1, 0, 0], dtype=np.float32), (len(finish), 1)),
      )
    rollout.finish(
      winner,
      np.array([0, 0, 0.6, 0, 0], dtype=np.float32),
      finish_plies=finish[:, 2],
      config=config,
    )
    expected = [[reward, -1 / 6, -0.3 - 0.7 * 260 / 300, -1, -1] for reward in (-1, -0.5, -1, -0.5)]
    np.testing.assert_allclose(rollout.terminal_returns.reshape(4, -1), expected)
    np.testing.assert_array_equal(rollout.targets.reshape(4, -1)[:, 1:], 0)
    advantage, value, penalty = ataraxos_returns(rollout, config.quiet_draw_penalty)
    np.testing.assert_allclose(advantage, rollout.terminal_returns)
    np.testing.assert_array_equal(value, np.eye(3)[rollout.targets.astype(int) + 1])
    np.testing.assert_allclose(
      penalty.reshape(4, -1)[:, 2:], [[2 * (0.3 + 0.7 * 260 / 300), 2, 2]] * 4
    )

  def test_length_limited_cpu_training_can_resume_without_new_actions(self):
    from argparse import Namespace

    collect = move_train.collect

    def check_rollout(*args, **kwargs):
      rollout, stats = collect(*args, **kwargs)
      self.assertTrue(np.all((0 <= rollout.ids) & (rollout.ids < CELLS * CELLS)))
      np.testing.assert_array_equal(rollout.terminal_returns, -1)
      return rollout, stats

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=1,
        max_seconds=None,
        checkpoint_every=1,
        device="cpu",
        threads=1,
        envs=2,
        architecture="ataraxos",
        width=8,
        history_limit=4,
        transformer_depth=1,
        transformer_heads=2,
        greedy_fraction=0.0,
        quiet_draw_penalty=0.5,
        quiet_draw_penalty_basis="remaining-pieces",
        max_plies=4,
        length_penalty_start=1,
        minibatch=16,
        seed=23,
      )
      with patch.object(move_train, "collect", side_effect=check_rollout) as collected:
        run(args)
        args.resume = output / "latest.pt"
        args.max_plies = args.length_penalty_start = None
        run(args)
      self.assertEqual(collected.call_count, 2)
      saved = checkpoint.read_checkpoint(args.resume)
      self.assertEqual(saved["update"], 2)
      self.assertEqual(saved["config"]["max_plies"], 4)
      self.assertEqual(saved["config"]["length_penalty_start"], 1)
      rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
      self.assertEqual([row["total_plies"] for row in rows], [8, 16])
      for row in rows:
        self.assertEqual((row["length_cutoffs"], row["draws"], row["quiet_draws"]), (2, 0, 0))
        self.assertEqual(row["samples"], 8)

  def test_quiet_draw_training_checkpoint_can_resume_and_load_as_policy(self):
    from argparse import Namespace

    from junqi.agent import make_policy

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=1,
        max_seconds=None,
        checkpoint_every=1,
        snapshot_weights_only=True,
        device="cpu",
        threads=1,
        envs=2,
        architecture="ataraxos",
        width=8,
        history_limit=4,
        transformer_depth=1,
        transformer_heads=2,
        greedy_fraction=0.0,
        quiet_draw_penalty=0.5,
        quiet_draw_penalty_basis="remaining-pieces",
        minibatch=128,
        seed=23,
      )
      run(args)
      latest = output / "latest.pt"
      snapshot = output / "checkpoint_0001.pt"
      saved = checkpoint.read_checkpoint(latest)
      weights = checkpoint.read_checkpoint(snapshot)
      self.assertIn("quiet_draw_value", saved)
      self.assertNotIn("quiet_draw_value", weights)
      self.assertFalse(any(key.startswith("quiet_draw_value.") for key in saved["model"]))
      policy = make_policy(snapshot)
      self.assertEqual(policy.history_length, 4)
      self.assertTrue(policy.requires_capture_counts)
      self.assertTrue(saved["model_config"]["use_capture_counts"])
      self.assertTrue(torch.any(weights["model"]["capture_count_projection.weight"] != 0))
      args.resume = latest
      run(args)
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 2)
      args.use_capture_counts = False
      with self.assertRaisesRegex(ValueError, "resume would change use_capture_counts"):
        run(args)
      rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
      for row in rows:
        self.assertEqual(row["games"], 2)
        self.assertEqual(row["samples"], row["plies"])
        self.assertAlmostEqual(
          row["quiet_draw_penalty_sum"], row["quiet_draw_remaining_pieces"] / 200
        )

  def test_legacy_warm_start_only_upgrades_capture_counts_by_explicit_request(self):
    from argparse import Namespace

    model_config = dict(architecture="ataraxos", width=8, history_length=4, depth=1, heads=2)
    network = make_move_network(**model_config)
    legacy_weights = network.state_dict()
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      root = Path(tmp)
      source = root / "legacy.pt"
      checkpoint.atomic_save(
        {
          "version": checkpoint.CHECKPOINT_VERSION,
          "ruleset": RULESET,
          "update": 47,
          "plies": 15000,
          "model_config": model_config,
          "model": legacy_weights,
        },
        source,
      )
      stop = root / "stop"
      stop.touch()
      for requested in (None, True):
        output = root / ("upgraded" if requested else "legacy-warm")
        args = Namespace(
          output_dir=output,
          resume=None,
          warm_start=source,
          use_capture_counts=requested,
          updates=1,
          max_seconds=None,
          stop_file=stop,
          checkpoint_every=1,
          device="cpu",
          threads=1,
        )
        run(args)
        current = checkpoint.read_checkpoint(output / "latest.pt")
        self.assertEqual(current["update"], 0)
        self.assertEqual(current["optimizer"]["state"], {})
        projection = "capture_count_projection.weight"
        if requested:
          self.assertTrue(current["model_config"]["use_capture_counts"])
          self.assertTrue(torch.all(current["model"].pop(projection) == 0))
          with self.assertRaisesRegex(ValueError, "warm-start architecture must match"):
            args.use_capture_counts = False
            resolved_config(args, None, warm=current)
        else:
          self.assertNotIn("use_capture_counts", current["model_config"])
        self.assertEqual(current["model"].keys(), legacy_weights.keys())
        for key, original in legacy_weights.items():
          torch.testing.assert_close(current["model"][key], original, rtol=0, atol=0)

  @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
  def test_distributed_resume_reproduces_two_rank_updates(self):
    def train(output, updates, *extra):
      cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "junqi.move_train",
        "--output-dir",
        str(output),
        "--updates",
        str(updates),
        "--envs",
        "2",
        "--width",
        "8",
        "--history-limit",
        "2",
        "--minibatch",
        "128",
        "--epochs",
        "1",
        "--threads",
        "1",
        "--seed",
        "19",
        "--greedy-fraction",
        "0.5",
        "--damping",
        "0.04",
        "--damping-updates",
        "2",
        "--target-kl",
        "0.1",
        *extra,
      ]
      env = dict(os.environ, OMP_NUM_THREADS="1", USE_LIBUV="0")
      if os.name == "nt":
        # 直接启动两个真实 worker，使用当前 Windows Gloo 提供的 TCP 后端。
        with socket.socket() as listener:
          listener.bind(("127.0.0.1", 0))
          port = listener.getsockname()[1]
        worker_cmd = [sys.executable, *cmd[cmd.index("junqi.move_train") - 1 :]]
        workers = [
          subprocess.Popen(
            worker_cmd,
            env=dict(
              env,
              MASTER_ADDR="127.0.0.1",
              MASTER_PORT=str(port),
              WORLD_SIZE="2",
              RANK=str(rank),
              LOCAL_RANK=str(rank),
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
          )
          for rank in range(2)
        ]
        try:
          for worker in workers:
            stdout, stderr = worker.communicate(timeout=50)
            self.assertEqual(worker.returncode, 0, stdout + stderr)
        finally:
          for worker in workers:
            if worker.poll() is None:
              worker.kill()
              worker.communicate()
        return
      result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=50)
      self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    with TemporaryDirectory() as tmp:
      whole, split = Path(tmp) / "whole", Path(tmp) / "split"
      train(whole, 2, "--profile-rollout-updates", "1", "--profile-rollout-skip", "1")
      train(split, 1)
      train(split, 1, "--resume", str(split / "latest.pt"))
      complete = torch.load(whole / "latest.pt", map_location="cpu", weights_only=True)
      resumed = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      self.assertEqual(resumed["world_size"], 2)
      self.assertEqual(len(resumed["rank_rng"]), 2)
      self.assertEqual(resumed["update"], 2)
      self.assertEqual(resumed["plies"], complete["plies"])
      for key, weight in complete["model"].items():
        torch.testing.assert_close(resumed["model"][key], weight, rtol=0, atol=0)
      for unprofiled, profiled in zip(resumed["rank_rng"], complete["rank_rng"], strict=True):
        self.assertEqual(unprofiled["numpy_rng"], profiled["numpy_rng"])
        torch.testing.assert_close(unprofiled["torch_rng"], profiled["torch_rng"], rtol=0, atol=0)
      rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
      self.assertTrue(all(row["games"] == 4 and row["used_samples"] % 2 == 0 for row in rows))
      self.assertAlmostEqual(rows[0]["damping"], 0.04)
      self.assertAlmostEqual(rows[1]["damping"], 0.02)
      self.assertTrue(all("rollout_profile" not in row for row in rows))
      first, second = [
        json.loads(line) for line in (whole / "metrics.jsonl").read_text().splitlines()
      ]
      self.assertNotIn("rollout_profile", first)
      profile = second["rollout_profile"]
      self.assertEqual(profile["clock"], "cpu_wall")
      ranks = profile["ranks"]
      self.assertEqual([entry["rank"] for entry in ranks], [0, 1])
      self.assertEqual(sum(entry["plies"] for entry in ranks), second["plies"])
      for entry in ranks:
        stages = entry["stage_seconds"]
        self.assertAlmostEqual(sum(stages.values()), entry["collect_seconds"])
        self.assertGreater(stages["learner_forward"], 0)
        self.assertGreater(stages["observe"], 0)
        self.assertEqual(stages["h2d"], 0)
        self.assertEqual(stages["d2h"], 0)
        self.assertGreaterEqual(entry["post_collective_seconds"], 0)
        self.assertEqual(
          sum(int(active) * ticks for active, ticks in entry["ticks_by_active_games"].items()),
          entry["plies"],
        )

  def test_resume_reproduces_uninterrupted_updates(self):
    from argparse import Namespace

    def args(output, updates, resume=None, **overrides):
      return Namespace(
        **({name: None for name in Config.__dataclass_fields__} | overrides),
        output_dir=output,
        resume=resume,
        fork_opponent=None,
        updates=updates,
        max_seconds=None,
        checkpoint_every=1,
        device="cpu",
        threads=1,
      )

    small = dict(
      envs=3,
      width=8,
      history_limit=3,
      seed=17,
      imitation_updates=1,
      teacher="tactical",
      minibatch=128,
      epochs=1,
    )
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      whole, split = Path(tmp) / "whole", Path(tmp) / "split"
      run(args(whole, 2, **small))
      run(args(split, 1, **small))
      saved = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      with self.assertRaisesRegex(ValueError, "resume would change width"):
        resolved_config(args(split, 1, split / "latest.pt", width=16), saved)
      branch = args(Path(tmp) / "branch", 1, split / "latest.pt")
      branch.fork_opponent = "strategic"
      self.assertEqual(resolved_config(branch, saved).opponent, "strategic")
      with self.assertRaisesRegex(ValueError, "new empty output"):
        branch.output_dir = split
        run(branch)
      branch.output_dir = Path(tmp) / "branch"
      run(branch)
      self.assertEqual(checkpoint.read_checkpoint(branch.output_dir / "latest.pt")["update"], 2)
      run(args(split, 1, split / "latest.pt"))

      complete = torch.load(whole / "latest.pt", map_location="cpu", weights_only=True)
      resumed = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      self.assertEqual(resumed["update"], 2)
      self.assertEqual(resumed["plies"], complete["plies"])
      for key, weight in complete["model"].items():
        torch.testing.assert_close(resumed["model"][key], weight, rtol=0, atol=0)
      rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
      self.assertEqual([row["stage"] for row in rows], ["imitation", "ppo"])
      self.assertGreater(rows[1]["opponent_games"], 0)
      self.assertEqual(
        rows[1]["learner_wins"] + rows[1]["opponent_wins"] + rows[1]["opponent_draws"],
        rows[1]["opponent_games"],
      )
      self.assertLess(rows[1]["samples"], rows[1]["plies"])

  def test_unlimited_stop_commits_latest_and_resume_rolls_back_metrics(self):
    from argparse import Namespace

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      stop = output / "stop"
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=0,
        max_seconds=None,
        device="cpu",
        threads=1,
        stop_file=stop,
        checkpoint_every=2,
        latest_every=10,
        envs=1,
        width=8,
        history_limit=1,
        minibatch=128,
        epochs=1,
        damping=0.02,
        damping_end=0.01,
        damping_updates=2,
        snapshot_weights_only=True,
      )

      def request_after_three_updates(*values, **kwargs):
        metrics = real_optimize(*values, **kwargs)
        if values[7] == 3:
          stop.touch()
        return metrics

      real_optimize = move_train.optimize
      with patch.object(move_train, "optimize", side_effect=request_after_three_updates):
        run(args)
      latest = output / "latest.pt"
      snapshot = output / "checkpoint_0002.pt"
      snapshot_bytes = snapshot.read_bytes()
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 3)
      snapshot_state = checkpoint.read_checkpoint(snapshot)
      self.assertEqual(snapshot_state["update"], 2)
      self.assertNotIn("optimizer", snapshot_state)
      self.assertNotIn("rank_rng", snapshot_state)
      self.assertFalse((output / "checkpoint_0003.pt").exists())
      args.resume = snapshot
      with self.assertRaisesRegex(ValueError, "resume its latest.pt"):
        run(args)
      args.output_dir = output / "new-run"
      with self.assertRaisesRegex(ValueError, "weights-only snapshots"):
        run(args)
      self.assertFalse((args.output_dir / "latest.pt").exists())
      args.output_dir = output

      metrics_path = output / "metrics.jsonl"
      with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write('{"update": 4}\n{"update":')
      stop.unlink()
      args.resume = latest
      args.updates = 1
      run(args)
      rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
      self.assertEqual([row["update"] for row in rows], [1, 2, 3, 4])
      self.assertAlmostEqual(rows[-1]["damping"], 0.01)
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 4)
      self.assertEqual(snapshot.read_bytes(), snapshot_bytes)

  def test_budget_stop_commits_only_completed_rng_progress(self):
    from argparse import Namespace

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      root = Path(tmp)
      args = Namespace(
        output_dir=root / "limited",
        resume=None,
        updates=0,
        max_seconds=60,
        device="cpu",
        threads=1,
        checkpoint_every=10,
        latest_every=10,
        envs=1,
        width=8,
        history_limit=1,
        minibatch=128,
        epochs=1,
      )
      real_collect = move_train.collect
      calls = 0

      def expire_during_second_rollout(*values, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
          values[2].random()
          torch.rand(1)
          raise move_train.TimeBudgetReached
        return real_collect(*values, **kwargs)

      with patch.object(move_train, "collect", side_effect=expire_during_second_rollout):
        run(args)
      args.output_dir = root / "single"
      args.updates = 1
      args.max_seconds = None
      run(args)
      limited = checkpoint.read_checkpoint(root / "limited" / "latest.pt")
      single = checkpoint.read_checkpoint(root / "single" / "latest.pt")
      self.assertEqual(limited["update"], 1)
      self.assertEqual(limited["rank_rng"][0]["numpy_rng"], single["rank_rng"][0]["numpy_rng"])
      torch.testing.assert_close(
        limited["rank_rng"][0]["torch_rng"], single["rank_rng"][0]["torch_rng"]
      )


if __name__ == "__main__":
  unittest.main()
