"""Regression tests for repetition masking, shaped draws and legacy weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import arena, judge
from junqi.agent import load_move_weights, restore_two_dark_move_weights
from junqi.checkpoint import BOARD_XY, COORDINATE_FORMAT_KEY, LEGACY_ZERO
from junqi.joint_train import replay_for_rank, restore_training_config
from junqi.move_train import _td_lambda_gae
from junqi.networks import AtaraxosMoveNet

TWO = judge.two_dark


def test_two_square_masks_fourth_move_without_ending_the_game():
  board = [0] * TWO.CELLS
  board[1], board[56] = 3, -3
  board[5], board[54] = 20, -20
  game = TWO.Environment()
  game.configure_rules(judge.TWO_DARK_REPETITION_MODES["two-square"])
  game.load_board_state(board, TWO.RED)
  for action in ((5, 10), (54, 49), (10, 5), (49, 54), (5, 10), (54, 49)):
    game.step(*action)
  assert not game.game_over
  assert game.check_move(10, 5)["code"] == "TWO_SQUARE_REPETITION"
  assert 5 not in game.possible_moves(10)
  assert 10 * TWO.CELLS + 5 not in game.legal_actions(TWO.RED)
  assert not game.can_move(10, 5)
  with pytest.raises(RuntimeError, match="Invalid move"):
    game.step(10, 5)


def test_cuda_rule_mask_matches_cpu_and_clears_on_reset():
  path = judge.rollout_library_path(TWO.RULESET)
  if not torch.cuda.is_available() or not Path(path).is_file():
    pytest.skip("two-dark CUDA judge unavailable")
  game = TWO.Environment()
  game.seed(7)
  red, black = game.generate_red_setup(), game.generate_black_setup()
  layouts = np.asarray([[judge.compact_setup(red), judge.compact_setup(black)]])
  game.configure_rules(judge.TWO_DARK_REPETITION_MODES["two-square"], 12, 1000)
  batch = judge.CudaBatch(
    layouts,
    [0],
    ruleset=TWO.RULESET,
    repetition_rule="two-square",
    no_combat_limit=12,
  )

  def current_actions():
    _, legal, counts = batch.read()
    actions = set(legal[0, : int(counts[0])].tolist())
    if game.current_player == TWO.BLACK:
      actions = {TWO.CELLS**2 - 1 - action for action in actions}
    assert actions == set(game.legal_actions(game.current_player))
    return actions

  game.reset(red, black)
  opening_actions = current_actions()
  cycles = []
  for _ in range(2):
    actions = current_actions()
    board = game.perfect_state()
    move = min(action for action in actions if board[action % TWO.CELLS] == 0)
    cycles.append(move)
    seat = game.current_player
    game.step(*divmod(move, TWO.CELLS))
    relative = TWO.CELLS**2 - 1 - move if seat == TWO.BLACK else move
    batch.step(torch.tensor([relative], device="cuda", dtype=torch.int32))

  for turn in range(4):
    move = cycles[turn % 2]
    if turn < 2:
      src, dst = divmod(move, TWO.CELLS)
      move = dst * TWO.CELLS + src
    assert move in current_actions()
    seat = game.current_player
    game.step(*divmod(move, TWO.CELLS))
    relative = TWO.CELLS**2 - 1 - move if seat == TWO.BLACK else move
    batch.step(torch.tensor([relative], device="cuda", dtype=torch.int32))
  src, dst = divmod(cycles[0], TWO.CELLS)
  assert dst * TWO.CELLS + src not in current_actions()
  batch.check()
  batch.reset_at([0], layouts, [0])
  game.reset(red, black)
  assert current_actions() == opening_actions

  state, legal, _ = batch.read()
  dsts = legal[0].clamp_min(0).long() % TWO.CELLS
  quiet = (legal[0] >= 0) & (state["cells"][0, dsts, 1] < 0)
  quiet_move = legal[0, quiet][0]
  capped = judge.CudaBatch(layouts, [0], ruleset=TWO.RULESET, no_combat_limit=1)
  capped.step(quiet_move.reshape(1))
  final, _, _ = capped.read()
  assert final["global"][0, 3:6].tolist() == [1, 1, -1]


def test_draw_shaping_changes_gae_and_keeps_categorical_targets():
  probs = torch.full((4, 3), 1 / 3)
  outcomes = torch.tensor([0.0, 0.0, 0.0, 1.0])
  trajectories = torch.tensor([0, 0, 1, 2])
  done = torch.tensor([False, True, True, True])
  advantages, targets = _td_lambda_gae(
    outcomes,
    probs,
    trajectories,
    done,
    0.8,
    0.5,
    remaining_pieces=torch.tensor([40, 40, 20, 50]),
    draw_penalty=0.02,
    draw_material_beta=0.2,
  )
  torch.testing.assert_close(advantages, torch.tensor([-0.09, -0.18, -0.10, 1.0]))
  torch.testing.assert_close(
    targets[1:], torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
  )


def test_own_layout_evaluation_swaps_seats_and_keeps_setups(tmp_path, monkeypatch):
  from junqi.setup_train import canonical_to_engine_layouts

  candidate, reference = SimpleNamespace(history_length=2), SimpleNamespace(history_length=2)
  candidate_bank = np.arange(50, dtype=np.uint8).reshape(2, 25)
  reference_bank = candidate_bank + 50
  choices = iter([(candidate, {"update": 10}, "model"), (reference, {"update": 5}, "model")])
  monkeypatch.setattr(torch.cuda, "set_device", lambda _: None)
  monkeypatch.setattr(arena, "load_move_model", lambda *a, **kw: next(choices))
  monkeypatch.setattr(
    arena,
    "checkpoint_setups",
    lambda c, *a, **kw: candidate_bank if c["update"] == 10 else reference_bank,
  )
  games = []

  def play(left, right, layouts, first, *args, **kwargs):
    games.append((left, right, layouts, first))
    return dict(
      games=2,
      decisive=1,
      left_wins=1,
      right_wins=0,
      left_win_rate_all=0.5,
      right_win_rate_all=0.0,
      left_win_rate_decisive=1.0,
      right_win_rate_decisive=0.0,
    )

  monkeypatch.setattr(arena, "play_pair", play)
  out = tmp_path / "eval.json"
  arena.evaluate_two(
    [
      "--checkpoint",
      "candidate.pt",
      "--reference-checkpoint",
      "reference.pt",
      "--games",
      "2",
      "--own-layouts",
      "--no-random",
      "--output",
      str(out),
    ]
  )
  assert [(left, right) for left, right, _, _ in games] == [
    (candidate, reference),
    (reference, candidate),
  ]
  for (_, _, layouts, _), paired in zip(
    games,
    ((candidate_bank, reference_bank), (reference_bank, candidate_bank)),
    strict=True,
  ):
    np.testing.assert_array_equal(layouts, canonical_to_engine_layouts(np.stack(paired, axis=1)))
  np.testing.assert_array_equal(games[0][3], games[1][3])
  result = json.loads(out.read_text(encoding="utf-8"))
  assert [row["current_losses"] for row in result["cases"]] == [0, 1]


def test_legacy_zero_checkpoint_preserves_logits_on_board_coordinates():
  config = {"width": 32, "depth": 1, "heads": 4, "history_limit": 4}
  original = AtaraxosMoveNet(ruleset=TWO.RULESET, width=32, depth=1, heads=4, history_length=4)
  checkpoint = {
    COORDINATE_FORMAT_KEY: LEGACY_ZERO,
    "config": config,
    "model": original.state_dict(),
  }
  adapted, _ = load_move_weights(checkpoint, "cpu", ruleset=TWO.RULESET)
  board = torch.zeros((2, TWO.CELLS, 8), dtype=torch.int16)
  board[..., 6] = torch.arange(TWO.CELLS) % 5
  board[..., 7] = torch.arange(TWO.CELLS) // 5
  inputs = {
    "cells": board,
    "history": torch.full((2, 4, 10), -1, dtype=torch.int16),
    "global": torch.zeros((2, 12), dtype=torch.int32),
  }
  legacy = {**inputs, "cells": board.clone()}
  legacy["cells"][..., 6:8] = 0
  legal = torch.tensor([[5, 12, 55], [15, 19, 36]])
  original.eval()
  for name, weight in original.state_dict().items():
    assert torch.equal(weight, adapted.state_dict()[name])
  for autocast in (False, True):
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
      expected = original(legacy, legal, return_outcome_logits=True)
      actual = adapted(inputs, legal, return_outcome_logits=True)
    for left, right in zip(expected, actual, strict=True):
      torch.testing.assert_close(left, right, atol=0, rtol=0)


def test_legacy_resume_preserves_adam_and_explicit_migration_resets_coordinate_columns():
  dimensions = dict(ruleset=TWO.RULESET, width=16, depth=1, heads=2, history_length=2)
  original, learner, ema = (AtaraxosMoveNet(**dimensions) for _ in range(3))
  optimizer = torch.optim.Adam(original.parameters())
  sum(p.square().sum() for p in original.parameters()).backward()
  optimizer.step()
  checkpoint = {
    COORDINATE_FORMAT_KEY: LEGACY_ZERO,
    "model": original.state_dict(),
    "ema_model": original.state_dict(),
    "optimizer": optimizer.state_dict(),
  }
  order = [name for name, _ in original.named_parameters()]
  param_id = checkpoint["optimizer"]["param_groups"][0]["params"][
    order.index("cell_projection.weight")
  ]
  moment = checkpoint["optimizer"]["state"][param_id]["exp_avg"]
  columns = learner.coordinate_columns
  original_moment = moment.clone()

  assert (
    restore_two_dark_move_weights(
      checkpoint, learner, ema, source_format=None, migrate=False, keep_optimizer=True
    )
    == LEGACY_ZERO
  )
  assert learner.legacy_zero_coordinates and ema.legacy_zero_coordinates
  assert torch.equal(moment, original_moment)

  assert (
    restore_two_dark_move_weights(
      checkpoint, learner, ema, source_format=None, migrate=True, keep_optimizer=True
    )
    == BOARD_XY
  )
  assert not learner.legacy_zero_coordinates and not ema.legacy_zero_coordinates
  assert not moment[:, columns].any()
  assert not learner.cell_projection.weight[:, columns].any()
  torch.testing.assert_close(moment[:, : columns.start], original_moment[:, : columns.start])
  torch.testing.assert_close(moment[:, columns.stop :], original_moment[:, columns.stop :])


def test_joint_resume_restores_config_and_keeps_rank_replays_distinct():
  settings = dict(width=32, depth=1, heads=4, history_limit=4, envs=64, updates=3)
  checkpoint = {
    "format": "two-dark-ataraxos-v5",
    "config": settings,
    "world_size": 2,
    "setup_replay_by_rank": [{"rank": 0}, {"rank": 1}],
  }
  args = SimpleNamespace(
    **{**settings, "envs": 96, "updates": 14}, resume="latest.pt", resume_override_config=False
  )
  restore_training_config(args, checkpoint, world_size=2)
  assert (args.envs, args.updates) == (64, 14)
  assert args.repetition_rule == "threefold"
  assert args.draw_material_beta == 0
  assert replay_for_rank(checkpoint, 1) == {"rank": 1}
  assert replay_for_rank(checkpoint, 2) is None
  assert replay_for_rank({"setup_replay": {"legacy": True}}, 1) == {"legacy": True}
  with pytest.raises(ValueError, match="used 2 workers"):
    restore_training_config(args, checkpoint, world_size=1)
