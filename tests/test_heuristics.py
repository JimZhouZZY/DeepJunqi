"""局面信息与启发式决策：公开身份、保旗、回吃与战果分支回归。"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from junqi import (
  CELLS,
  INVENTORY,
  NO_ACTION,
  Game,
  Kind,
  action_id,
  board,
  judge,
  position_info,
  position_moves,
)
from junqi.agent import make_policy
from junqi.heuristics import choose_heuristic, heuristic_scores


def piece_probabilities(cells, support=None):
  return position_info(cells, support)["probabilities"]


def observation(pieces):
  cells = np.full((CELLS, 8), -1, dtype=np.int16)
  cells[:, 0] = board()["terrain"]
  cells[:, 6:8] = board()["coordinates"]
  support = np.zeros(CELLS, dtype=np.uint16)
  for cell, owner, kind in pieces:
    candidates = [kind] if np.isscalar(kind) else kind
    cells[cell, 1] = owner
    cells[cell, 4:6] = 0
    if owner == 0:
      cells[cell, 2] = candidates[0]
    support[cell] = sum(1 << int(candidate) for candidate in candidates)
  return {
    "cells": cells[None],
    "piece_support": support[None],
    "history": np.full((1, 32, 10), -1, dtype=np.int16),
  }


def scores(view, *moves):
  ids = np.array([action_id(*move) for move in moves], dtype=np.int32)
  return heuristic_scores("strong", view, ids, np.array([0, len(ids)], dtype=np.int64))


class StrongHeuristicTests(unittest.TestCase):
  def test_own_and_inferred_kinds_remain_exact_and_inventory_is_bounded(self):
    view = Game(seed=31).observe(history_limit=0, canonical=True)
    probabilities = piece_probabilities(view["cells"], view["piece_support"])
    occupied = view["cells"][:, 1] >= 0
    allowed = (view["piece_support"][:, None] & (1 << np.arange(len(INVENTORY)))) != 0
    np.testing.assert_allclose(probabilities.sum(axis=1), occupied)
    self.assertTrue(np.all(probabilities[~allowed] == 0))
    for seat in range(4):
      totals = probabilities[view["cells"][:, 1] == seat].sum(axis=0)
      self.assertTrue(np.all(totals <= np.array(INVENTORY) + 1e-6), totals)
      self.assertAlmostEqual(totals[Kind.FLAG], 1.0, places=6)

  def test_known_casualty_bounds_probabilities_and_rotates_with_owner(self):
    game = Game(seed=0)
    game.step(action_id(0, 126))
    game.step(action_id(30, 4))

    view = judge.observe_for(game, 0, history_limit=0)
    inventory = view["remaining_inventory"]
    self.assertEqual(inventory[1, Kind.BRIGADE], 1)
    probabilities = position_info(
      view["cells"], view["piece_support"], remaining_inventory=inventory
    )["probabilities"]
    np.testing.assert_allclose(probabilities.sum(axis=1), view["cells"][:, 1] >= 0)
    self.assertLessEqual(probabilities[view["cells"][:, 1] == 1, Kind.BRIGADE].sum(), 1.000001)

    absolute = judge.observe_for(game, 1, history_limit=0)
    canonical = judge.observe_for(game, 1, history_limit=0, canonical=True)
    np.testing.assert_array_equal(canonical["remaining_inventory"],
                                  np.roll(absolute["remaining_inventory"], -1, axis=0))

  def test_bomb_capture_of_a_known_flag_is_prioritized(self):
    view = observation([(51, 0, Kind.BOMB), (56, 1, Kind.FLAG)])
    values = scores(view, (51, 46), (51, 56))
    self.assertGreater(values[1], values[0])
    self.assertEqual(values[1], 100000.0)

  def test_revealed_flag_excludes_flag_probability_from_other_headquarters(self):
    view = observation([(56, 1, Kind.FLAG), (58, 1, [Kind.FLAG, Kind.MINE, Kind.PLATOON])])
    probabilities = piece_probabilities(view["cells"][0], view["piece_support"][0])
    self.assertEqual(probabilities[56, Kind.FLAG], 1.0)
    self.assertEqual(probabilities[58, Kind.FLAG], 0.0)

  def test_defends_last_allied_flag_before_a_nonterminal_enemy_flag_capture(self):
    view = observation(
      [
        (26, 0, Kind.FLAG),
        (20, 0, Kind.MARSHAL),
        (51, 0, Kind.BOMB),
        (56, 1, Kind.FLAG),
        (25, 3, Kind.ENGINEER),
      ]
    )
    values = scores(view, (51, 56), (20, 25))
    self.assertGreater(values[1], values[0])

  def test_battle_posteriors_do_not_change_later_action_scores(self):
    view = observation(
      [(26, 0, Kind.FLAG), (20, 0, Kind.ENGINEER), (25, 1, [Kind.MINE, Kind.MARSHAL, Kind.BOMB])]
    )
    first = scores(view, (20, 25), (20, 16), (20, 25))
    second = scores(view, (20, 16), (20, 25))
    self.assertEqual(first[0], first[2])
    np.testing.assert_array_equal(first[:2], second[::-1])

  def test_information_boundary_rejects_invalid_cells_support_and_actions(self):
    view = observation([(4, 0, Kind.PLATOON), (35, 1, [Kind.PLATOON, Kind.MINE])])
    cells, support = view["cells"][0], view["piece_support"][0]
    with self.assertRaises(ValueError):
      position_info(cells[:1], support)
    invalid = cells.copy()
    invalid[4, 1] = 4
    with self.assertRaises(ValueError):
      position_info(invalid, support)
    with self.assertRaises(ValueError):
      position_info(cells, np.zeros(CELLS, dtype=np.uint16))
    with self.assertRaises(ValueError):
      heuristic_scores("strong", view, np.array([-1], dtype=np.int32), np.array([0, 1]))

  def test_information_api_is_independent_of_decisions(self):
    view = observation([(4, 0, Kind.PLATOON)])
    with patch("junqi.heuristics._StrongEvaluator", side_effect=AssertionError("decision invoked")):
      info = position_info(view["cells"][0], view["piece_support"][0], view["history"][0])
    self.assertEqual(set(info), {"owners", "kinds", "tokens", "probabilities", "own_positions"})
    self.assertNotIn("scores", info)

  def test_public_rule_queries_match_legal_moves_for_known_own_pieces(self):
    game = Game(seed=122, first=3)
    for _ in range(20):
      view = game.observe(canonical=True)
      moves = position_moves(view["cells"][:, 1], 0)
      mask = np.zeros((CELLS, CELLS), dtype=bool)
      for source in np.flatnonzero(view["cells"][:, 1] == 0):
        kind = view["cells"][source, 2]
        if kind not in (Kind.MINE, Kind.FLAG):
          mask[source] = moves[int(kind == Kind.ENGINEER), source]
      ids = game.legal_actions(canonical=True)
      np.testing.assert_array_equal(np.flatnonzero(mask.ravel()), ids)
      game.step(int(ids[0]), canonical=True)

  def test_continuous_quiet_history_penalizes_a_third_position_repeat(self):
    view = observation(
      [(4, 0, Kind.PLATOON), (30, 1, Kind.PLATOON), (60, 2, Kind.PLATOON), (90, 3, Kind.PLATOON)]
    )
    fresh = scores(view, (4, 9))[0]
    cycle = [
      (0, 4, 9),
      (1, 30, 35),
      (2, 60, 65),
      (3, 90, 95),
      (0, 9, 4),
      (1, 35, 30),
      (2, 65, 60),
      (3, 95, 90),
    ] * 2
    view["history"][0, -len(cycle) :] = [
      [actor, src, dst, 0, -1, -1, -1, -1, 0, -1] for actor, src, dst in cycle
    ]
    repeated = scores(view, (4, 9))[0]
    self.assertLess(repeated, fresh - 150.0)

  def test_defends_own_and_revealed_allied_flags(self):
    own = observation([(26, 0, Kind.FLAG), (20, 0, Kind.MARSHAL), (25, 1, Kind.ENGINEER)])
    values = scores(own, (20, 16), (20, 25))
    self.assertGreater(values[1], values[0])
    ally = observation(
      [(26, 0, Kind.FLAG), (80, 0, Kind.MARSHAL), (86, 2, Kind.FLAG), (85, 3, Kind.ENGINEER)]
    )
    values = scores(ally, (80, 76), (80, 85))
    self.assertGreater(values[1], values[0])

  def test_camp_and_bomb_recapture_change_rail_risk(self):
    exposed = observation([(4, 0, Kind.MARSHAL), (35, 1, Kind.BOMB)])
    values = scores(exposed, (4, 9), (4, 8))
    self.assertGreater(values[1], values[0])
    bait = [(4, 0, Kind.PLATOON), (35, 1, Kind.MARSHAL)]
    unguarded = scores(observation(bait), (4, 9))[0]
    guarded = scores(observation([*bait, (14, 0, Kind.BOMB)]), (4, 9))[0]
    self.assertGreater(guarded, unguarded)

  def test_historical_loss_prevents_another_attack_on_the_same_mine(self):
    record = json.loads(
      (Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json").read_text(
        encoding="utf-8"
      )
    )
    record["actions"] = record["actions"][:313]
    game = judge.replay(**record)
    view = {
      key: value[None] for key, value in game.observe(history_limit=32, canonical=True).items()
    }
    ids = game.legal_actions(canonical=True)
    offsets = np.array([0, len(ids)])
    values = heuristic_scores("strong", view, ids, offsets)
    # 南席 canonical 坐标与裁判绝对坐标相差两次旋转。
    rotated = board()["rotations"][2]
    losing_attack = action_id(int(rotated[110]), int(rotated[111]))
    self.assertLess(values[np.flatnonzero(ids == losing_attack)[0]], values.max())

  def test_hidden_enemy_and_ally_layout_changes_do_not_change_decision(self):
    layouts = judge.random_layouts(91)
    changed = layouts.copy()
    for seat in (1, 2, 3):
      small = np.flatnonzero(changed[seat] == Kind.PLATOON)[0]
      big = np.flatnonzero(changed[seat] == Kind.MARSHAL)[0]
      changed[seat, [small, big]] = changed[seat, [big, small]]
    games = [judge.game_from_layouts(layout) for layout in (layouts, changed)]
    views = [
      {key: value[None] for key, value in game.observe(history_limit=32, canonical=True).items()}
      for game in games
    ]
    for key in views[0]:
      np.testing.assert_array_equal(views[0][key], views[1][key])
    ids = games[0].legal_actions(canonical=True)
    offsets = np.array([0, len(ids)])
    with patch("junqi.judge.snapshot", side_effect=AssertionError("private state accessed")):
      np.testing.assert_array_equal(
        heuristic_scores("strong", views[0], ids, offsets),
        heuristic_scores("strong", views[1], ids, offsets),
      )

  def test_scoring_is_pure_order_independent_and_empty_rows_work(self):
    game = Game(seed=119)
    view = {
      key: value[None] for key, value in game.observe(history_limit=32, canonical=True).items()
    }
    saved = {key: value.copy() for key, value in view.items()}
    ids = game.legal_actions(canonical=True)
    offsets = np.array([0, len(ids)])
    forward = heuristic_scores("strong", view, ids, offsets)
    backward = heuristic_scores("strong", view, ids[::-1], offsets)
    np.testing.assert_array_equal(forward, backward[::-1])
    for key in view:
      np.testing.assert_array_equal(view[key], saved[key])
    choice = choose_heuristic("strong", view, ids, offsets, np.random.default_rng(3))
    self.assertIn(choice[0], ids)
    empty = choose_heuristic("strong", view, ids[:0], np.array([0, 0]), np.random.default_rng(3))
    np.testing.assert_array_equal(empty, [NO_ACTION])
    self.assertEqual(make_policy("strong").history_length, 32)

  def test_full_four_seat_game_finishes_with_exact_replay(self):
    from junqi.arena import play_game

    winner, record = play_game(
      make_policy("strong"), make_policy("random"), layout_seed=51, move_seed=63, first=3
    )
    replay = judge.replay(**record)
    self.assertTrue(replay.done)
    self.assertEqual(replay.winner, winner)
    self.assertEqual(replay.ply, len(record["actions"]))

  def test_teacher_history_is_independent_of_the_learning_network(self):
    import torch

    from junqi.move_train import Config, collect
    from junqi.networks import PolicyValueNet

    policy = make_policy("strong")
    seen = []

    class Teacher:
      history_length = policy.history_length

      def __call__(self, view, ids, offsets, rng):
        seen.append(view["history"].shape[1])
        return policy(view, ids, offsets, rng)

    config = Config(envs=1, width=8, history_limit=0, teacher="strong")
    rollout, _ = collect(
      PolicyValueNet(width=8, history_length=0),
      config,
      np.random.default_rng(59),
      torch.device("cpu"),
      imitation=True,
      teacher=Teacher(),
    )
    self.assertTrue(seen)
    self.assertEqual(set(seen), {32})
    self.assertEqual(rollout.obs["history"].shape[1], 0)


if __name__ == "__main__":
  unittest.main()
