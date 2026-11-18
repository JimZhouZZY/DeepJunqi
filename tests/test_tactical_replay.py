"""Regression from the Titan checkpoint 28 demo (layout 113838, moves 770221)."""

import json
import unittest
from pathlib import Path

import numpy as np

from junqi import Batch, Kind, Outcome, action_id, board, decode_action, judge, position_info


class TacticalReplayTests(unittest.TestCase):
  def test_marshal_death_propagates_across_pieces_and_branches(self):
    fixture = Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json"
    record = json.loads(fixture.read_text(encoding="utf-8"))
    actions = record["actions"]
    game = judge.replay(**{**record, "actions": actions[:209]})
    before = judge.observe_for(game, 0, history_limit=0)
    marshal = 1 << Kind.MARSHAL
    east = before["cells"][:, 1] == 1
    self.assertGreater(np.count_nonzero(before["piece_support"][east] & marshal), 0)

    game.step(actions[209])
    event = judge.observe_for(game, 0, history_limit=1)["history"][-1]
    self.assertGreaterEqual(event[5], 0)
    for viewer in range(4):
      view = judge.observe_for(game, viewer, history_limit=0)
      east = view["cells"][:, 1] == 1
      self.assertFalse(np.any(view["piece_support"][east] & marshal))
      np.testing.assert_array_equal(
        view["piece_support"],
        judge.observe_for(game, viewer, history_limit=32)["piece_support"],
      )
    view = judge.observe_for(game, 0, history_limit=0)
    info = position_info(view["cells"], view["piece_support"])
    self.assertEqual(float(info["probabilities"][east, Kind.MARSHAL].sum()), 0.0)

    batch = Batch(1)
    judge.reset_layouts(batch, [record["layouts"]])
    for action in actions[:210]:
      batch.step([action])
    branches = judge.fork(batch, [0, 0])
    expected = game.observe(history_limit=0, canonical=True)["piece_support"]
    for actual in branches.observe(history_limit=0, canonical=True)["piece_support"]:
      np.testing.assert_array_equal(actual, expected)

    # 继续重放可验证库存状态随分支复制；重置后则从新布局重新累计。
    for action in actions[210:230]:
      game.step(action)
      branches.step([action, action])
    for actual in branches.observe(history_limit=0, canonical=True)["piece_support"]:
      np.testing.assert_array_equal(
        actual, game.observe(history_limit=0, canonical=True)["piece_support"]
      )
    judge.reset_layouts(batch, [record["layouts"]])
    branches = judge.fork(batch, [0, 0])
    fresh = judge.replay(**{**record, "actions": []})
    for action in actions[:210]:
      branches.step([action, action])
      fresh.step(action)
    for actual in branches.observe(history_limit=0, canonical=True)["piece_support"]:
      np.testing.assert_array_equal(
        actual, fresh.observe(history_limit=0, canonical=True)["piece_support"]
      )

  def test_prior_battle_constrains_the_unchanged_target(self):
    fixture = Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json"
    record = json.loads(fixture.read_text(encoding="utf-8"))
    actions = record["actions"]
    south, west = 2, 3
    source, target = 110, 111
    attack = action_id(source, target)
    earlier_ply, repeated_ply = 260, 314
    loss = (south, source, target, Outcome.DEFENDER_WINS)
    game = judge.replay(**{**record, "actions": actions[: earlier_ply - 1]})

    self.assertEqual(game.turn, south)
    self.assertEqual(actions[earlier_ply - 1], attack)
    before = game.observe(history_limit=0)["cells"]
    self.assertEqual(before[source, 2], Kind.DIVISION)
    self.assertEqual(tuple(before[target, 1:5]), (west, -1, -1, 0))
    game.step(attack)
    recent = judge.observe_for(game, south, history_limit=1)["history"]
    self.assertEqual(tuple(recent[-1, :4]), loss)
    mask = sum(1 << kind for kind in (Kind.ARMY, Kind.MARSHAL, Kind.MINE))
    self.assertEqual(judge.observe_for(game, south)["piece_support"][target], mask)
    self.assertNotEqual(judge.observe_for(game, 0)["piece_support"][target], mask)

    for move in actions[earlier_ply : repeated_ply - 1]:
      self.assertNotIn(target, decode_action(move))
      game.step(move)

    self.assertEqual(game.turn, south)
    self.assertEqual(game.ply, repeated_ply - 1)
    self.assertEqual(actions[repeated_ply - 1], attack)
    before = game.observe(history_limit=16)
    self.assertNotIn(loss, [tuple(event[:4]) for event in before["history"]])
    full = game.observe(history_limit=repeated_ply - earlier_ply)["history"]
    self.assertEqual(tuple(full[0, :4]), loss)
    self.assertEqual(before["cells"][source, 2], Kind.ARMY)
    self.assertEqual(tuple(before["cells"][target, 1:5]), (west, -1, -1, 0))
    self.assertEqual(before["piece_support"][target], mask)
    canonical = game.observe(history_limit=16, canonical=True)["piece_support"]
    rotations = board()["rotations"]
    self.assertEqual(canonical[rotations[-south][target]], mask)
    batch = Batch(1)
    judge.reset_layouts(batch, [record["layouts"]])
    for action in actions[: repeated_ply - 1]:
      batch.step([action])
    np.testing.assert_array_equal(
      batch.observe(history_limit=16, canonical=True)["piece_support"][0], canonical
    )
    legal = game.legal_actions()
    self.assertIn(attack, legal)
    self.assertTrue(any(before["cells"][decode_action(move)[1], 1] == -1 for move in legal))

    # A Division losing while the defender survives leaves Army, Marshal,
    # or Mine. Attacking with an Army can at best trade against that set.
    self.assertEqual(judge.snapshot(game)["board"][target, 1], Kind.MINE)
    game.step(attack)
    recent = judge.observe_for(game, south, history_limit=1)["history"]
    self.assertEqual(tuple(recent[-1, :4]), loss)


if __name__ == "__main__":
  unittest.main()
