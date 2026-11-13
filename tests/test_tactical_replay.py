"""Regression from the Titan checkpoint 28 demo (layout 113838, moves 770221)."""

import json
from pathlib import Path
import unittest

import numpy as np

from junqi import Batch, Kind, Outcome, action_id, board, decode_action, judge


class TacticalReplayTests(unittest.TestCase):
    def test_prior_battle_constrains_the_unchanged_target(self):
        fixture = Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json"
        record = json.loads(fixture.read_text(encoding="utf-8"))
        actions = record["actions"]
        south, west = 2, 3
        source, target = 110, 111
        attack = action_id(source, target)
        earlier_ply, repeated_ply = 260, 314
        loss = (south, source, target, Outcome.DEFENDER_WINS)
        game = judge.replay(**{**record, "actions": actions[:earlier_ply - 1]})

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

        for move in actions[earlier_ply:repeated_ply - 1]:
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
        for action in actions[:repeated_ply - 1]:
            batch.step([action])
        np.testing.assert_array_equal(batch.observe(history_limit=16, canonical=True)["piece_support"][0],
                                      canonical)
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
