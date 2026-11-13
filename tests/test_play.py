"""Verify a playable policy match produces an exact referee replay."""

import unittest

from junqi import judge
from junqi.evaluation import make_policy
from junqi.play import play_game
from junqi.setup_policy import SetupPolicy


class PlayTests(unittest.TestCase):
    def test_match_replays_with_a_custom_setup(self):
        policy = make_policy("tactical")
        setup = SetupPolicy.prior()
        winner, record = play_game(
            policy, make_policy("random"), layout_seed=27, move_seed=71, first=1,
            north_south_setup=setup,
        )
        replay = judge.replay(**record)
        self.assertTrue(replay.done)
        self.assertEqual(replay.winner, winner)
        self.assertEqual(replay.ply, len(record["actions"]))


if __name__ == "__main__":
    unittest.main()
