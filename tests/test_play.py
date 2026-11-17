"""Verify a playable policy match produces an exact referee replay."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from junqi import judge
from junqi.agent import SetupPolicy, make_policy
from junqi.evaluate import main, play_game


class PlayTests(unittest.TestCase):
  def test_match_replays_with_a_custom_setup(self):
    policy = make_policy("tactical")
    setup = SetupPolicy.prior()
    winner, record = play_game(
      policy,
      make_policy("random"),
      layout_seed=27,
      move_seed=71,
      first=1,
      north_south_setup=setup,
    )
    replay = judge.replay(**record)
    self.assertTrue(replay.done)
    self.assertEqual(replay.winner, winner)
    self.assertEqual(replay.ply, len(record["actions"]))

  def test_combined_entry_generates_a_game_and_evaluates(self):
    with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
      record_path = Path(directory) / "game.json"
      result_path = Path(directory) / "evaluation.json"
      main(
        ["play", "--north-south", "tactical", "--east-west", "random", "--output", str(record_path)]
      )
      record = json.loads(record_path.read_text(encoding="utf-8"))
      self.assertTrue(
        judge.replay(
          **{key: record[key] for key in ("ruleset", "layouts", "first", "actions")}
        ).done
      )
      main(
        [
          "--candidate",
          "tactical",
          "--opponent",
          "random",
          "--pairs",
          "1",
          "--batch-size",
          "1",
          "--output",
          str(result_path),
        ]
      )
      self.assertEqual(json.loads(result_path.read_text(encoding="utf-8"))[0]["games"], 2)


if __name__ == "__main__":
  unittest.main()
