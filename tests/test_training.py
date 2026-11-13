import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from junqi.training import Config, resolved_config, run, subset_legal, team_targets


class TrainingTests(unittest.TestCase):
    def test_team_targets_are_from_acting_seat_even_if_eliminated(self):
        # Seat 2 could already be eliminated by game 0's final move. Its earlier
        # decisions have the same target as seat 0's, since their team won.
        winners = np.array([0, 1, -1])
        env = np.array([0, 0, 0, 1, 1, 2])
        seats = np.array([0, 1, 2, 3, 2, 1])
        np.testing.assert_array_equal(team_targets(winners, env, seats), [1, -1, 1, 1, -1, 0])

    def test_subset_legal_reorders_rows_without_shifting_local_action_indices(self):
        ids = np.arange(5, dtype=np.int32)
        packed, offsets = subset_legal(ids, np.array([0, 2, 2, 5]), np.array([2, 1, 0, 2]))
        np.testing.assert_array_equal(packed, [2, 3, 4, 0, 1, 2, 3, 4])
        np.testing.assert_array_equal(offsets, [0, 3, 3, 5, 8])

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

        small = dict(envs=3, width=8, history_limit=3, seed=17, imitation_updates=1,
                     teacher="tactical", minibatch=128, epochs=1)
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
            self.assertLess(rows[1]["samples"], rows[1]["plies"])


if __name__ == "__main__":
    unittest.main()
