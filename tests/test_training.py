import contextlib
import io
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from junqi import CELLS
from junqi.training import (
    Config, ataraxos_returns, resolved_config, run, source_uniform_log_prior, subset_legal, team_targets,
)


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

    def test_damping_prior_gives_each_movable_piece_equal_mass(self):
        actions = torch.tensor([[1, 2, CELLS + 2, -1]])
        prior = source_uniform_log_prior(actions, torch.float32).exp()
        torch.testing.assert_close(prior[0, :3], torch.tensor([0.25, 0.25, 0.50]))

    def test_ataraxos_returns_follow_the_next_decision_of_the_same_seat(self):
        from types import SimpleNamespace

        rollout = SimpleNamespace(
            targets=np.array([1, -1, 1, 1], dtype=np.float32),
            trajectories=np.array([0, 1, 2, 0]),
            outcome_probs=np.array([[.2, .6, .2], [.4, .2, .4], [.3, .4, .3], [.1, .4, .5]],
                                   dtype=np.float32),
        )
        advantage, value = ataraxos_returns(rollout)
        np.testing.assert_allclose(advantage, [.7, -1, 1, .6], atol=1e-6)
        np.testing.assert_allclose(value, [[.02, .08, .9], [1, 0, 0], [0, 0, 1], [0, 0, 1]], atol=1e-6)

    @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
    def test_distributed_resume_reproduces_two_rank_updates(self):
        def train(output, updates, *extra):
            cmd = [
                sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                "-m", "junqi.training", "--output-dir", str(output), "--updates", str(updates),
                "--envs", "2", "--width", "8", "--history-limit", "2", "--minibatch", "128",
                "--epochs", "1", "--threads", "1", "--seed", "19", "--greedy-fraction", "0.5",
                "--damping", "0.04", "--damping-updates", "2", "--target-kl", "0.1",
                *extra,
            ]
            env = dict(os.environ, OMP_NUM_THREADS="1")
            result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=50)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        with TemporaryDirectory() as tmp:
            whole, split = Path(tmp) / "whole", Path(tmp) / "split"
            train(whole, 2)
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
            rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["games"] == 4 and row["used_samples"] % 2 == 0 for row in rows))
            self.assertAlmostEqual(rows[0]["damping"], 0.04)
            self.assertAlmostEqual(rows[1]["damping"], 0.02)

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
