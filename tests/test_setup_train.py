"""验证重组后的两类布阵入口、模仿、恢复与共用换边采样。"""

import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from junqi import SEATS, deployment_mask
from junqi.agent import SetupPolicy, load_setup_policy, reflect_four_dark_openings
from junqi.checkpoint import read_setup_checkpoint
from junqi.setup_train import _sample_games, main


class SetupTrainingTests(unittest.TestCase):
  def test_counterclockwise_reflects_each_leg_after_swapping_teams(self):
    policy = SetupPolicy.prior()

    def collect(direction):
      legs = []

      def play(candidate, opponent, layouts, side, rng):
        legs.append((side, layouts))
        return np.zeros(len(layouts), dtype=np.int8), np.full(len(layouts), 10)

      with patch("junqi.setup_train.play_leg", side_effect=play):
        result = _sample_games(
          None, None, policy, policy, 5, 4, np.random.default_rng(71), direction=direction
        )
      return legs, result

    clockwise, original = collect(1)
    counterclockwise, reflected = collect(-1)
    self.assertEqual([side for side, _ in clockwise], [0, 1, 0, 1])
    for (side, layouts), (reflected_side, reflected_layouts) in zip(
      clockwise, counterclockwise, strict=True
    ):
      self.assertEqual(reflected_side, side)
      first = np.arange(len(layouts)) % SEATS
      np.testing.assert_array_equal(reflected_layouts, reflect_four_dark_openings(layouts, first))
    for before, after in zip(original, reflected, strict=True):
      np.testing.assert_array_equal(before, after)

  def test_tabular_direction_defaults_counterclockwise_and_accepts_clockwise(self):
    with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
      args = [
        "--architecture",
        "tabular",
        "--output",
        str(Path(directory) / "setup.json"),
        "--checkpoint",
        "tactical",
        "--pairs",
        "1",
        "--iterations",
        "1",
      ]
      result = (None, None, np.zeros((1, 2), dtype=np.int8), 0)
      with (
        patch("junqi.setup_train._sample_games", return_value=result) as collect,
        patch("junqi.setup_train._reinforce_step"),
      ):
        main(args)
        main([*args, "--direction", "1"])
      self.assertEqual([call.kwargs["direction"] for call in collect.call_args_list], [-1, 1])

  def test_tabular_entry_trains_and_loads(self):
    with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
      path = Path(directory) / "setup.json"
      main(
        [
          "--architecture",
          "tabular",
          "--output",
          str(path),
          "--checkpoint",
          "tactical",
          "--opponent",
          "random",
          "--pairs",
          "2",
          "--batch-size",
          "2",
          "--iterations",
          "1",
        ]
      )
      policy = load_setup_policy(path)
      self.assertFalse(np.array_equal(policy.logits, SetupPolicy.prior().logits))
      for layout in policy.sample(np.random.default_rng(97), 8):
        self.assertEqual(deployment_mask(0, layout), 0)

  def test_neural_entry_imitates_trains_and_resumes(self):
    with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
      path, teacher = Path(directory) / "setup.pt", Path(directory) / "teacher.json"
      SetupPolicy.prior().save(teacher)
      main(
        [
          "--output",
          str(path),
          "--checkpoint",
          "tactical",
          "--opponent",
          "random",
          "--teacher-setup",
          str(teacher),
          "--imitation-layouts",
          "4",
          "--opponent-setup",
          str(teacher),
          "--pairs",
          "2",
          "--batch-size",
          "2",
          "--minibatch",
          "4",
          "--epochs",
          "1",
          "--iterations",
          "1",
          "--width",
          "16",
          "--depth",
          "1",
          "--heads",
          "2",
        ]
      )
      first = read_setup_checkpoint(path)
      self.assertEqual(first["iteration"], 1)
      self.assertEqual(first["config"]["direction"], -1)
      main(["--output", str(path), "--resume", str(path), "--iterations", "1"])
      resumed = read_setup_checkpoint(path)
      self.assertEqual(resumed["iteration"], 2)
      self.assertEqual(resumed["config"]["direction"], -1)
      self.assertTrue(
        any(not torch.equal(first["model"][key], value) for key, value in resumed["model"].items())
      )
      restored = load_setup_policy(path)
      for layout in restored.sample(np.random.default_rng(101), 8):
        self.assertEqual(deployment_mask(0, layout), 0)

  def test_neural_resume_honors_legacy_clockwise_direction(self):
    with TemporaryDirectory() as directory:
      path = Path(directory) / "setup.pt"
      common = ["--output", str(path), "--iterations", "0"]
      main([*common, "--width", "16", "--depth", "1", "--heads", "2", "--direction", "1"])
      original = read_setup_checkpoint(path)
      self.assertEqual(original["config"].pop("direction"), 1)
      torch.save(original, path)

      with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
        main([*common, "--resume", str(path), "--direction", "-1"])
      self.assertIn("checkpoint would change direction", stderr.getvalue())
      self.assertNotIn("direction", read_setup_checkpoint(path)["config"])

      main([*common, "--resume", str(path)])
      resumed = read_setup_checkpoint(path)
      self.assertEqual(resumed["config"]["direction"], 1)
      self.assertEqual(resumed["iteration"], original["iteration"])
      self.assertEqual(resumed["rng"], original["rng"])
      torch.testing.assert_close(resumed["model"], original["model"], rtol=0, atol=0)


if __name__ == "__main__":
  unittest.main()
