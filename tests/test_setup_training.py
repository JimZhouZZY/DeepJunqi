"""验证重组后的两类布阵入口、模仿、恢复与共用换边采样。"""

import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from junqi import deployment_mask
from junqi.checkpoint import read_setup_checkpoint
from junqi.setup_policy import SetupPolicy, load_setup_policy
from junqi.setup_training import main


class SetupTrainingTests(unittest.TestCase):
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
      main(["--output", str(path), "--resume", str(path), "--iterations", "1"])
      resumed = read_setup_checkpoint(path)
      self.assertEqual(resumed["iteration"], 2)
      self.assertTrue(
        any(not torch.equal(first["model"][key], value) for key, value in resumed["model"].items())
      )
      restored = load_setup_policy(path)
      for layout in restored.sample(np.random.default_rng(101), 8):
        self.assertEqual(deployment_mask(0, layout), 0)


if __name__ == "__main__":
  unittest.main()
