"""模型列表单循环、Elo 统计性质与可恢复对战工具。"""

import itertools
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from utils.elo import ELO_SCALE, fit_elo, main


class EloTests(unittest.TestCase):
  def test_model_list_requires_distinct_files_and_existing_files(self):
    with TemporaryDirectory() as folder:
      base = ["--output", str(Path(folder) / "result"), "--models"]
      for models in (["a.pt"], ["a.pt", "./a.pt"], ["missing-a.pt", "missing-b.pt"]):
        with self.subTest(models=models), self.assertRaises(SystemExit):
          main([*base, *models])

  def test_fit_recovers_known_logistic_scores_independent_of_match_order(self):
    names = ["weak", "anchor", "strong"]
    expected = {"weak": 1300, "anchor": 1500, "strong": 1700}
    matches = []
    for left, right in itertools.combinations(names, 2):
      score = 1 / (1 + 10 ** ((expected[right] - expected[left]) / 400))
      wins = round(100_000 * score)
      matches.append(dict(left=left, right=right, wins=wins, draws=0, losses=100_000 - wins))
    fitted = fit_elo(names, matches, "anchor", prior_sigma=10_000)
    self.assertEqual([row["name"] for row in fitted], ["strong", "anchor", "weak"])
    for row in fitted:
      self.assertAlmostEqual(row["elo"], expected[row["name"]], delta=0.02)
    flipped = [
      dict(
        left=row["right"],
        right=row["left"],
        wins=row["losses"],
        draws=row["draws"],
        losses=row["wins"],
      )
      for row in reversed(matches)
    ]
    np.testing.assert_allclose(
      [row["elo"] for row in fit_elo(names[::-1], flipped, "anchor")],
      [row["elo"] for row in fit_elo(names, matches, "anchor")],
      rtol=0,
      atol=1e-8,
    )

  def test_draws_are_half_points_and_perfect_results_stay_finite(self):
    draws = [dict(left="a", right="b", wins=0, draws=20, losses=0)]
    for row in fit_elo(["a", "b"], draws, "a"):
      self.assertEqual(row["elo"], 1500)
      self.assertEqual(row["score"], 0.5)
    perfect = [dict(left="a", right="b", wins=20, draws=0, losses=0)]
    rows = fit_elo(["a", "b"], perfect, "b")
    self.assertTrue(all(math.isfinite(row["elo"]) for row in rows))
    self.assertGreater(rows[0]["elo"], 1500)
    self.assertAlmostEqual(ELO_SCALE * math.log(10), 400)

  def test_disconnected_or_invalid_results_cannot_get_comparable_ratings(self):
    match = dict(left="a", right="b", wins=1, draws=0, losses=0)
    with self.assertRaisesRegex(ValueError, "disconnected"):
      fit_elo(["a", "b", "c"], [match], "a")
    for changes in (dict(wins=-1), dict(wins=1.5), dict(right="a"), dict(right="missing")):
      with self.assertRaises(ValueError):
        fit_elo(["a", "b"], [match | changes], "a")

  def test_real_checkpoint_matches_resume_after_interruption(self):
    import torch

    from junqi.arena import evaluate
    from junqi.checkpoint import atomic_save
    from junqi.networks import PolicyValueNet

    with TemporaryDirectory() as folder:
      root = Path(folder)
      snapshots = root / "snapshots"
      snapshots.mkdir()
      for step in (1, 101, 201):
        torch.manual_seed(step)
        model = PolicyValueNet(width=8, history_length=2)
        atomic_save(
          {"model_config": {"width": 8, "history_length": 2}, "model": model.state_dict()},
          snapshots / f"checkpoint_{step}.pt",
        )
      args = [
        "--models",
        *[str(snapshots / f"checkpoint_{step}.pt") for step in (1, 101, 201)],
        "--pairs",
        "2",
        "--output",
        str(root / "result"),
      ]
      calls = 0

      def interrupted(*arguments, **options):
        nonlocal calls
        calls += 1
        if calls == 2:
          raise ValueError("simulated engine failure")
        return evaluate(*arguments, **options)

      with patch("junqi.arena.evaluate", side_effect=interrupted):
        with self.assertRaisesRegex(RuntimeError, "match 2") as failure:
          main(args)
      self.assertIsInstance(failure.exception.__cause__, ValueError)
      self.assertEqual(len(list((root / "result/matches").glob("*.json"))), 1)
      self.assertFalse((root / "result/ratings.json").exists())
      with patch("junqi.arena.evaluate", wraps=evaluate) as remaining:
        main([*args, "--resume"])
      self.assertEqual(remaining.call_count, 2)
      report = json.loads((root / "result/ratings.json").read_text())
      self.assertEqual(report["games"], 12)
      self.assertEqual(len(report["rankings"]), 3)
      self.assertTrue(all(row["games"] == 8 for row in report["rankings"]))
      anchor = next(row for row in report["rankings"] if row["name"] == "checkpoint_1")
      self.assertEqual(anchor["elo"], 1500)
      with patch("junqi.arena.evaluate", side_effect=AssertionError("completed match repeated")):
        main([*args, "--resume"])
      with self.assertRaises(SystemExit):
        main([*args, "--resume", "--pairs", "3"])
      weight = snapshots / "checkpoint_1.pt"
      original = weight.read_bytes()
      try:
        weight.write_bytes(original + b"changed")
        with self.assertRaises(SystemExit):
          main([*args, "--resume"])
      finally:
        weight.write_bytes(original)

      # 真正启动两个 spawn 进程，核对赛果不随进程分配和模型缓存顺序改变。
      parallel_args = [*args]
      parallel_args[-1] = str(root / "parallel")
      main([*parallel_args, "--parallel", "2"])
      parallel = json.loads((root / "parallel/ratings.json").read_text())
      self.assertEqual(parallel["rankings"], report["rankings"])
      for path in (root / "result/matches").glob("*.json"):
        serial_match = json.loads(path.read_text())
        parallel_match = json.loads((root / "parallel/matches" / path.name).read_text())
        for key in ("left", "right", "wins", "draws", "losses", "plies"):
          self.assertEqual(serial_match[key], parallel_match[key])

      same_names = []
      for name in ("first", "second"):
        directory = root / name
        directory.mkdir()
        checkpoint = directory / "latest.pt"
        checkpoint.write_bytes(original)
        same_names.append(str(checkpoint))
      main(["--models", *same_names, "--pairs", "1", "--output", str(root / "same-names")])
      same_names_report = json.loads((root / "same-names/ratings.json").read_text())
      self.assertEqual(same_names_report["games"], 2)
      self.assertEqual(len({row["name"] for row in same_names_report["rankings"]}), 2)


if __name__ == "__main__":
  unittest.main()
