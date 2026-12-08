"""模型列表单循环、Elo 统计性质与可恢复对战工具。"""

import itertools
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from utils.elo import ELO_SCALE, fit_elo, layout_report, main


class EloTests(unittest.TestCase):
  def test_layout_rotation_only_changes_the_opening_seed(self):
    from junqi import judge
    from junqi.arena import evaluate

    with TemporaryDirectory() as folder:
      root = Path(folder)
      weights = [root / f"{name}.pt" for name in ("a", "b", "c")]
      for path in weights:
        path.touch()
      bank = root / "layouts.json"
      bank.write_text(
        json.dumps(
          {
            "format": "junqi-human-layouts-v2",
            "ruleset": "four-dark-v1",
            "layouts": judge.random_layouts(42).tolist(),
          }
        )
      )

      for rotate in (False, True):
        with self.subTest(rotate=rotate):
          output = root / ("rotated" if rotate else "fixed")
          args = [
            "--models",
            *map(str, weights),
            "--setup",
            str(bank),
            "--pairs",
            "1",
            "--output",
            str(output),
          ]
          if rotate:
            args.append("--rotate-layouts")

          # 固定每盘终局，使检查只依赖联赛传入的种子、换边与结果汇总。
          with (
            patch("junqi.agent.make_policy") as policy,
            patch("junqi.arena.play_leg", return_value=(np.array([1]), np.array([8]))),
            patch("junqi.arena.evaluate", wraps=evaluate) as play,
          ):
            policy.return_value.name = "test"
            main(args)
            calls = [c.kwargs for c in play.call_args_list]
          self.assertEqual(
            [c["layout_seed"] for c in calls], [43, 44, 45] if rotate else [None] * 3
          )
          self.assertTrue(all(c["seed"] == 42 and c["record_layouts"] for c in calls))
          report = json.loads((output / "layout-rates.json").read_text())
          self.assertEqual(report["recorded_games"], 6)
          self.assertEqual(sum(row["appearances"] for row in report["layouts"]), 24)
          with patch(
            "junqi.arena.evaluate", side_effect=AssertionError("completed match repeated")
          ):
            main([*args, "--resume"])

  def test_layout_rates_count_both_teams_draws_and_repeated_layouts(self):
    match = {
      "games": 4,
      "layout_pairs": [
        {"seats": [0, 1, 0, 2], "winners": [0, -1]},
        {"seats": [2, 0, 1, 2], "winners": [1, 1]},
      ],
    }
    report = layout_report([{"games": 16}, match], [[i] for i in range(4)])
    self.assertEqual(report["recorded_games"], 4)
    rows = report["layouts"]
    self.assertEqual(
      [(r["wins"], r["draws"], r["losses"]) for r in rows],
      [(4, 2, 0), (0, 1, 3), (2, 1, 3), (0, 0, 0)],
    )
    self.assertAlmostEqual(rows[0]["win_rate"], 4 / 6)
    self.assertIsNone(rows[3]["win_rate"])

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

  def test_two_dark_policy_receives_its_history_without_changing_other_views(self):
    import torch

    from junqi.agent import select_actions

    seen = []

    def policy(view, ids, *, return_outcome_logits):
      seen.append((view["history"].clone(), int(view["global"][0, 10])))
      return torch.zeros_like(ids, dtype=torch.float32), None

    obs = {"history": torch.arange(40).reshape(1, 4, 10), "global": torch.zeros(1, 12)}
    obs["global"][0, 10] = 4
    args = (obs, torch.tensor([[5, 9]]), torch.tensor([2]), torch.tensor([True]), True, "cpu")
    select_actions(policy, *args)
    policy.history_length = 2
    select_actions(policy, *args)
    policy.history_length = 0
    select_actions(policy, *args)
    torch.testing.assert_close(seen[0][0], obs["history"])
    torch.testing.assert_close(seen[1][0], obs["history"][:, -2:])
    self.assertEqual(seen[2][0].shape, (1, 0, 10))
    self.assertEqual([count for _, count in seen] + [int(obs["global"][0, 10])], [4, 2, 0, 4])

  def test_two_dark_standalone_arena_uses_the_longer_history_when_facing_a_reference(self):
    from types import SimpleNamespace

    from junqi.arena import evaluate_two

    current = SimpleNamespace(history_length=2)
    reference = SimpleNamespace(history_length=5)
    results = {
      "games": 3,
      "decisive": 0,
      "left_wins": 0,
      "right_wins": 0,
      "left_win_rate_all": 0.0,
      "right_win_rate_all": 0.0,
      "left_win_rate_decisive": 0.0,
      "right_win_rate_decisive": 0.0,
    }
    with (
      patch("torch.cuda.set_device"),
      patch(
        "junqi.arena.load_move_model",
        side_effect=[
          (current, {"update": 10, "config": {"history_limit": 2}}, "model"),
          (reference, {"update": 5, "config": {"history_limit": 5}}, "model"),
        ],
      ),
      patch("junqi.arena.play_pair", return_value=results) as play,
      patch("builtins.print"),
    ):
      evaluate_two(["--checkpoint", "new.pt", "--reference-checkpoint", "old.pt", "--games", "3"])
    self.assertEqual(
      [call.args[:2] for call in play.call_args_list],
      [(current, None), (None, current), (current, reference), (reference, current)],
    )
    self.assertEqual([call.args[4] for call in play.call_args_list], [2, 2, 5, 5])

  def test_two_dark_standalone_arena_rejects_nonpositive_game_count_before_cuda(self):
    from junqi.arena import evaluate_two

    with patch("torch.cuda.set_device") as set_device, self.assertRaises(SystemExit):
      evaluate_two(["--checkpoint", "unused.pt", "--games", "0"])
    set_device.assert_not_called()

  def test_two_dark_standalone_scores_only_terminal_results(self):
    import torch

    from junqi.arena import _play_teacher, play_pair

    state = torch.zeros(2, 12, dtype=torch.int32)
    state[:, 2] = 10
    state[0, 4] = 1
    state[0, 5] = -1
    arguments = (None, None, [None, None], [0, 1], 4, "cpu", 10, True, 0)
    with patch("junqi.arena.play_batch", return_value=state):
      for play in (play_pair, _play_teacher):
        with self.subTest(play=play), self.assertRaisesRegex(RuntimeError, "1 of 2 .* unfinished"):
          play(*arguments)
      state[1, 4] = 1
      self.assertEqual(play_pair(*arguments)["undecided_or_limit"], 1)
      self.assertEqual(_play_teacher(*arguments)["draws_or_limit"], 1)

  def test_two_dark_paired_results_follow_the_model_after_swapping_seats(self):
    from types import SimpleNamespace

    import torch

    from junqi.arena import evaluate_two_models

    candidate, opponent = SimpleNamespace(history_length=2), SimpleNamespace(history_length=5)
    layouts = np.arange(3 * 50, dtype=np.int32).reshape(3, 2, 25)
    calls = []

    def play(red, black, chunk, first, history, device, max_plies, deterministic, seed):
      calls.append((red, black, chunk, first.copy(), history))
      state = torch.zeros(len(chunk), 12, dtype=torch.int32)
      state[:, 2] = 10
      state[:, 4] = 1
      # 候选执红获胜；换到黑方后，首个开局和棋，其他开局红胜。
      if red is opponent and chunk[0, 0, 0] == 0:
        state[0, 5] = -1
      return state

    with patch("junqi.arena.play_batch", side_effect=play):
      result = evaluate_two_models(
        candidate, opponent, layouts=layouts, batch_size=2, seed=42, device="cpu"
      )
    self.assertEqual(
      [result[k] for k in ("wins", "draws", "losses", "games", "plies")], [3, 1, 2, 6, 60]
    )
    for forward, reverse in zip(calls[::2], calls[1::2]):
      self.assertIs(forward[0], reverse[1])
      self.assertIs(forward[1], reverse[0])
      np.testing.assert_equal(forward[2], reverse[2])
      np.testing.assert_equal(forward[3], reverse[3])
      self.assertEqual(forward[4], 5)
    np.testing.assert_equal(np.concatenate([c[3] for c in calls[::2]]), [0, 1, 0])

    with patch("junqi.arena.play_batch", return_value=torch.zeros(1, 12)):
      with self.assertRaisesRegex(RuntimeError, "terminal"):
        evaluate_two_models(
          candidate, opponent, layouts=layouts[:1], batch_size=1, seed=42, device="cpu"
        )

  def test_two_dark_checkpoint_tournament_and_resume_on_cuda(self):
    import torch

    from junqi import judge
    from junqi.networks import AtaraxosMoveNet

    ruleset = judge.two_dark.RULESET
    library = judge.rollout_library_path(ruleset)
    if not torch.cuda.is_available() or not Path(library).is_file():
      self.skipTest("需要双暗 CUDA 裁判")
    with TemporaryDirectory() as folder:
      root = Path(folder)
      bank = root / "layouts.npz"
      np.savez(bank, layouts=[judge.random_layouts(21, ruleset=ruleset)])
      paths = []
      for index, history in enumerate((2, 4, 6)):
        torch.manual_seed(index)
        config = dict(width=8, depth=1, heads=2, history_limit=history)
        model = AtaraxosMoveNet(width=8, depth=1, heads=2, history_length=history, ruleset=ruleset)
        checkpoint = dict(config=config, model=model.state_dict())
        if index == 1:
          checkpoint["ema_model"] = model.state_dict()
        paths.append(str(root / f"move-{index}.pt"))
        torch.save(checkpoint, paths[-1])
      output = root / "elo"
      args = [
        "--ruleset",
        ruleset,
        "--models",
        *paths,
        "--setup",
        str(bank),
        "--pairs",
        "1",
        "--parallel",
        "1",
        "--output",
        str(output),
      ]
      main(args)
      report = json.loads((output / "ratings.json").read_text())
      self.assertEqual(report["games"], 6)
      self.assertEqual(report["config"]["ruleset"], ruleset)
      self.assertTrue(report["config"]["cuda_sha256"])
      self.assertTrue(
        all(r["games"] == r["wins"] + r["draws"] + r["losses"] == 4 for r in report["rankings"])
      )
      with patch("junqi.arena.evaluate_two_models", side_effect=AssertionError("重复开赛")):
        main([*args, "--resume"])
      with self.assertRaises(SystemExit):
        main([*args, "--ruleset", "four-dark-v1", "--resume"])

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
