"""复盘吻合率评测与分歧挖掘。测试棋局由裁判生成，策略是确定性的替身。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from junqi import PASS_ACTION, SEATS, judge, transform_action
from junqi.agent import four_dark_policy_inputs
from tests.test_import_replays import encode_jgs, scripted_game
from utils import replay_agreement
from utils.web_session import load_scenarios


class FirstMovePolicy:
  """把几乎全部概率放在模型动作编号最小的一手上，价值随手数递增。"""

  history_length = 4

  def predict(self, observation, ids, offsets):
    counts = np.diff(offsets)
    logits = np.full((len(counts), counts.max()), -30.0, dtype=np.float32)
    logits[:, 0] = 0
    self.batches = getattr(self, "batches", 0) + 1
    assert observation["history"].shape[1:] == (self.history_length, 10)
    ply = observation["global"][:, 2].astype(np.float32)
    return None, logits, np.stack([-ply, np.zeros_like(ply), ply], axis=1) / 20


def hero_decisions(game, hero):
  """独立重放一局，列出录制者每次走子时该走法是否为模型动作编号最小的一手。"""
  record = judge.record(game)
  replayed = judge.replay(**{**record, "actions": []})
  expected = []
  for action in record["actions"].tolist():
    if replayed.turn == hero and action < PASS_ACTION:
      _, model_actions, actions = four_dark_policy_inputs(replayed, 4)
      chosen = int(np.flatnonzero(actions == transform_action(action, -hero))[0])
      expected.append((replayed.ply, action, chosen == 0, len(actions)))
    replayed.step(action)
  return expected


class ReplayAgreementTests(unittest.TestCase):
  def test_collect_and_report_follow_the_recorder_through_shards(self):
    games = {"alpha2024": scripted_game(41), "beta2025": scripted_game(43, plies=80)}
    with TemporaryDirectory() as tmp:
      root = Path(tmp)
      source = root / "jgs"
      source.mkdir()
      for name, game in games.items():
        (source / f"{name}.jgs").write_bytes(encode_jgs(game, recorder=2))
      (source / "broken.jgs").write_bytes(b"junk")
      parts = []
      for shard in range(2):
        parts.append(root / f"part-{shard}.npz")
        replay_agreement.collect(
          source, FirstMovePolicy(), parts[-1], batch_size=7, shard=shard, shards=2
        )
      rows, names, results, heroes = replay_agreement._load(parts)
      self.assertEqual(sorted(names), sorted(games))
      self.assertEqual(heroes.tolist(), [2, 2])
      # 两局都没有打完。
      self.assertEqual(results.tolist(), [2, 2])
      for index, name in enumerate(names):
        expected = hero_decisions(games[name], 2)
        mask = rows["game"] == index
        self.assertEqual(rows["ply"][mask].tolist(), [item[0] for item in expected])
        self.assertEqual(rows["action"][mask].tolist(), [item[1] for item in expected])
        self.assertEqual((rows["rank"][mask] == 1).tolist(), [item[2] for item in expected])
        self.assertEqual(rows["legal"][mask].tolist(), [item[3] for item in expected])
        self.assertTrue((rows["seat"][mask] == 2).all())
      np.testing.assert_allclose(rows["top_probability"], 1, atol=1e-6)
      # 价值是胜率减负率。
      scaled = rows["ply"] / 20
      expected_value = 2 * np.sinh(scaled) / (2 * np.cosh(scaled) + 1)
      np.testing.assert_allclose(rows["value"], expected_value, atol=1e-5)

      output = root / "report"
      replay_agreement.report(
        parts, output, source=source, top_probability=0.9, probability=0.02, swing=0.05, examples=2
      )
      summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
      overall = summary["overall"]
      self.assertEqual(overall["decisions"], len(rows["game"]))
      self.assertAlmostEqual(overall["top1"], float((rows["rank"] == 1).mean()))
      self.assertEqual(set(summary["by_year"]), {"2024", "2025"})
      self.assertEqual(
        sum(bucket["decisions"] for bucket in summary["by_ply"].values()), overall["decisions"]
      )
      # 替身策略只认一手，录制者走别的都是尖锐分歧；价值只升不降，全部归入模型低估。
      sharp = int((rows["rank"] > 1).sum())
      self.assertEqual(summary["disagreements"]["sharp_disagreements"], sharp)
      self.assertEqual(summary["disagreements"]["recorder_mistakes"], 0)
      lines = (output / "sharp_disagreements.jsonl").read_text(encoding="utf-8").splitlines()
      self.assertEqual(len(lines), sharp)
      entry = json.loads(lines[0])
      self.assertIn(entry["replay"], games)
      self.assertNotEqual(entry["recorder_action"], entry["model_action"])

      scenarios = load_scenarios([output / "scenarios.json"])
      self.assertEqual(len(scenarios), min(2, summary["disagreements"]["model_blind_spots"]))
      for scenario in scenarios:
        ply = scenario.metadata["target_ply"]
        game = scenario.game_at(ply)
        self.assertEqual(game.turn, 2)
        (expected,) = scenario.metadata["expected_actions"]
        self.assertIn(
          expected, [transform_action(int(a), 2) for a in game.legal_actions(canonical=True)]
        )
        self.assertNotEqual(scenario.actions[ply], expected)

  def test_only_moves_by_the_recorder_are_scored(self):
    game = scripted_game(41)
    with TemporaryDirectory() as tmp:
      source = Path(tmp) / "one.jgs"
      for recorder in range(SEATS):
        source.write_bytes(encode_jgs(game, recorder=recorder))
        output = Path(tmp) / f"seat-{recorder}.npz"
        replay_agreement.collect(source, FirstMovePolicy(), output)
        rows, _, _, heroes = replay_agreement._load([output])
        self.assertEqual(heroes.tolist(), [recorder])
        self.assertEqual(len(rows["game"]), len(hero_decisions(game, recorder)))


if __name__ == "__main__":
  unittest.main()
