"""绘图脚本要同时吃两暗与四暗的指标，且不改两暗的既有版面。"""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "utils/two_dark_page/plot_training.py"

spec = importlib.util.spec_from_file_location("plot_training", SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def four_dark_row(update, weight, loss=3.5):
  return {
    "update": update,
    "stage": "ppo",
    "games": 12288,
    "draws": 968,
    "plies": 5598407,
    "total_plies": 65365079328,
    "max_plies": 800,
    "rollout_seconds": 54.5,
    "optimize_seconds": 36.9,
    "plies_per_second": 61234.5,
    "policy_loss": 0.003,
    "value_loss": 0.8,
    "entropy": 2.06,
    "grad_norm": 0.48,
    "clip_rate": 1.0,
    "replay_weight": weight,
    "replay_loss": loss,
  }


def two_dark_row(update):
  rank = {
    "steps": 40000,
    "envs": 256,
    "decisive": 180,
    "seconds": 12.0,
    "rollout_horizon": 202,
    "loss": 1.2,
    "policy_loss": 0.4,
    "value_loss": 0.8,
    "entropy": 2.4,
  }
  return {"update": update, "env_steps_total": 80000 * update, "ranks": [rank, dict(rank)]}


class ShapeTests(unittest.TestCase):
  def test_the_two_shapes_are_told_apart_by_the_ranks_key(self):
    self.assertTrue(plot.is_two_dark(two_dark_row(1)))
    self.assertFalse(plot.is_two_dark(four_dark_row(10800, 0.0022)))

  def test_four_dark_rows_become_the_fields_the_panels_ask_for(self):
    [entry] = plot.aggregate_metrics([four_dark_row(10800, 0.0022)])
    self.assertEqual(entry["update"], 10800)
    self.assertEqual(entry["env_steps_total"], 65365079328)
    self.assertAlmostEqual(entry["no_decisive_result_rate"], 968 / 12288)
    self.assertAlmostEqual(entry["decisive_rate"], 1 - 968 / 12288)
    self.assertAlmostEqual(entry["plies_per_game"], 5598407 / 12288)
    self.assertAlmostEqual(entry["slot_utilization"], 5598407 / (12288 * 800))
    self.assertAlmostEqual(entry["replay_loss"], 3.5)
    self.assertAlmostEqual(entry["replay_weight_scaled"], 0.22)

  def test_the_hold_window_contributes_no_cross_entropy_point(self):
    # λ=0 时根本不取辅助批，写下的 0.0 是占位的，画进去会把纵轴拉到零。
    [held, running] = plot.aggregate_metrics(
      [four_dark_row(10800, 0.0, loss=0.0), four_dark_row(10801, 0.0022, loss=3.9)]
    )
    self.assertNotIn("replay_loss", held)
    self.assertEqual(held["replay_weight"], 0.0)
    self.assertAlmostEqual(running["replay_loss"], 3.9)

  def test_two_dark_rows_still_go_through_the_rank_path(self):
    [entry] = plot.aggregate_metrics([two_dark_row(1)])
    self.assertEqual(entry["games"], 512)
    self.assertAlmostEqual(entry["loss"], 1.2)
    self.assertNotIn("replay_loss", entry)


class CommandLineTests(unittest.TestCase):
  def render(self, rows, summary_exists):
    with TemporaryDirectory() as tmp:
      tmp = Path(tmp)
      metrics = tmp / "metrics.jsonl"
      metrics.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
      summary = tmp / "summary.jsonl"
      if summary_exists:
        summary.write_text("", encoding="utf-8")
      output = tmp / "chart.svg"
      done = subprocess.run(
        [
          sys.executable,
          str(SCRIPT),
          "--metrics",
          str(metrics),
          "--summary",
          str(summary),
          "--output",
          str(output),
        ],
        capture_output=True,
        text=True,
        check=True,
      )
      return json.loads(done.stdout), output.read_text(encoding="utf-8")

  def test_a_missing_summary_still_renders(self):
    # 四暗这条线没有定期评测摘要，不该因此画不出图。
    report, svg = self.render([four_dark_row(10800, 0.0022)], summary_exists=False)
    self.assertEqual(report["metrics_rows"], 1)
    self.assertEqual(report["evaluation_rows"], 0)
    self.assertIn("Recorder cross entropy", svg)
    self.assertIn("Four-player dark Junqi", svg)

  def test_two_dark_keeps_its_own_panels(self):
    _, svg = self.render([two_dark_row(i) for i in range(1, 6)], summary_exists=True)
    self.assertIn("Two-player dark Junqi", svg)
    self.assertNotIn("Recorder cross entropy", svg)
    self.assertNotIn("Game length", svg)


if __name__ == "__main__":
  unittest.main()
