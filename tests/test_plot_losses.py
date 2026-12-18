"""损失-代数图要按代数画，且不把保持段的占位 0 当成交叉熵。"""

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "utils/two_dark_page/plot_losses.py"

spec = importlib.util.spec_from_file_location("plot_losses", SCRIPT)
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


def row(update, weight=0.0, loss=0.0):
  return {
    "update": update,
    "policy_loss": -0.0005,
    "value_loss": 0.8,
    "entropy": 2.0,
    "approx_kl": 0.005,
    "behavior_kl": 0.005,
    "grad_norm": 0.47,
    "clip_rate": 1.0,
    "replay_weight": weight,
    "replay_loss": loss,
  }


class LossChart(unittest.TestCase):
  def test_generation_is_the_update_plus_the_source(self):
    self.assertEqual(plot.generation(10800), 11180)

  def test_the_moving_median_ignores_a_spike(self):
    rows = [{"x": value} for value in (1.0, 1.0, 50.0, 1.0, 1.0)]
    plot.smooth(rows, "x", 5)
    self.assertEqual(rows[2]["x_smooth"], 1.0)

  def test_decimation_reports_the_step_so_the_line_is_not_broken(self):
    rows = [{"update": index} for index in range(100)]
    drawn, step = plot.decimate(rows, 10)
    self.assertEqual(step, 10)
    self.assertEqual([entry["update"] for entry in drawn[:3]], [0, 10, 20])
    # 步长交给 panel 后，相邻点才算连续，否则整条线会散成孤点。
    self.assertEqual(len(plot_groups(drawn, step)), 1)

  def test_full_data_is_not_decimated(self):
    rows = [{"update": index} for index in range(10)]
    drawn, step = plot.decimate(rows, 100)
    self.assertEqual(step, 1)
    self.assertEqual(len(drawn), 10)

  def test_coverage_counts_only_rows_that_have_the_field(self):
    rows = [{"a": 1}, {}, {"a": None}, {"a": 2}]
    self.assertEqual(plot.covered(rows, "a"), 0.5)


def plot_groups(rows, step):
  from plot_training import contiguous_groups

  return contiguous_groups(rows, "update", step)


class Rendering(unittest.TestCase):
  def render(self, rows, *extra):
    with TemporaryDirectory() as directory:
      metrics = Path(directory) / "metrics.jsonl"
      metrics.write_text("\n".join(json.dumps(entry) for entry in rows) + "\n", encoding="utf-8")
      output = Path(directory) / "losses.svg"
      subprocess.run(
        [sys.executable, str(SCRIPT), "--metrics", str(metrics), "--output", str(output), *extra],
        check=True,
        capture_output=True,
      )
      return output.read_text(encoding="utf-8")

  def test_the_hold_window_leaves_the_cross_entropy_panel_out(self):
    """保持段写下的 replay_loss 是占位的 0，画进去会把纵轴拉到零。"""
    svg = self.render([row(update) for update in range(10800, 10830)])
    self.assertNotIn("recorder CE", svg)

  def test_a_ramped_run_gets_the_cross_entropy_panel(self):
    rows = [row(update) for update in range(10800, 10820)]
    rows += [
      row(update, 0.002, 4.1 - 0.01 * index) for index, update in enumerate(range(10820, 10900))
    ]
    svg = self.render(rows)
    self.assertIn("recorder CE", svg)

  def test_the_axis_is_labelled_in_generations(self):
    svg = self.render([row(update) for update in range(10800, 10830)])
    self.assertIn("11,180", svg)
    self.assertNotIn(">10,800<", svg)

  def test_a_range_outside_the_data_is_refused(self):
    with self.assertRaises(subprocess.CalledProcessError):
      self.render([row(update) for update in range(10800, 10810)], "--since", "99999")


if __name__ == "__main__":
  unittest.main()
