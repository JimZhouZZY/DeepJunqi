import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from utils.evaluation import eval_watch, schedule


def evaluation(games):
  return {
    "checkpoint_update": 50,
    "reference_update": 20,
    "games_per_case": games,
    "cases": [
      {"name": f"current_vs_{opponent}_seat{side}", "games": games, "current_score_all": score}
      for opponent, score in (("random", 0.75), ("reference", 0.25))
      for side in range(2)
    ],
  }


def test_game_count_is_validated_for_schedule_and_legacy_reports(tmp_path):
  path = tmp_path / "eval-50.json"
  report = evaluation(24)
  path.write_text(json.dumps(report), encoding="utf-8")
  assert schedule.eval_score(path, 50) == (0.5, 0.75, 0.25)
  assert schedule.eval_score(path, 50, games=24) == (0.5, 0.75, 0.25)
  assert schedule.eval_score(path, 50, games=512) == (None, None, None)
  assert schedule.fixed_reference_score(path, 50, 20, games=24) == 0.25
  assert schedule.random_evaluation_score(path, 50, games=24) == 0.75

  report["cases"][0]["games"] = 23
  path.write_text(json.dumps(report), encoding="utf-8")
  assert schedule.eval_score(path, 50) == (None, None, None)

  legacy = evaluation(512)
  del legacy["games_per_case"]
  path.write_text(json.dumps(legacy), encoding="utf-8")
  assert schedule.eval_score(path, 50) == (0.5, 0.75, 0.25)
  legacy["cases"][0]["name"] = legacy["cases"][1]["name"]
  path.write_text(json.dumps(legacy), encoding="utf-8")
  assert schedule.eval_score(path, 50) == (None, None, None)


def test_watcher_forwards_the_game_count_to_arena_and_summary(tmp_path, monkeypatch):
  checkpoint = tmp_path / "checkpoint-update-50.pt"
  args = SimpleNamespace(
    games=24,
    seed=10,
    device="cuda:0",
    reference_checkpoint=tmp_path / "reference.pt",
    reference_update=20,
    layout_library=tmp_path / "layouts.npz",
    run_dir=tmp_path,
    window_updates=50,
    base_update=0,
    base_env_steps=0,
    target_env_steps=1000,
  )
  commands = []

  def run(command, *, check):
    assert check
    commands.append(command)
    if "--output" in command:
      Path(command[command.index("--output") + 1]).write_text(
        json.dumps(evaluation(24)), encoding="utf-8"
      )
    else:
      monkeypatch.setattr(sys, "argv", command[1:])
      schedule.main()

  (tmp_path / "metrics.jsonl").write_text(
    json.dumps({"update": 50, "ranks": [{"steps": 180, "seconds": 2.0}]}) + "\n",
    encoding="utf-8",
  )
  monkeypatch.setattr(eval_watch, "checkpoint_update", lambda path: (50, 180))
  monkeypatch.setattr(eval_watch.subprocess, "run", run)
  monkeypatch.setattr(
    schedule, "checkpoint_meta", lambda path: {"update": 50, "env_steps_total": 180, "sha256": ""}
  )

  eval_watch.run_eval(args, 50, checkpoint, tmp_path)
  assert [command[command.index("--games") + 1] for command in commands] == ["24", "24"]
  summary = json.loads((tmp_path / "summary.jsonl").read_text(encoding="utf-8"))
  assert summary["combined_eval_score"] == 0.25
  assert summary["random_score_all"] == 0.75
  assert summary["fixed_reference_score_all"] == 0.25


def test_watcher_rejects_nonpositive_games_before_reading_checkpoints(tmp_path, monkeypatch):
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "eval_watch.py",
      "--run-dir",
      str(tmp_path),
      "--reference-checkpoint",
      "unused.pt",
      "--layout-library",
      "unused.npz",
      "--games",
      "0",
    ],
  )
  with patch.object(eval_watch, "checkpoint_update") as checkpoint, pytest.raises(SystemExit):
    eval_watch.main()
  checkpoint.assert_not_called()
  assert not (tmp_path / "evaluation-schedule").exists()
