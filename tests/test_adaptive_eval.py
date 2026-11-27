from argparse import Namespace

import numpy as np
import pytest

from junqi import LAYOUT_SIZE
from utils import adaptive_eval


def test_eval_freezes_latest_qualifying_snapshot_and_recovers_pending(tmp_path, monkeypatch):
  run = tmp_path / "trainer"
  run.mkdir()
  report_dir = tmp_path / "eval"
  setup_path = tmp_path / "holdout.json"
  setup_path.write_text("test fixture", encoding="utf-8")
  args = Namespace(
    run_dir=run,
    report_dir=report_dir,
    setup=setup_path,
    pairs=10,
    seed=2026111399,
    batch_size=10,
    history_length=64,
    devices=["cpu"],
  )

  class Layouts:
    def sample(self, rng, count):
      return np.zeros((count, LAYOUT_SIZE), dtype=np.uint8)

  monkeypatch.setattr(adaptive_eval, "load_setup_policy", lambda _: Layouts())
  expected_opponents = ["strong"] * 6
  scores = [19, 19, 18, 19, 19, 19, 16]

  def completed(update):
    return report_dir / f"checkpoint_{update:06d}.json"

  def add_checkpoint(update, payload=None):
    path = run / f"checkpoint_{update:06d}.pt"
    path.write_bytes(payload if payload is not None else str(update).encode())
    return path

  def fake_games(args, checkpoint, manifest, directory, layouts):
    update = manifest["candidate_update"]
    expected = expected_opponents[update - 1]
    assert manifest["opponent"] == expected
    outcomes = [1] * scores[update - 1] + [0] * (args.pairs * 2 - scores[update - 1])
    return [
      {
        "outcomes": np.reshape(outcomes, (2, args.pairs)).tolist(),
        "plies": [[50] * args.pairs] * 2,
        "max_quiet": [[6] * args.pairs] * 2,
        "diagnostics": dict(candidate_moves=500, candidate_quiet_reversals=25, quiet_limit_draws=0),
        "wall_seconds": 1.0,
      }
    ]

  def interrupted(*args):
    raise RuntimeError("interrupted")

  add_checkpoint(1)
  monkeypatch.setattr(adaptive_eval, "_play_shards", interrupted)
  with pytest.raises(RuntimeError, match="interrupted"):
    adaptive_eval._run(args)
  add_checkpoint(2)
  monkeypatch.setattr(adaptive_eval, "_play_shards", fake_games)
  adaptive_eval._run(args)
  assert completed(1).is_file()
  assert not completed(2).exists()
  adaptive_eval._run(args)

  for update, streak in [(2, 2), (3, 0), (4, 1), (5, 2), (6, 3)]:
    if update > 2:
      source = add_checkpoint(update)
      adaptive_eval._run(args)
    (row,) = adaptive_eval._read(completed(update))
    assert row["strong_win_streak"] == streak
  frozen = report_dir / "frozen" / source.name
  assert frozen.read_bytes() == source.read_bytes()
  source.unlink()
  assert frozen.read_bytes() == b"6"

  expected_opponents.append(str(frozen))
  add_checkpoint(7)
  adaptive_eval._run(args)
  (row,) = adaptive_eval._read(completed(7))
  assert row["games"] == 20 and row["opponent_update"] == 6
  assert row["wins"] == 16 and row["win_rate"] == 0.8
  assert row["score"] == 0.9 and row["paired_bootstrap_95"]
  assert row["strong_win_streak"] == 0
  assert row["diagnostics"]["candidate_quiet_reversal_rate"] == 0.05

  add_checkpoint(8, frozen.read_bytes())
  adaptive_eval._run(args)
  assert not completed(8).exists()
  assert not (report_dir / "pending.json").exists()


def test_windowed_heuristic_receives_declared_public_history():
  class Policy:
    history_length = 32

    def __call__(self, view, ids, offsets, rng):
      assert view["history"].shape == (2, 32, 5)
      np.testing.assert_array_equal(view["global"][:, 10], [10, 32])
      assert np.all(view["history"][:, 0] == 32)

  board = np.zeros((2, 12), dtype=np.int32)
  board[:, 10] = [10, 40]
  history = np.arange(64)[None, :, None] * np.ones((2, 64, 5), dtype=np.int32)
  view = {"global": board, "history": history}
  adaptive_eval._WindowedHeuristic(Policy())(view, None, None, None)
  np.testing.assert_array_equal(board[:, 10], [10, 40])
