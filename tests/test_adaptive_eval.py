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
    drain=False,
    backfill=None,
  )

  class Layouts:
    def sample(self, rng, count):
      return np.zeros((count, LAYOUT_SIZE), dtype=np.uint8)

  monkeypatch.setattr(adaptive_eval, "load_setup_policy", lambda _: Layouts())
  expected_opponents = ["strong"] * 6
  results = [(15, 3), (15, 3), (15, 2), (15, 3), (15, 3), (15, 3), (16, 4)]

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
    wins, draws = results[update - 1]
    outcomes = [1] * wins + [0] * draws + [-1] * (2 * args.pairs - wins - draws)
    diagnostics = {"quiet_limit_draws": 1}
    if update == 1:
      diagnostics.update(candidate_moves=500, candidate_quiet_reversals=25)
    return [
      {
        "outcomes": np.reshape(outcomes, (2, args.pairs)).tolist(),
        "plies": [[50] * args.pairs] * 2,
        "max_quiet": [[6] * args.pairs] * 2,
        "diagnostics": diagnostics,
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
  assert adaptive_eval._read(completed(1))[0]["diagnostics"] == {
    "quiet_limit_draws": 1,
    "quiet_limit_draw_rate": 0.05,
    "median_max_quiet_plies": 6.0,
  }
  assert not completed(2).exists()
  adaptive_eval._run(args)

  for update, streak in [(2, 2), (3, 0), (4, 1), (5, 2), (6, 3)]:
    if update > 2:
      source = add_checkpoint(update)
      adaptive_eval._run(args)
    (row,) = adaptive_eval._read(completed(update))
    assert row["strong_score_streak"] == streak
    assert row["score"] == (0.8 if update == 3 else 0.825)
    assert row["win_rate"] == 0.75
    if update == 5:
      # 旧报告保留当时的门槛与连胜记录，升级后按已保存赛果重算。
      legacy = {"strict_win_rate_threshold": 0.9, "consecutive_snapshots": 3}
      protocol_path = report_dir / "protocol.json"
      adaptive_eval.write_json(
        protocol_path, dict(adaptive_eval._read(protocol_path), promotion=legacy)
      )
      for number in (4, 5):
        (previous,) = adaptive_eval._read(completed(number))
        del previous["strong_score_streak"]
        adaptive_eval.write_json(
          completed(number), [dict(previous, promotion=legacy, strong_win_streak=0)]
        )
  frozen = report_dir / "frozen" / source.name
  assert frozen.read_bytes() == source.read_bytes()
  assert adaptive_eval._read(report_dir / "protocol.json")["promotion"] == {
    "strict_score_threshold": 0.8,
    "consecutive_snapshots": 3,
  }
  assert adaptive_eval._read(completed(5))[0]["promotion"] == legacy
  source.unlink()
  assert frozen.read_bytes() == b"6"

  expected_opponents.append(str(frozen))
  add_checkpoint(7)
  adaptive_eval._run(args)
  (row,) = adaptive_eval._read(completed(7))
  assert row["games"] == 20 and row["opponent_update"] == 6
  assert row["wins"] == 16 and row["win_rate"] == 0.8
  assert row["score"] == 0.9 and row["paired_bootstrap_95"]
  assert row["strong_score_streak"] == 0
  assert row["diagnostics"]["quiet_limit_draw_rate"] == 0.05

  add_checkpoint(8, frozen.read_bytes())
  adaptive_eval._run(args)
  assert not completed(8).exists()
  assert not (report_dir / "pending.json").exists()


def test_manually_selected_opponent_requires_a_matching_completed_report(tmp_path):
  snapshots = tmp_path / "trainer"
  snapshots.mkdir()
  report_dir = tmp_path / "eval"
  report_dir.mkdir()
  source = snapshots / "checkpoint_0012.pt"
  source.write_bytes(b"evaluated checkpoint")
  digest = adaptive_eval.file_hash(source)
  report = {
    "candidate": source.name,
    "candidate_update": 12,
    "candidate_sha256": digest,
    "evaluation_completed_at": "2026-11-30T11:02:41+08:00",
  }
  selection = report_dir / "frozen_opponent.json"
  adaptive_eval.write_json(selection, {"candidate_update": 12, "candidate_sha256": digest})
  with pytest.raises(ValueError, match="no matching completed evaluation"):
    adaptive_eval._freeze_opponent(
      [dict(report, evaluation_completed_at=None)], snapshots, report_dir
    )

  frozen = report_dir / "frozen" / source.name
  expected = str(frozen), 12, digest
  assert adaptive_eval._freeze_opponent([report], snapshots, report_dir) == expected
  source.unlink()
  assert adaptive_eval._freeze_opponent([report], snapshots, report_dir) == expected
  with pytest.raises(ValueError, match="no matching completed evaluation"):
    adaptive_eval._freeze_opponent(
      [dict(report, candidate_sha256="different")], snapshots, report_dir
    )


def _protocol_args(tmp_path, **overrides):
  setup = tmp_path / "holdout.json"
  setup.write_text("test fixture", encoding="utf-8")
  report_dir = tmp_path / "panel"
  report_dir.mkdir(exist_ok=True)
  defaults = dict(
    run_dir=tmp_path / "trainer",
    report_dir=report_dir,
    setup=setup,
    pairs=10,
    seed=2026111399,
    batch_size=10,
    history_length=64,
    devices=["cpu"],
    drain=False,
    backfill=None,
  )
  return Namespace(**{**defaults, **overrides})


def test_the_judge_fingerprint_is_stable_across_calls():
  # 面板拿它判断“还是同一套规则吗”，所以同一个引擎必须每次给出同一个值。
  assert adaptive_eval.judge_fingerprint() == adaptive_eval.judge_fingerprint()
  assert len(adaptive_eval.judge_fingerprint()) == 16


def test_the_fingerprint_follows_the_rules_not_the_seed():
  # 换探针的种子要换指纹，否则它根本没在看裁判。
  assert adaptive_eval.judge_fingerprint(seed=1) != adaptive_eval.judge_fingerprint(seed=2)


def test_a_panel_written_by_another_judge_is_refused(tmp_path):
  args = _protocol_args(tmp_path)
  adaptive_eval._validate_protocol(args)
  path = args.report_dir / "protocol.json"
  stored = adaptive_eval._read(path)
  assert stored["judge_fingerprint"] == adaptive_eval.judge_fingerprint()
  adaptive_eval.write_json(path, dict(stored, judge_fingerprint="0123456789abcdef"))
  with pytest.raises(ValueError, match="the rules differ"):
    adaptive_eval._validate_protocol(args)


def test_a_panel_from_before_the_fingerprint_adopts_the_current_judge(tmp_path):
  # 指纹是后加的：先前写下的面板里没有这一项，不该因此拒绝继续。
  args = _protocol_args(tmp_path)
  adaptive_eval._validate_protocol(args)
  path = args.report_dir / "protocol.json"
  stored = adaptive_eval._read(path)
  del stored["judge_fingerprint"]
  adaptive_eval.write_json(path, stored)
  adaptive_eval._validate_protocol(args)
  assert adaptive_eval._read(path)["judge_fingerprint"] == adaptive_eval.judge_fingerprint()


def test_draining_takes_every_checkpoint_past_the_last_report(tmp_path):
  run = tmp_path / "trainer"
  run.mkdir()
  for update in (4, 6, 8):
    (run / f"checkpoint_{update:06d}.pt").write_bytes(str(update).encode())
  reports = [{"candidate_update": 4}]

  def updates(drain):
    return sorted(
      adaptive_eval._snapshot_update(path)
      for path in adaptive_eval.pending_snapshots(run, reports, drain)
    )

  assert updates(drain=True) == [6, 8]
  # 不排空时只看最新的那个，积压的 6 就留到下一次。
  assert updates(drain=False) == [8]
  assert sorted(
    adaptive_eval._snapshot_update(path)
    for path in adaptive_eval.pending_snapshots(run, [], drain=True)
  ) == [4, 6, 8]


def test_backfill_takes_the_gaps_a_sparse_panel_left_behind(tmp_path):
  # 面板按 4 的间隔走过一遍之后想加密：中间那些检查点的代数都小于最后一份报告，
  # 排空那条路按代数向前取，会把它们全部当成旧的跳过。
  run = tmp_path / "trainer"
  run.mkdir()
  for update in (4, 6, 8, 10, 12):
    (run / f"checkpoint_{update:06d}.pt").write_bytes(str(update).encode())
  reports = [{"candidate_update": 4}, {"candidate_update": 8}, {"candidate_update": 12}]

  def updates(**kwargs):
    return [
      adaptive_eval._snapshot_update(path)
      for path in adaptive_eval.pending_snapshots(run, reports, **kwargs)
    ]

  assert updates(drain=True) == []
  # 从旧到新，这样一边评一边就把空档从左往右填上。
  assert updates(drain=False, backfill=0) == [6, 10]
  # 补密不挑排空：两个都给时也只看“有没有报告”。
  assert updates(drain=True, backfill=0) == [6, 10]
  # 起点把更早的空档挡在外面：收件箱里的旧检查点不该被顺手评一遍。
  assert updates(drain=False, backfill=10) == [10]
  # backfill=0 不是“没给”：零也要走补密这条路，不能被当成假值。没给时还是老样子，
  # 不排空就只看最新的那个。
  assert updates(drain=False, backfill=None) == [12]
  # 全评过了就什么都不剩，而不是把最新的那个再评一遍。
  assert not [
    adaptive_eval._snapshot_update(path)
    for path in adaptive_eval.pending_snapshots(
      run, [{"candidate_update": u} for u in (4, 6, 8, 10, 12)], drain=False, backfill=0
    )
  ]


def test_revision_json_can_seal_a_panel_against_another_judge(tmp_path):
  # 旧面板的协议里没有指纹，不该因此被新裁判顺手认领：换代时在 revision.json
  # 里记下旧指纹，这一次补写就该被拦住。
  args = _protocol_args(tmp_path)
  adaptive_eval._validate_protocol(args)
  path = args.report_dir / "protocol.json"
  stored = adaptive_eval._read(path)
  del stored["judge_fingerprint"]
  adaptive_eval.write_json(path, stored)
  adaptive_eval.write_json(
    args.report_dir / "revision.json", {"judge_fingerprint": "0123456789abcdef"}
  )
  with pytest.raises(ValueError, match="the rules differ"):
    adaptive_eval._validate_protocol(args)
  assert "judge_fingerprint" not in adaptive_eval._read(path)


def test_an_empty_inbox_and_a_drained_one_read_differently(tmp_path, capsys, monkeypatch):
  # 排空到头时 inbox 里还有上百个检查点，报成“一个都还没有”会让人以为同步断了。
  monkeypatch.setattr(
    adaptive_eval, "_freeze_opponent", lambda *_: (adaptive_eval.STRONG, None, None)
  )
  args = _protocol_args(tmp_path)
  args.run_dir.mkdir()
  adaptive_eval._run(args)
  assert "no numbered checkpoint yet" in capsys.readouterr().out

  args.drain = True
  (args.run_dir / "checkpoint_000008.pt").write_bytes(b"8")
  adaptive_eval.write_json(
    args.report_dir / "checkpoint_000008.json",
    [{"candidate_update": 8, "candidate_sha256": "x", "evaluation_completed_at": "now"}],
  )
  adaptive_eval._run(args)
  assert "no numbered checkpoint past 8" in capsys.readouterr().out
