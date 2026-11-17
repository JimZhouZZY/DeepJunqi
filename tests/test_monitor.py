"""Check that periodic cleanup preserves recoverable and referenced models."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from junqi.monitor import _SHANGHAI, _checkpoint, _prune_snapshots, main


class MonitorTests(unittest.TestCase):
    def test_new_panel_writes_report_even_if_legacy_report_exists(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root / "checkpoint_1504.pt"
            snapshot.touch()
            legacy = root / "eval" / "checkpoint_1504.json"
            legacy.parent.mkdir()
            legacy.write_text("[]\n", encoding="utf-8")
            panel = legacy.parent / "panel-1504"
            arguments = ["monitor", "--run-dir", str(root), "--report-dir", str(panel),
                         "--setup", "holdout.json", "--opponent", "reference-1504.pt", "--once"]

            with (patch.object(sys, "argv", arguments),
                  patch("junqi.monitor.load_setup_policy", return_value=object()),
                  patch("junqi.monitor.make_policy", side_effect=lambda name, **_: SimpleNamespace(name=name)),
                  patch("junqi.monitor.evaluate", return_value={"pairs": 64}) as evaluate):
                main()

            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[1].name, "reference-1504.pt")
            self.assertEqual(legacy.read_text(encoding="utf-8"), "[]\n")
            self.assertEqual(json.loads((panel / legacy.name).read_text(encoding="utf-8"))[0]["pairs"], 64)

    def test_cleanup_keeps_recent_daily_recovery_and_protected_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = datetime.now(_SHANGHAI)

            def snapshot(step, days_ago, **extra):
                path = root / f"checkpoint_{step:04d}.pt"
                torch.save({"update": step, "model": {"weight": torch.zeros(1)}, **extra}, path)
                stamp = (now - timedelta(days=days_ago)).timestamp()
                os.utime(path, (stamp, stamp))
                return path

            expired = snapshot(9970, 9)
            recoverable = snapshot(9971, 9, optimizer={})
            opponent = snapshot(9972, 9)
            old_daily = snapshot(9973, 1)
            daily = snapshot(9974, 1)
            recent = snapshot(9999, 0)
            newest = snapshot(10000, 0)
            latest = root / "latest.pt"
            latest.touch()

            self.assertEqual(_checkpoint(root), newest)
            _prune_snapshots(root, newest, keep_recent=2, keep_daily=7, protected={opponent.resolve()})
            self.assertFalse(expired.exists())
            self.assertFalse(old_daily.exists())
            for path in (recoverable, opponent, daily, recent, newest, latest):
                self.assertTrue(path.is_file(), path.name)


if __name__ == "__main__":
    unittest.main()
