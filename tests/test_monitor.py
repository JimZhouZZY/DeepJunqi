"""Check that periodic cleanup preserves recoverable and referenced models."""

from datetime import datetime, timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from junqi.monitor import _SHANGHAI, _checkpoint, _prune_snapshots


class MonitorTests(unittest.TestCase):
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
