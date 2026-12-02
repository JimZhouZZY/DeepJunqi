"""可信驱动使用的裁判接口：真值、阵型、重放与独立分支。"""

import _junqi
from _junqi import (
  _fork as fork,
)
from _junqi import (
  _game_from_layouts as game_from_layouts,
)
from _junqi import (
  _observe_for as observe_for,
)
from _junqi import (
  _random_layouts as random_layouts,
)
from _junqi import (
  _record as record,
)
from _junqi import (
  _record_at as record_at,
)
from _junqi import (
  _replay as replay,
)
from _junqi import (
  _reset_layouts as reset_layouts,
)
from _junqi import (
  _snapshot as snapshot,
)
from _junqi import (
  _snapshot_at as snapshot_at,
)

__all__ = [
  "fork",
  "game_from_layouts",
  "observe_for",
  "random_layouts",
  "record",
  "record_at",
  "replay",
  "reset_layouts",
  "snapshot",
  "snapshot_at",
]

# 只有重建过的原生扩展提供实战记录，旧扩展仍可用于模拟和复盘。
if all(hasattr(_junqi, name) for name in ("_reported_game", "_reported_actions", "_report_step")):
  reported_game = _junqi._reported_game
  reported_actions = _junqi._reported_actions
  report_step = _junqi._report_step
  __all__ += ["reported_game", "reported_actions", "report_step"]
