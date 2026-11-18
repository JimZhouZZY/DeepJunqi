"""四暗军棋的 Python 入口、规则常量与枚举。"""

from enum import IntEnum

from _junqi import (
  CELLS,
  INVENTORY,
  KINDS,
  LAYOUT_SIZE,
  MAX_HISTORY,
  NO_ACTION,
  RULESET,
  SEATS,
  Batch,
  Game,
  action_id,
  board,
  combat_outcomes,
  decode_action,
  deployment_mask,
  position_info,
  position_moves,
  rail_paths,
  transform_action,
)


class Kind(IntEnum):
  ENGINEER = 0
  PLATOON = 1
  COMPANY = 2
  BATTALION = 3
  REGIMENT = 4
  BRIGADE = 5
  DIVISION = 6
  ARMY = 7
  MARSHAL = 8
  MINE = 9
  BOMB = 10
  FLAG = 11


class Terrain(IntEnum):
  STATION = 0
  CAMP = 1
  HEADQUARTERS = 2
  CENTER = 3


class Outcome(IntEnum):
  QUIET = 0
  ATTACKER_WINS = 1
  DEFENDER_WINS = 2
  BOTH_REMOVED = 3


__all__ = [
  "CELLS",
  "INVENTORY",
  "KINDS",
  "LAYOUT_SIZE",
  "MAX_HISTORY",
  "NO_ACTION",
  "RULESET",
  "SEATS",
  "Batch",
  "Game",
  "Kind",
  "Terrain",
  "Outcome",
  "action_id",
  "board",
  "position_info",
  "position_moves",
  "combat_outcomes",
  "rail_paths",
  "decode_action",
  "deployment_mask",
  "transform_action",
]
