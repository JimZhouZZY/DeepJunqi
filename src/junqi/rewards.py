"""将双暗与四暗的赛果和对局计数换算为训练收益。"""

import numpy as np
import torch

from . import LAYOUT_SIZE, SEATS, judge


def four_dark_outcomes(winner, seat):
  """从行动席所属队伍的视角计算胜、和、负收益，包括已退场的席位。"""
  return np.where(winner < 0, 0.0, np.where(winner == seat % 2, 1.0, -1.0)).astype(np.float32)


def four_dark_collision_deficit(collisions, limit):
  return (limit - collisions).clip(0)


def four_dark_quiet_fraction(count, basis, collision_limit):
  """按剩余棋子数或交战缺口归一化。汇总计数得到各局比例之和。"""
  if basis == "remaining-pieces":
    return count / (SEATS * LAYOUT_SIZE)
  if basis == "collisions":
    return count / collision_limit
  raise ValueError(f"unknown quiet-draw penalty basis: {basis}")


def four_dark_terminal_reward(
  outcome, quiet_fraction, quiet_penalty, *, plies=None, length_penalty_start=0, max_plies=0
):
  """先扣静默和棋罚分，再按终局步数线性趋近 -1，达到上限时双方均取 -1。"""
  base = outcome - quiet_penalty * quiet_fraction
  if not max_plies:
    return base
  ramp = np.clip((plies - length_penalty_start) / (max_plies - length_penalty_start), 0, 1)
  return np.where(plies >= max_plies, -1.0, base - ramp.astype(np.float32) * (base + 1.0))


def two_dark_outcomes(winner, done, relative_first=0):
  """将先手相对胜方换算到指定席位视角。和棋或未终局记 0，由调用方保留终局掩码。"""
  relative_winner = torch.remainder(winner + relative_first, 2)
  return torch.where(~done | (winner < 0), 0.0, torch.where(relative_winner == 0, 1.0, -1.0)).to(
    torch.float32
  )


def two_dark_draw_reward(base_penalty, material_beta, remaining_pieces):
  """和棋时双方同扣基础罚分，并按全盘剩余棋子占开局总数的比例加罚。"""
  if not material_beta:
    return -base_penalty
  if remaining_pieces is None:
    raise ValueError("material draw penalty requires terminal piece counts")
  opening_pieces = 2 * judge.geometry(judge.two_dark.RULESET).slots
  return -base_penalty - material_beta * remaining_pieces / opening_pieces
