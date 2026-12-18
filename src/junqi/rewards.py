"""将双暗与四暗的赛果和对局计数换算为训练收益。"""

import numpy as np
import torch

from . import LAYOUT_SIZE, SEATS, Terrain, board, judge


def four_dark_outcomes(winner, seat):
  """从行动席所属队伍的视角计算胜、和、负收益，包括已退场的席位。"""
  return np.where(winner < 0, 0.0, np.where(winner == seat % 2, 1.0, -1.0)).astype(np.float32)


# 棋子价值，按棋种下标排（工兵、排长、连长、营长、团长、旅长、师长、军长、司令、地雷、炸弹、军旗）。
# 工兵高于排长，因为它是唯一挖得动地雷的子。地雷不能动，但除工兵外谁碰谁死，而且永久占着一格，
# 所以记分而不是记零——记零的话工兵挖雷一分不得，可挖雷是打开军旗的唯一办法。军旗记零：
# 夺旗直接算胜负，已经由 ±1 表达，再计一次就是重复。
FOUR_DARK_PIECE_WORTH = np.array([3, 2, 3, 4, 5, 6, 7, 8, 9, 5, 7, 0], dtype=np.float32)
# 一队开局的全部子力，用来把子力差归一到 [-1, 1]。
FOUR_DARK_TEAM_WORTH = 228.0
# 大本营的格号，四个象限各两格。canonical 观测只是把整个棋盘旋转，旋转把大本营映射到
# 大本营，所以这一组格号在任何一席的视角下都相同，可以当常量用。
FOUR_DARK_HEADQUARTERS = np.flatnonzero(np.asarray(board()["terrain"]) == int(Terrain.HEADQUARTERS))


def four_dark_seat_worth(kinds, headquarters_material=1.0):
  """按本席可见的棋种算这一席还剩多少子力；形状 [..., 格数]，空格与看不见的记 -1。

  观测里只有行动席自己的棋种是明的，所以调用方要在各席轮到时各记一次，
  拼起来才是全队。返回值与输入同批次形状，少一维。

  headquarters_material 是大本营里的子按多少比例计入。规则只禁止从大本营走出去，不禁止
  走进来，所以一枚子进了任何一方的大本营就再也动不了，棋盘上还摆着而已。记 1.0 是旧口径，
  这枚死子一直按全价挂在账上，走进去不扣分、被吃才扣；记 0.0 则在它迈进去的那一手当场划掉，
  用司令扛旗因此和送掉司令一样贵，而后来被人吃掉不再重复扣一次。军旗本身记零，不受影响。
  """
  kinds = np.asarray(kinds)
  present = kinds >= 0
  worth = FOUR_DARK_PIECE_WORTH[np.where(present, kinds, 0)] * present
  if headquarters_material != 1.0:
    worth[..., FOUR_DARK_HEADQUARTERS] *= headquarters_material
  return worth.sum(axis=-1)


def four_dark_collision_deficit(collisions, limit):
  return (limit - collisions).clip(0)


def four_dark_quiet_fraction(count, basis, collision_limit):
  """按剩余棋子数或交战缺口归一化。汇总计数得到各局比例之和。"""
  if basis == "remaining-pieces":
    return count / (SEATS * LAYOUT_SIZE)
  if basis == "opponent-pieces":
    # 一队的开局兵力。罚分只看对家还剩多少：送掉自己的子省不下一分，吃掉对方的才省，
    # 所以梯度指向「去打对方」，而不是「留着或丢掉自己的」。
    return count / (SEATS // 2 * LAYOUT_SIZE)
  if basis == "collisions":
    return count / collision_limit
  raise ValueError(f"unknown quiet-draw penalty basis: {basis}")


def four_dark_terminal_reward(
  outcome,
  quiet_fraction,
  quiet_penalty,
  *,
  plies=None,
  length_penalty_start=0,
  max_plies=0,
  length_penalty=0.0,
):
  """先扣静默和棋罚分，再按终局步数扣长度罚分。

  `length_penalty` 为零时沿用趋近 -1 的旧口径：达到上限时双方均取 -1。那个口径把所有
  结果拖向 -1，所以扣分与终局好坏成正比——胜方扣两倍斜坡，负方一分不扣，胜负差随棋局
  变长压向零，长局里的策略梯度也跟着消失。给定 `length_penalty` 后改成两边同扣固定分，
  胜负差在任何长度都保持不变，拖延对落后一方同样昂贵。
  """
  base = outcome - quiet_penalty * quiet_fraction
  if not max_plies:
    return base
  ramp = np.clip((plies - length_penalty_start) / (max_plies - length_penalty_start), 0, 1)
  ramp = ramp.astype(np.float32)
  if length_penalty:
    return base - ramp * length_penalty
  return np.where(plies >= max_plies, -1.0, base - ramp * (base + 1.0))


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
