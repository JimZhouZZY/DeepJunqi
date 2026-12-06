"""Training rewards shared by the move and setup objectives."""

from . import judge


def two_dark_draw_reward(base_penalty, material_beta, remaining_pieces):
  """Return the symmetric scalar payoff to both seats after a two-dark draw."""
  if not material_beta:
    return -base_penalty
  if remaining_pieces is None:
    raise ValueError("material draw penalty requires terminal piece counts")
  opening_pieces = 2 * judge.geometry(judge.two_dark.RULESET).slots
  return -base_penalty - material_beta * remaining_pieces / opening_pieces
