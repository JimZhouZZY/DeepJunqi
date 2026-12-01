"""Two-player dark Junqi environment and GPU-layout helpers.

The native engine owns the authoritative rules and hidden state.  This module
only provides stable Python names and compact helpers for self-play code.
"""

import numpy as np
from _junqi_two import (  # noqa: F401
  ACTION_SPACE_SIZE,
  BLACK,
  CELLS,
  FEATURE_CHANNELS,
  MAX_PLY,
  NO_CAPTURE_LIMIT,
  PIECE_KINDS,
  RED,
  REPETITION_LIMIT,
  RULESET,
  UNKNOWN,
  Environment,
)

_PIECE_TO_KIND = {
  10: 0,
  20: 1,
  30: 2,
  40: 3,
  50: 4,
  60: 5,
  70: 6,
  80: 7,
  90: 8,
  1: 9,
  2: 10,
  3: 11,
}


def compact_setup(setup):
  """Convert a validated 30-slot setup to the GPU's 25-piece kind IDs."""
  values = [int(value) for value in setup if int(value) != 0]
  if len(values) != 25:
    raise ValueError("a setup must contain 25 pieces and five empty camps")
  try:
    return np.asarray([_PIECE_TO_KIND[value] for value in values], dtype=np.uint8)
  except KeyError as error:
    raise ValueError(f"unknown two-dark piece type: {error.args[0]}") from error


def random_layouts(seed=0):
  """Generate validated CPU setups once, then return compact GPU layouts."""
  environment = Environment()
  environment.seed(int(seed))
  return np.stack(
    (
      compact_setup(environment.generate_red_setup()),
      compact_setup(environment.generate_black_setup()),
    )
  )


__all__ = [
  "ACTION_SPACE_SIZE",
  "BLACK",
  "CELLS",
  "Environment",
  "FEATURE_CHANNELS",
  "MAX_PLY",
  "NO_CAPTURE_LIMIT",
  "PIECE_KINDS",
  "RED",
  "REPETITION_LIMIT",
  "RULESET",
  "UNKNOWN",
]
