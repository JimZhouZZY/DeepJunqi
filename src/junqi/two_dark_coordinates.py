"""Migrate two-dark checkpoints from constant to actual board coordinates."""

from __future__ import annotations

from .judge import two_dark

COORDINATE_FORMAT_KEY = "two_dark_coordinate_format"
BOARD_XY = "board-xy-v1"
LEGACY_ZERO = "legacy-zero-v1"
# Terrain, owner, private/public identities and the two movement indicators.
_XY_START = 4 + 3 + 2 * (two_dark.PIECE_KINDS + 1) + 2
_XY = slice(_XY_START, _XY_START + 2)
_WEIGHT = "cell_projection.weight"
_BIAS = "cell_projection.bias"


def checkpoint_coordinate_format(checkpoint, override=None):
  declared = checkpoint.get(COORDINATE_FORMAT_KEY)
  selected = override or declared or BOARD_XY
  if selected not in (BOARD_XY, LEGACY_ZERO):
    raise ValueError(f"unsupported two-dark coordinate format: {selected}")
  if declared is not None and declared != selected:
    raise ValueError(f"coordinate override {selected} contradicts checkpoint tag {declared}")
  return selected


def migrate_zero_coordinate_weights(weights):
  """Preserve the linear input under the old normalized coordinates (-1, -1)."""
  weight = weights[_WEIGHT]
  bias = weights[_BIAS]
  if weight.ndim != 2 or weight.shape[1] <= _XY.stop or bias.shape != weight.shape[:1]:
    raise ValueError("unexpected two-dark cell projection shape")
  result = dict(weights)
  result[_WEIGHT] = weight.clone()
  result[_BIAS] = (bias.float() - weight[:, _XY].float().sum(dim=1)).to(bias.dtype)
  result[_WEIGHT][:, _XY] = 0
  return result


def migrate_zero_coordinate_checkpoint(checkpoint, parameter_names):
  """Migrate move weights, EMA, and the two Adam columns with the changed input."""
  checkpoint["model"] = migrate_zero_coordinate_weights(checkpoint["model"])
  if "ema_model" in checkpoint:
    checkpoint["ema_model"] = migrate_zero_coordinate_weights(checkpoint["ema_model"])

  if "optimizer" in checkpoint:
    optimizer = checkpoint["optimizer"]
    groups = optimizer["param_groups"]
    if len(groups) != 1 or len(groups[0]["params"]) != len(parameter_names):
      raise ValueError("unexpected move optimizer parameter groups")
    projection_id = groups[0]["params"][parameter_names.index(_WEIGHT)]
    moments = optimizer["state"].get(projection_id, {})
    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
      if name in moments:
        if moments[name].shape != checkpoint["model"][_WEIGHT].shape:
          raise ValueError("unexpected move optimizer projection state shape")
        moments[name][:, _XY] = 0
  checkpoint[COORDINATE_FORMAT_KEY] = BOARD_XY
  return checkpoint
