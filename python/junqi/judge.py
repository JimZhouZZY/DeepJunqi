"""Privileged full-state and replay tools for a trusted simulation driver."""

from _junqi import (
    _fork as fork,
    _game_from_layouts as game_from_layouts,
    _observe_for as observe_for,
    _random_layouts as random_layouts,
    _record as record,
    _record_at as record_at,
    _replay as replay,
    _reset_layouts as reset_layouts,
    _snapshot as snapshot,
    _snapshot_at as snapshot_at,
)

__all__ = [
    "fork", "game_from_layouts", "observe_for", "random_layouts", "record", "record_at",
    "replay", "reset_layouts", "snapshot", "snapshot_at",
]
