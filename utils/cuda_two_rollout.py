"""Pure-GPU two-player dark rollout wrapper.

The CPU referee is used before batch creation to generate and validate layouts.
After initialization, state, legal actions, hidden support and stepping remain
on CUDA.  This module deliberately mirrors the four-player CudaBatch contract.
"""

import ctypes
import os
from pathlib import Path

import numpy as np
import torch

from junqi.two_dark import CELLS, random_layouts

HISTORY_CAPACITY = 64
SEATS = 2
LAYOUT_SIZE = 25
ACTION_SPACE_SIZE = CELLS * CELLS


def _load_library(path):
  library = ctypes.CDLL(str(Path(path).resolve()))
  pointer = ctypes.c_void_p
  integer = ctypes.c_int
  symbols = {
    "board_size": (ctypes.c_size_t, []),
    "state_size": (ctypes.c_size_t, []),
    "topology": (integer, [pointer]),
    "initialize": (integer, [pointer, pointer, pointer, pointer, integer, pointer]),
    "reset_at": (integer, [pointer, pointer, pointer, pointer, pointer, integer, pointer]),
    "read": (integer, [pointer, pointer, integer, integer, integer, integer] + [pointer] * 8),
    "step": (integer, [pointer, pointer, integer, pointer, pointer, pointer]),
  }
  for name, (result, args) in symbols.items():
    function = getattr(library, "junqi_two_cuda_" + name)
    function.restype = result
    function.argtypes = args
  return library


class CudaTwoBatch:
  """GPU-resident two-dark state batch with no CPU step loop."""

  def __init__(
    self,
    layouts,
    first=None,
    *,
    history_limit=32,
    legal_width=512,
    device="cuda",
    library=None,
  ):
    layouts = np.asarray(layouts)
    if (
      layouts.ndim != 3
      or layouts.shape[1:] != (SEATS, LAYOUT_SIZE)
      or not len(layouts)
      or not np.issubdtype(layouts.dtype, np.integer)
      or np.any((layouts < 0) | (layouts >= 12))
    ):
      raise ValueError("expected [batch, 2, 25] compact two-dark layouts")
    self.size = len(layouts)
    first = np.arange(self.size, dtype=np.uint8) % SEATS if first is None else np.asarray(first)
    if first.shape != (self.size,) or np.any((first < 0) | (first >= SEATS)):
      raise ValueError("expected one first seat per environment")
    if not 0 <= history_limit <= HISTORY_CAPACITY or not 1 <= legal_width <= ACTION_SPACE_SIZE:
      raise ValueError("history limit or legal width is outside its supported range")
    self.device = torch.device(device)
    if self.device.type != "cuda":
      raise ValueError("CudaTwoBatch requires a CUDA device")
    if self.device.index is None:
      self.device = torch.device("cuda", torch.cuda.current_device())
    self.history_limit = history_limit
    self.legal_width = legal_width
    if library is None:
      library = os.environ.get("JUNQI_TWO_CUDA_LIBRARY")
    if library is None:
      candidates = (
        "build-cuda-two-fixed/libjunqi_two_cuda_rollout.so",
        "build-cuda-two/libjunqi_two_cuda_rollout.so",
      )
      library = next((candidate for candidate in candidates if Path(candidate).exists()), candidates[-1])
    self.library = _load_library(library)
    board_host = np.zeros(self.library.junqi_two_cuda_board_size(), dtype=np.uint8)
    if self.library.junqi_two_cuda_topology(board_host.ctypes.data):
      raise RuntimeError("two-dark CUDA topology export failed")
    self.board = torch.from_numpy(board_host).to(self.device)
    self.games = torch.zeros(
      self.size * self.library.junqi_two_cuda_state_size(), dtype=torch.uint8, device=self.device
    )
    self.errors = torch.zeros(1, dtype=torch.int32, device=self.device)
    self.stream = torch.cuda.current_stream(self.device)
    self.observation = {
      "cells": torch.empty((self.size, CELLS, 8), dtype=torch.int16, device=self.device),
      "history": torch.empty((self.size, history_limit, 10), dtype=torch.int16, device=self.device),
      "global": torch.empty((self.size, 12), dtype=torch.int32, device=self.device),
      "piece_support": torch.empty((self.size, CELLS), dtype=torch.int32, device=self.device),
    }
    self.legal = torch.empty((self.size, legal_width), dtype=torch.int32, device=self.device)
    self.counts = torch.empty(self.size, dtype=torch.int32, device=self.device)
    device_layouts = torch.from_numpy(layouts.astype(np.uint8, order="C")).to(self.device)
    device_first = torch.from_numpy(first.astype(np.uint8, order="C")).to(self.device)
    self.library.junqi_two_cuda_initialize(
      self.games.data_ptr(),
      self.board.data_ptr(),
      device_layouts.data_ptr(),
      device_first.data_ptr(),
      self.size,
      self.stream.cuda_stream,
    )
    self.check()

  def reset_at(self, indices, layouts, first):
    """Reset only finished environments while preserving all live games."""
    indices = np.asarray(indices, dtype=np.int32)
    layouts = np.asarray(layouts, dtype=np.uint8)
    first = np.asarray(first, dtype=np.uint8)
    if len(indices) == 0:
      return
    if (
      layouts.shape != (len(indices), SEATS, LAYOUT_SIZE)
      or first.shape != (len(indices),)
      or np.any(indices < 0)
      or np.any(indices >= self.size)
    ):
      raise ValueError("reset_at expects matching indices, layouts and first-seat arrays")
    device_layouts = torch.from_numpy(layouts.astype(np.uint8, order="C")).to(self.device)
    device_first = torch.from_numpy(first.astype(np.uint8, order="C")).to(self.device)
    device_indices = torch.from_numpy(indices).to(self.device)
    self.errors.zero_()
    self.library.junqi_two_cuda_reset_at(
      self.games.data_ptr(),
      self.board.data_ptr(),
      device_layouts.data_ptr(),
      device_first.data_ptr(),
      device_indices.data_ptr(),
      len(indices),
      self.stream.cuda_stream,
    )

  def check(self):
    self.stream.synchronize()
    error = int(self.errors.item())
    if error:
      raise RuntimeError(f"two-dark CUDA rollout error {error}")

  def read(self, viewer=None):
    if viewer is not None and viewer not in (0, 1):
      raise ValueError("viewer must be 0, 1 or None")
    self.library.junqi_two_cuda_read(
      self.games.data_ptr(),
      self.board.data_ptr(),
      self.size,
      self.history_limit,
      self.legal_width,
      -1 if viewer is None else viewer,
      self.observation["cells"].data_ptr(),
      self.observation["history"].data_ptr(),
      self.observation["global"].data_ptr(),
      self.observation["piece_support"].data_ptr(),
      self.legal.data_ptr(),
      self.counts.data_ptr(),
      self.errors.data_ptr(),
      self.stream.cuda_stream,
    )
    return self.observation, self.legal, self.counts

  def step(self, actions):
    if (
      actions.device != self.device or actions.dtype != torch.int32 or actions.shape != (self.size,)
    ):
      raise ValueError("actions must be one int32 CUDA action per environment")
    self.library.junqi_two_cuda_step(
      self.games.data_ptr(),
      self.board.data_ptr(),
      self.size,
      actions.data_ptr(),
      self.errors.data_ptr(),
      self.stream.cuda_stream,
    )


__all__ = ["CudaTwoBatch", "HISTORY_CAPACITY", "random_layouts"]
