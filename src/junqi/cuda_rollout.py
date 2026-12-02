"""设备驻留的 CUDA 裁判，供批量采样和规则一致性检查。"""

import ctypes
from pathlib import Path

import numpy as np
import torch

from junqi import CELLS, KINDS, LAYOUT_SIZE, SEATS

HISTORY_CAPACITY = 128
DEFAULT_LEGAL_WIDTH = 640
_LEGACY_HISTORY_CAPACITY = 64
_P = ctypes.c_void_p
_I = ctypes.c_int


def _load_library(path):
  lib = ctypes.CDLL(str(Path(path).resolve()))
  symbols = {
    "board_size": (ctypes.c_size_t, []),
    "state_size": (ctypes.c_size_t, []),
    "topology": (_I, [_P]),
    "initialize": (_I, [_P, _P, _P, _P, _I, _P]),
    "read": (_I, [_P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _P, _P, _P, _P]),
    "step": (_I, [_P, _P, _I, _P, _P, _P]),
  }
  for name, (result, args) in symbols.items():
    function = getattr(lib, "junqi_cuda_" + name)
    function.restype = result
    function.argtypes = args
  read_with_counts = getattr(lib, "junqi_cuda_read_with_capture_counts", None)
  if read_with_counts is not None:
    read_with_counts.restype = _I
    read_with_counts.argtypes = [*symbols["read"][1], _P]
  return lib


def _history_capacity(library):
  query = getattr(library, "junqi_cuda_history_capacity", None)
  if query is None:
    return _LEGACY_HISTORY_CAPACITY
  query.restype = _I
  query.argtypes = []
  return query()


def _check_status(status, operation):
  if status:
    raise RuntimeError(f"CUDA rollout {operation} returned status {status}")


class CudaBatch:
  """Run one batch per CUDA stream from layouts produced by the CPU setup policy.

  Keep calls and consumers on the stream that constructs the batch. read() returns
  borrowed buffers that the next read overwrites. IDs are canonical for the acting
  seat, regardless of the viewer selected for the observation. Call check() at a
  synchronization boundary to detect invalid actions or insufficient legal width.
  """

  def __init__(
    self,
    layouts,
    first=None,
    *,
    history_limit=32,
    legal_width=DEFAULT_LEGAL_WIDTH,
    device="cuda",
    library="build-cuda/libjunqi_cuda_rollout.so",
  ):
    layouts = np.asarray(layouts)
    if (
      layouts.ndim != 3
      or layouts.shape[1:] != (SEATS, LAYOUT_SIZE)
      or not len(layouts)
      or not np.issubdtype(layouts.dtype, np.integer)
      or np.any((layouts < 0) | (layouts >= KINDS))
    ):
      raise ValueError("expected nonempty [game, seat, slot] layouts from the CPU setup policy")
    self.size = len(layouts)
    first = np.arange(self.size) % SEATS if first is None else np.asarray(first)
    if (
      first.shape != (self.size,)
      or not np.issubdtype(first.dtype, np.integer)
      or np.any((first < 0) | (first >= SEATS))
    ):
      raise ValueError("expected a valid first seat per game")
    if not 0 <= history_limit <= HISTORY_CAPACITY or not 1 <= legal_width <= CELLS * CELLS:
      raise ValueError("history limit out of range or invalid legal width")
    device = torch.device(device)
    if device.type != "cuda":
      raise ValueError("CudaBatch requires a CUDA device")
    self.device = (
      device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
    )
    self.stream = torch.cuda.current_stream(self.device)
    self.history_limit = history_limit
    self.legal_width = legal_width
    self.lib = _load_library(library)
    capacity = _history_capacity(self.lib)
    if history_limit > capacity:
      raise ValueError(f"CUDA library history capacity is {capacity}. Rebuild the shared library.")

    board = np.zeros(self.lib.junqi_cuda_board_size(), dtype=np.uint8)
    _check_status(self.lib.junqi_cuda_topology(board.ctypes.data), "topology export")
    self.board = torch.from_numpy(board).to(self.device)
    self.games = torch.zeros(
      self.size * self.lib.junqi_cuda_state_size(), dtype=torch.uint8, device=self.device
    )
    self.errors = torch.zeros((), dtype=torch.int32, device=self.device)
    self.observation = {
      "cells": torch.empty((self.size, CELLS, 8), dtype=torch.int16, device=self.device),
      "history": torch.empty((self.size, history_limit, 10), dtype=torch.int16, device=self.device),
      "global": torch.empty((self.size, 12), dtype=torch.int32, device=self.device),
      "piece_support": torch.empty((self.size, CELLS), dtype=torch.int32, device=self.device),
    }
    self._read = getattr(self.lib, "junqi_cuda_read_with_capture_counts", None)
    if self._read is None:
      self._read = self.lib.junqi_cuda_read
    else:
      self.observation["capture_counts"] = torch.empty(
        (self.size, CELLS), dtype=torch.uint8, device=self.device
      )
    self.legal = torch.empty((self.size, legal_width), dtype=torch.int32, device=self.device)
    self.counts = torch.empty(self.size, dtype=torch.int32, device=self.device)
    device_layouts = torch.from_numpy(layouts.astype(np.uint8, order="C")).to(self.device)
    device_first = torch.from_numpy(first.astype(np.uint8, order="C")).to(self.device)
    with torch.cuda.device(self.device):
      _check_status(
        self.lib.junqi_cuda_initialize(
          self.games.data_ptr(),
          self.board.data_ptr(),
          device_layouts.data_ptr(),
          device_first.data_ptr(),
          self.size,
          self.stream.cuda_stream,
        ),
        "setup",
      )

  # 状态与消费者共用创建时的 stream，避免异步读写越序。
  def _stream_pointer(self):
    if torch.cuda.current_stream(self.device) != self.stream:
      raise RuntimeError("use the CUDA stream that created this batch")
    return self.stream.cuda_stream

  # 返回借用的设备缓冲；下一次 read 会覆盖内容，调用方需按需拷贝。
  def read(self, viewer=None):
    if viewer is not None and not 0 <= viewer < SEATS:
      raise ValueError("invalid viewer seat")
    stream = self._stream_pointer()
    observation = self.observation
    capture_counts = observation.get("capture_counts")
    capture_args = () if capture_counts is None else (capture_counts.data_ptr(),)
    with torch.cuda.device(self.device):
      _check_status(
        self._read(
          self.games.data_ptr(),
          self.board.data_ptr(),
          self.size,
          self.history_limit,
          self.legal_width,
          -1 if viewer is None else viewer,
          observation["cells"].data_ptr(),
          observation["history"].data_ptr(),
          observation["global"].data_ptr(),
          observation["piece_support"].data_ptr(),
          self.legal.data_ptr(),
          self.counts.data_ptr(),
          self.errors.data_ptr(),
          stream,
          *capture_args,
        ),
        "observe and enumerate",
      )
    return observation, self.legal, self.counts

  def step(self, actions):
    if (
      actions.device != self.device
      or actions.dtype != torch.int32
      or actions.shape != (self.size,)
      or not actions.is_contiguous()
    ):
      raise ValueError("expected one contiguous int32 CUDA action per environment")
    stream = self._stream_pointer()
    with torch.cuda.device(self.device):
      _check_status(
        self.lib.junqi_cuda_step(
          self.games.data_ptr(),
          self.board.data_ptr(),
          self.size,
          actions.data_ptr(),
          self.errors.data_ptr(),
          stream,
        ),
        "step",
      )

  def check(self):
    self._stream_pointer()
    errors = self.errors.item()
    if errors & 1:
      raise RuntimeError("CUDA rollout legal buffer overflowed. Increase legal_width.")
    if errors & 2:
      raise RuntimeError("CUDA rollout received an illegal action.")
    if errors & 4:
      raise RuntimeError("CUDA rollout piece-identity candidates contradict the public evidence.")
