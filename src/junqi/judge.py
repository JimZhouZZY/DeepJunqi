"""可信驱动使用的裁判接口：真值、阵型、重放与独立分支。"""

import argparse
import ctypes
import os
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import junqi_four_dark
import junqi_two_dark as two_dark
import numpy as np
from junqi_four_dark import (
  _batch_from_games as batch_from_games,
)
from junqi_four_dark import (
  _fork as fork,
)
from junqi_four_dark import (
  _game_from_layouts as game_from_layouts,
)
from junqi_four_dark import (
  _observe_for as observe_for,
)
from junqi_four_dark import (
  _random_layouts as _four_layouts,
)
from junqi_four_dark import (
  _record as record,
)
from junqi_four_dark import (
  _record_at as record_at,
)
from junqi_four_dark import (
  _replay as replay,
)
from junqi_four_dark import (
  _reset_layouts as reset_layouts,
)
from junqi_four_dark import (
  _snapshot as snapshot,
)
from junqi_four_dark import (
  _snapshot_at as snapshot_at,
)

from . import CELLS, KINDS, LAYOUT_SIZE, MAX_HISTORY, RULESET, SEATS


class Geometry(NamedTuple):
  cells: int
  seats: int
  kinds: int
  slots: int


def is_two_dark(ruleset):
  """分派前校验玩法；只有明确指定四暗时才走四暗分支。"""
  if ruleset == RULESET:
    return False
  if ruleset == two_dark.RULESET:
    return True
  raise ValueError(f"unknown ruleset: {ruleset!r} (expected {RULESET!r} or {two_dark.RULESET!r})")


@lru_cache(maxsize=2)
def geometry(ruleset=RULESET):
  """返回设备缓冲及网络投影使用的固定维度。"""
  if is_two_dark(ruleset):
    return Geometry(two_dark.CELLS, 2, two_dark.PIECE_KINDS, len(two_dark.DEPLOYMENT_CELLS))
  return Geometry(CELLS, SEATS, KINDS, LAYOUT_SIZE)


def ruleset_parser(**options):
  parser = argparse.ArgumentParser(allow_abbrev=False, **options)
  parser.add_argument(
    "--ruleset", choices=(RULESET, two_dark.RULESET), default=RULESET, help="选择玩法，默认四暗"
  )
  return parser


def split_ruleset_args(argv):
  """先选择规则集，再按该训练或评测模式解析其余参数。"""
  args, remaining = ruleset_parser(add_help=False).parse_known_args(argv)
  return args.ruleset, remaining


PIECE_TO_KIND = {value: kind for kind, value in enumerate(two_dark.PIECE_TYPES)}


def compact_setup(setup):
  """Convert a validated 30-slot setup to the GPU's 25-piece kind IDs."""
  values = [int(value) for value in setup if int(value) != 0]
  if len(values) != 25:
    raise ValueError("a setup must contain 25 pieces and five empty camps")
  try:
    return np.asarray([PIECE_TO_KIND[value] for value in values], dtype=np.uint8)
  except KeyError as error:
    raise ValueError(f"unknown two-dark piece type: {error.args[0]}") from error


def two_dark_setup_layouts(layouts):
  """把统一视角的阵型换成 CUDA 格序。红方顺序相同，黑方按部署行翻转。"""
  slots = geometry(two_dark.RULESET).slots
  layouts = np.asarray(layouts, dtype=np.uint8)
  if layouts.ndim != 3 or layouts.shape[1:] != (2, slots):
    raise ValueError(f"expected [N, 2, {slots}] canonical layouts")
  converted = layouts.copy()
  converted[:, 1] = layouts[:, 1, two_dark.BLACK_SETUP_SLOTS]
  return converted


def random_layouts(seed=0, *, ruleset=RULESET):
  """从指定裁判生成一局可直接部署的阵型，默认四暗。"""
  if not is_two_dark(ruleset):
    return _four_layouts(seed)
  environment = two_dark.Environment()
  environment.seed(int(seed))
  return np.stack(
    (
      compact_setup(environment.generate_red_setup()),
      compact_setup(environment.generate_black_setup()),
    )
  )


__all__ = [
  "two_dark",
  "CudaBatch",
  "batch_from_games",
  "geometry",
  "is_two_dark",
  "compact_setup",
  "fork",
  "game_from_layouts",
  "observe_for",
  "random_layouts",
  "record",
  "record_at",
  "replay",
  "reset_layouts",
  "rollout_library_path",
  "snapshot",
  "snapshot_at",
]


reported_game = junqi_four_dark._reported_game
reported_actions = junqi_four_dark._reported_actions
reported_move_options = getattr(junqi_four_dark, "_reported_move_options", None)
report_step = junqi_four_dark._report_step
report_pass = getattr(junqi_four_dark, "_report_pass", None)
report_resign = getattr(junqi_four_dark, "_report_resign", None)
__all__ += [
  "reported_game",
  "reported_actions",
  "reported_move_options",
  "report_step",
  "report_pass",
  "report_resign",
]

HISTORY_CAPACITY = MAX_HISTORY
DEFAULT_LEGAL_WIDTH = 640
_P = ctypes.c_void_p
_I = ctypes.c_int
TWO_DARK_REPETITION_MODES = {
  "threefold": getattr(two_dark, "REPETITION_THREEFOLD", 0),
  "two-square": getattr(two_dark, "REPETITION_TWO_SQUARE", 1),
  "off": getattr(two_dark, "REPETITION_OFF", 2),
}


def load_rollout_library(path, prefix):
  """注册两套设备裁判共有的 C ABI；双人裁判还支持局部重置。"""
  lib = ctypes.CDLL(str(Path(path).resolve()))
  symbols = {
    "board_size": (ctypes.c_size_t, []),
    "state_size": (ctypes.c_size_t, []),
    "topology": (_I, [_P]),
    "initialize": (_I, [_P, _P, _P, _P, _I, _P]),
    "read": (_I, [_P, _P, _I, _I, _I, _I, _P, _P, _P, _P, _P, _P, _P, _P]),
    "step": (_I, [_P, _P, _I, _P, _P, _P]),
  }
  if prefix == "junqi_two_cuda_":
    symbols["reset_at"] = (_I, [_P, _P, _P, _P, _P, _I, _P])
    if hasattr(lib, prefix + "configure_rules"):
      symbols["configure_rules"] = (_I, [_P, _I, _I, _I, _I, _P])
  elif prefix == "junqi_cuda_":
    optional = {
      "initialize_with_pass": symbols["initialize"],
      # 逐局方向数组和 allow_pass 排在局数后面，所以签名比旧入口多两项。
      "initialize_directed": (_I, [_P, _P, _P, _P, _P, _I, _I, _P]),
      "read_with_pass": (_I, [*symbols["read"][1], _P, _P, _P]),
      "read_with_capture_counts": (_I, [*symbols["read"][1], _P]),
      "history_capacity": (_I, []),
    }
    symbols.update(
      (name, signature) for name, signature in optional.items() if hasattr(lib, prefix + name)
    )
  for name, (result, args) in symbols.items():
    function = getattr(lib, prefix + name)
    function.restype = result
    function.argtypes = args
  return lib


def _check_status(status, operation):
  if status:
    raise RuntimeError(f"CUDA rollout {operation} returned status {status}")


def rollout_library_path(ruleset=RULESET):
  """选择对应裁判的动态库，供设备批量环境加载和评测清单校验。"""
  if not is_two_dark(ruleset):
    return "build-cuda/libjunqi_cuda_rollout.so"
  if configured := os.environ.get("JUNQI_TWO_CUDA_LIBRARY"):
    return configured
  return Path("build-cuda-two") / "libjunqi_two_cuda_rollout.so"


def _batch_openings(layouts, first, dimensions):
  _, seats, kinds, slots = dimensions
  layouts = np.asarray(layouts)
  if (
    layouts.ndim != 3
    or layouts.shape[1:] != (seats, slots)
    or not len(layouts)
    or not np.issubdtype(layouts.dtype, np.integer)
    or np.any((layouts < 0) | (layouts >= kinds))
  ):
    raise ValueError(f"expected nonempty [game, {seats}, {slots}] compact layouts")
  count = len(layouts)
  first = np.arange(count) % seats if first is None else np.asarray(first)
  if (
    first.shape != (count,)
    or not np.issubdtype(first.dtype, np.integer)
    or np.any((first < 0) | (first >= seats))
  ):
    raise ValueError("expected a valid first seat per game")
  return layouts, first


def _batch_direction(direction, two_dark_rules):
  """把轮转方向规整成逐局的 int8，顺时针返回 None 以便走旧入口。

  两席的 +1 与 -1 是同一种轮转，所以双暗只接受默认值；四暗允许整批一个方向，也允许
  每局各自一个方向，供同批次重放不同方向的原始棋谱。
  """
  values = np.asarray(direction)
  if (
    values.ndim > 1
    or not np.issubdtype(values.dtype, np.integer)
    or not np.all(np.abs(values) == 1)
  ):
    raise ValueError("direction must be +1 or -1, per game or shared")
  if two_dark_rules and np.any(values < 0):
    raise ValueError("two-dark seats rotate the same way in both directions")
  return None if np.all(values > 0) else values.astype(np.int8)


class CudaBatch:
  """驻留创建流的批量裁判。read 返回的张量会在下次读取时被覆盖。"""

  def __init__(
    self,
    layouts,
    first=None,
    *,
    history_limit=32,
    legal_width=None,
    device="cuda",
    library=None,
    ruleset=RULESET,
    allow_pass=False,
    direction=1,
    repetition_rule="threefold",
    no_combat_limit=two_dark.NO_CAPTURE_LIMIT,
    ply_limit=two_dark.MAX_PLY,
  ):
    import torch

    dimensions = geometry(ruleset)
    cells, self.seats = dimensions.cells, dimensions.seats
    self.ruleset = ruleset
    two = ruleset == two_dark.RULESET
    if type(allow_pass) is not bool or (two and allow_pass):
      raise ValueError("allow_pass must be a boolean and requires four-dark CUDA")
    self.allow_pass = allow_pass
    self.direction = _batch_direction(direction, two)
    custom_rules = (repetition_rule, no_combat_limit, ply_limit) != (
      "threefold",
      two_dark.NO_CAPTURE_LIMIT,
      two_dark.MAX_PLY,
    )
    if custom_rules and not two:
      raise ValueError("custom repetition and ply limits require two-dark")
    if repetition_rule not in TWO_DARK_REPETITION_MODES:
      raise ValueError(f"invalid repetition rule: {repetition_rule}")
    if no_combat_limit < 0 or not 1 <= ply_limit <= two_dark.MAX_PLY:
      raise ValueError("require nonnegative no-combat limit and ply limit between 1 and 1000")

    layouts, first = _batch_openings(layouts, first, dimensions)
    self.size = len(layouts)
    if legal_width is None:
      legal_width = 512 if two else DEFAULT_LEGAL_WIDTH + int(allow_pass)
    action_count = cells * cells + allow_pass
    if not 0 <= history_limit <= HISTORY_CAPACITY or not 1 <= legal_width <= action_count:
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
    prefix = "junqi_two_cuda_" if two else "junqi_cuda_"
    self.lib = load_rollout_library(
      library if library is not None else rollout_library_path(ruleset), prefix
    )
    # 早期共享库没有容量查询和吃子计数接口，历史环为 64 步。
    configure_rules = getattr(self.lib, prefix + "configure_rules", None)
    if custom_rules and configure_rules is None:
      raise ValueError("custom two-dark rules require a CUDA judge rebuilt with rule configuration")
    query = getattr(self.lib, prefix + "history_capacity", None)
    if history_limit > (query() if query else 64):
      raise ValueError("history limit exceeds the loaded CUDA judge capacity")
    count_reader = getattr(self.lib, prefix + "read_with_capture_counts", None)
    initialize = getattr(self.lib, prefix + "initialize")
    if allow_pass:
      initialize = getattr(self.lib, prefix + "initialize_with_pass", None)
      self._read = getattr(self.lib, prefix + "read_with_pass", None)
      if initialize is None or self._read is None:
        raise ValueError("allow_pass requires a CUDA judge built with pass support")
    else:
      self._read = count_reader or getattr(self.lib, prefix + "read")
    # 逆时针要新入口；旧共享库只会顺时针，宁可在这里报错也不要默默转错方向。
    directed = None
    if self.direction is not None:
      if self.direction.ndim and self.direction.shape != (self.size,):
        raise ValueError("expected one direction per game")
      self.direction = np.broadcast_to(self.direction, (self.size,)).astype(np.int8)
      directed = getattr(self.lib, prefix + "initialize_directed", None)
      if directed is None:
        raise ValueError("counterclockwise rotation requires a CUDA judge rebuilt with direction")
    self._step = getattr(self.lib, prefix + "step")

    board = np.zeros(getattr(self.lib, prefix + "board_size")(), dtype=np.uint8)
    _check_status(getattr(self.lib, prefix + "topology")(board.ctypes.data), "topology export")
    self.board = torch.from_numpy(board).to(self.device)
    self.games = torch.zeros(
      self.size * getattr(self.lib, prefix + "state_size")(), dtype=torch.uint8, device=self.device
    )
    self.errors = torch.zeros((1,) if two else (), dtype=torch.int32, device=self.device)
    self.observation = {
      "cells": torch.empty((self.size, cells, 8), dtype=torch.int16, device=self.device),
      "history": torch.empty((self.size, history_limit, 10), dtype=torch.int16, device=self.device),
      "global": torch.empty((self.size, 12), dtype=torch.int32, device=self.device),
      "piece_support": torch.empty((self.size, cells), dtype=torch.int32, device=self.device),
    }
    if count_reader is not None or allow_pass:
      self.observation["capture_counts"] = torch.empty(
        (self.size, cells), dtype=torch.uint8, device=self.device
      )
    if allow_pass:
      self.observation["pass_history"] = torch.empty(
        (self.size, history_limit), dtype=torch.int8, device=self.device
      )
      self.observation["pass_remaining"] = torch.empty(
        (self.size, self.seats), dtype=torch.uint8, device=self.device
      )
    self.legal = torch.empty((self.size, legal_width), dtype=torch.int32, device=self.device)
    self.counts = torch.empty(self.size, dtype=torch.int32, device=self.device)
    device_layouts = self._upload(layouts)
    device_first = self._upload(first)
    device_direction = None if directed is None else self._upload(self.direction, np.int8)
    with torch.cuda.device(self.device):
      arguments = [
        self.games.data_ptr(),
        self.board.data_ptr(),
        device_layouts.data_ptr(),
        device_first.data_ptr(),
      ]
      if directed is not None:
        arguments += [device_direction.data_ptr(), self.size, int(allow_pass)]
      else:
        arguments.append(self.size)

      _check_status(
        (directed or initialize)(*arguments, self.stream.cuda_stream),
        "setup",
      )
      if custom_rules:
        _check_status(
          configure_rules(
            self.games.data_ptr(),
            self.size,
            TWO_DARK_REPETITION_MODES[repetition_rule],
            no_combat_limit,
            ply_limit,
            self.stream.cuda_stream,
          ),
          "configure rules",
        )
    if two:
      self.check()

  def _upload(self, values, dtype=np.uint8):
    import torch

    return torch.from_numpy(values.astype(dtype, order="C")).to(self.device)

  def _stream_pointer(self):
    import torch

    if torch.cuda.current_stream(self.device) != self.stream:
      raise RuntimeError("use the CUDA stream that created this batch")
    return self.stream.cuda_stream

  def read(self, viewer=None):
    import torch

    if viewer is not None and not 0 <= viewer < self.seats:
      raise ValueError("invalid viewer seat")
    stream = self._stream_pointer()
    obs = self.observation
    with torch.cuda.device(self.device):
      _check_status(
        self._read(
          self.games.data_ptr(),
          self.board.data_ptr(),
          self.size,
          self.history_limit,
          self.legal_width,
          -1 if viewer is None else viewer,
          obs["cells"].data_ptr(),
          obs["history"].data_ptr(),
          obs["global"].data_ptr(),
          obs["piece_support"].data_ptr(),
          self.legal.data_ptr(),
          self.counts.data_ptr(),
          self.errors.data_ptr(),
          stream,
          *([obs["capture_counts"].data_ptr()] if "capture_counts" in obs else []),
          *(
            [obs["pass_history"].data_ptr(), obs["pass_remaining"].data_ptr()]
            if self.allow_pass
            else []
          ),
        ),
        "observe and enumerate",
      )
    return obs, self.legal, self.counts

  def step(self, actions):
    import torch

    if (
      actions.device != self.device
      or actions.dtype != torch.int32
      or actions.shape != (self.size,)
      or (self.ruleset == RULESET and not actions.is_contiguous())
    ):
      raise ValueError("expected one int32 CUDA action per environment")
    self._advance(self.games, actions)

  def _advance(self, games, actions):
    """推进连续存放的前 len(actions) 局，整批行棋与棋谱重放共用裁判入口。"""
    import torch

    stream = self._stream_pointer()
    # C 接口接收连续的动作编号，双暗也接受从合法走法矩阵中切出的单列。
    actions = actions.contiguous()
    with torch.cuda.device(self.device):
      _check_status(
        self._step(
          games.data_ptr(),
          self.board.data_ptr(),
          len(actions),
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
    if self.ruleset == RULESET and errors & 4:
      raise RuntimeError("CUDA rollout piece identities contradict the public evidence.")
    if errors:
      raise RuntimeError(f"CUDA rollout error {errors}")

  def _batch_indices(self, indices):
    indices = np.asarray(indices)
    if indices.ndim == 1 and indices.size == 0:
      return indices.astype(np.int64)
    if (
      indices.ndim != 1
      or not np.issubdtype(indices.dtype, np.integer)
      or len(np.unique(indices)) != len(indices)
      or np.any(indices < 0)
      or np.any(indices >= self.size)
    ):
      raise ValueError("expected distinct valid game indices")
    return indices

  def replay_at(self, indices, prefixes, lengths):
    """按各局切点重放行动席视角的棋步，未选中的局保持原样。"""
    if self.ruleset != RULESET:
      raise NotImplementedError("prefix replay requires the four-dark CUDA backend")
    self._stream_pointer()
    indices = self._batch_indices(indices)
    prefixes, lengths = np.asarray(prefixes), np.asarray(lengths)
    if (
      prefixes.ndim != 2
      or len(prefixes) != len(indices)
      or lengths.shape != indices.shape
      or not np.issubdtype(prefixes.dtype, np.integer)
      or not np.issubdtype(lengths.dtype, np.integer)
      or np.any(lengths < 0)
      or np.any(lengths > prefixes.shape[1])
    ):
      raise ValueError("expected one action prefix and valid cut per game")

    # 按切点从长到短临时排紧。每手只推进还没到切点的前几局，活局不能走 NO_ACTION。
    width = int(lengths.max(initial=0))
    if not width:
      return
    order = np.argsort(lengths)[::-1]
    rows = self._upload(indices[order], np.int64)
    states = self.games.view(self.size, -1)
    games = states.index_select(0, rows)
    moves = self._upload(prefixes[order, :width].T, np.int32)
    finished = np.bincount(lengths.astype(np.intp, copy=False)).cumsum()
    for step in range(width):
      active = len(indices) - finished[step]
      self._advance(games, moves[step, :active])
    states.index_copy_(0, rows, games)

  def reset_at(self, indices, layouts, first):
    """双人分段采样仅替换已结束的对局，保留其余环境的历史。"""
    import torch

    if self.ruleset != two_dark.RULESET:
      raise NotImplementedError("partial reset requires the two-dark CUDA backend")
    stream = self._stream_pointer()
    indices = self._batch_indices(indices)
    if not len(indices):
      return
    layouts, first = _batch_openings(layouts, first, geometry(self.ruleset))
    if len(layouts) != len(indices):
      raise ValueError("reset_at expects one opening per index")
    device_layouts = self._upload(layouts)
    device_first = self._upload(first)
    device_indices = torch.from_numpy(indices.astype(np.int32, order="C")).to(self.device)
    self.errors.zero_()
    with torch.cuda.device(self.device):
      _check_status(
        self.lib.junqi_two_cuda_reset_at(
          self.games.data_ptr(),
          self.board.data_ptr(),
          device_layouts.data_ptr(),
          device_first.data_ptr(),
          device_indices.data_ptr(),
          len(indices),
          stream,
        ),
        "partial reset",
      )
