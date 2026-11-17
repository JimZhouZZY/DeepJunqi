"""数组打包与原子文件写入，供运行模块和工具复用。"""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import NO_ACTION


def subset_legal(ids, offsets, rows):
  counts = offsets[rows + 1] - offsets[rows]
  compact_offsets = np.concatenate(([0], np.cumsum(counts)))
  positions = np.arange(compact_offsets[-1]) + np.repeat(
    offsets[rows] - compact_offsets[:-1], counts
  )
  return ids[positions], compact_offsets


def subset_observation(obs, rows):
  return {name: values[rows] for name, values in obs.items()}


def pad_legal(ids, offsets):
  """Pack ragged legal IDs by row. Every batch has at least one column."""
  counts = np.diff(offsets)
  width = max(1, int(counts.max(initial=0)))
  padded = np.full((len(counts), width), NO_ACTION, dtype=np.int32)
  if len(ids):
    row = np.repeat(np.arange(len(counts)), counts)
    column = np.arange(len(ids)) - np.repeat(offsets[:-1], counts)
    padded[row, column] = ids
  return padded


def select_rows(observation, ids, offsets, rows):
  """按给定行序同时选择观测与稀疏动作，保留行内动作次序。"""
  selected_ids, selected_offsets = subset_legal(ids, offsets, rows)
  return subset_observation(observation, rows), selected_ids, selected_offsets


def atomic_write(path, writer, *, binary=False):
  """在目标目录写完临时文件后替换，读者始终看到一份完整文件。"""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  options = {} if binary else {"encoding": "utf-8", "newline": "\n"}
  temporary = None
  try:
    with NamedTemporaryFile(
      mode="wb" if binary else "w",
      dir=path.parent,
      prefix=f".{path.name}.",
      delete=False,
      **options,
    ) as handle:
      temporary = Path(handle.name)
      writer(handle)
    # 文件关闭后再替换或清理，兼容不允许删除已打开文件的平台。
    temporary.replace(path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def write_json(path, data, *, indent=2, ensure_ascii=True, compact=False):
  """JSON 策略、阵型池和评测报告共用写入流程。"""

  def write(handle):
    json.dump(
      data,
      handle,
      indent=indent,
      ensure_ascii=ensure_ascii,
      allow_nan=False,
      separators=(",", ":") if compact else None,
    )
    handle.write("\n")

  atomic_write(path, write)
