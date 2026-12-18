"""训练数据读写、断点协议与完整恢复所需的随机状态。"""

import json
import os
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import RULESET

CHECKPOINT_VERSION = 1
SETUP_FORMAT = "junqi-ataraxos-setup-v1"
PASS_POLICY_PREFIX = "pass_policy."


def replay_paths(source, index=None, split="train", *, suffix=".jgs"):
  """建库与信念训练按同一索引划分读取棋谱，未指定索引时扫描目录。"""
  source = Path(source)
  if index is None:
    return sorted(source.glob(f"*{suffix}"))
  names = json.loads(Path(index).read_text(encoding="utf-8"))["splits"][split]
  return [source / (name if name.endswith(suffix) else f"{name}{suffix}") for name in names]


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


def atomic_save(state, path):
  import torch

  atomic_write(path, lambda handle: torch.save(state, handle), binary=True)


def read_checkpoint(path, *, inference=False):
  """训练要求完整版本标识；推理同时接受历史纯权重文件。"""
  if not path:
    return None
  import torch

  saved = torch.load(path, map_location="cpu", weights_only=True)
  version = saved.get("version", CHECKPOINT_VERSION if inference else None)
  ruleset = saved.get("ruleset", RULESET if inference else None)
  if version != CHECKPOINT_VERSION or ruleset != RULESET:
    raise ValueError("incompatible checkpoint format or ruleset")
  return saved


def save_progress(
  model,
  optimizer,
  config,
  rng,
  workers,
  update,
  plies,
  latest,
  snapshot=None,
  snapshot_weights_only=False,
):
  state = checkpoint_state(model, optimizer, config, rng, workers, update, plies)
  if workers.rank == 0:
    atomic_save(state, latest)
    if snapshot is not None and not snapshot.exists():
      if snapshot_weights_only:
        inference = {
          key: value
          for key, value in state.items()
          if key not in ("optimizer", "rank_rng", "quiet_draw_value")
        }
        atomic_save(inference, snapshot)
      else:
        # latest 原子替换后，硬链接快照仍指向原来的完整文件。
        os.link(latest, snapshot)


def reconcile_metrics(path, update):
  """Discard metric rows beyond the model update restored from disk."""
  if not path.exists():
    return
  with path.open("r+b") as handle:
    while line := handle.readline():
      row_start = handle.tell() - len(line)
      try:
        row = json.loads(line)
      except ValueError:
        # A crash during append can leave the final row incomplete.
        if handle.readline():
          raise
        handle.truncate(row_start)
        break
      if row["update"] > update:
        handle.truncate(row_start)
        break
      if not line.endswith(b"\n"):
        handle.write(b"\n")


@contextmanager
def _lock_training_output(output, resume, fork):
  output.mkdir(parents=True, exist_ok=True)
  with (output / ".train.lock").open("a") as lock:
    try:
      if os.name == "nt":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
      else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
      raise ValueError(f"cannot lock training output {output}: {error}") from error

    latest = output / "latest.pt"
    metrics = output / "metrics.jsonl"
    if fork and any(path.name != ".train.lock" for path in output.iterdir()):
      raise ValueError("fork-opponent requires a new empty output directory")
    if latest.exists() or latest.is_symlink():
      if resume is None or Path(resume).resolve() != latest.resolve():
        raise ValueError(
          "output contains a checkpoint; resume its latest.pt or choose a new directory"
        )
    elif metrics.exists() and metrics.stat().st_size:
      raise ValueError("output contains training metrics without latest.pt; choose a new directory")
    elif any(output.glob("checkpoint_*.pt")):
      raise ValueError("output contains snapshots without latest.pt; choose a new directory")
    elif (output / "initial.pt").exists() and (
      resume is None or Path(resume).resolve() != (output / "initial.pt").resolve()
    ):
      raise ValueError("output contains initial.pt; resume it or choose a new directory")
    yield


@contextmanager
def training_output(output, resume=None, *, fork=False):
  """启动时只由主进程锁定目录和检查断点，所有进程共享校验结果。"""
  import torch.distributed as dist

  distributed = dist.is_initialized()
  with ExitStack() as stack:
    error = [None]
    if not distributed or dist.get_rank() == 0:
      try:
        stack.enter_context(_lock_training_output(output, resume, fork))
      except (OSError, ValueError) as exception:
        error[0] = str(exception)
    if distributed:
      dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
      raise ValueError(error[0])
    yield


def move_config(config):
  settings = {"width": config.width, "history_length": config.history_limit}
  if config.architecture == "ataraxos":
    settings.update(
      architecture="ataraxos", depth=config.transformer_depth, heads=config.transformer_heads
    )
    if config.use_capture_counts:
      settings["use_capture_counts"] = True
  return settings


COORDINATE_FORMAT_KEY = "two_dark_coordinate_format"
BOARD_XY = "board-xy-v1"
LEGACY_ZERO = "legacy-zero-v1"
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


def _migrate_zero_coordinate_weights(weights, columns):
  """Preserve the linear input under the old normalized coordinates (-1, -1)."""
  weight = weights[_WEIGHT]
  bias = weights[_BIAS]
  if weight.ndim != 2 or weight.shape[1] <= columns.stop or bias.shape != weight.shape[:1]:
    raise ValueError("unexpected two-dark cell projection shape")
  result = dict(weights)
  result[_WEIGHT] = weight.clone()
  result[_BIAS] = (bias.float() - weight[:, columns].float().sum(dim=1)).to(bias.dtype)
  result[_WEIGHT][:, columns] = 0
  return result


def migrate_zero_coordinate_checkpoint(checkpoint, model, *, keep_optimizer):
  """Migrate move weights, EMA, and the two Adam columns with the changed input."""
  columns = model.coordinate_columns
  checkpoint["model"] = _migrate_zero_coordinate_weights(checkpoint["model"], columns)
  if "ema_model" in checkpoint:
    checkpoint["ema_model"] = _migrate_zero_coordinate_weights(checkpoint["ema_model"], columns)

  if keep_optimizer and "optimizer" in checkpoint:
    parameter_names = [name for name, _ in model.named_parameters()]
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
        moments[name][:, columns] = 0
  checkpoint[COORDINATE_FORMAT_KEY] = BOARD_XY
  return checkpoint


def move_checkpoint_weights(checkpoint):
  """把独立保存的跳过参数接回原模型权重，保留严格加载所需的完整名称。"""
  base = checkpoint["model"]
  if "pass_policy" not in checkpoint:
    return base
  pass_policy = checkpoint["pass_policy"]
  if (
    not isinstance(pass_policy, dict)
    or not pass_policy
    or any(
      not isinstance(key, str) or not key.startswith(PASS_POLICY_PREFIX) or key in base
      for key in pass_policy
    )
  ):
    raise ValueError("invalid pass_policy checkpoint weights")
  return {**base, **pass_policy}


def rng_state(rng, device):
  import torch

  return {
    "numpy_rng": rng.bit_generator.state,
    "torch_rng": torch.get_rng_state(),
    "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
  }


def restore_rng(state, rng, device):
  import torch

  rng.bit_generator.state = state["numpy_rng"]
  torch.set_rng_state(state["torch_rng"])
  if device.type == "cuda" and state["cuda_rng"] is not None:
    torch.cuda.set_rng_state(state["cuda_rng"], device)


def checkpoint_state(model, optimizer, config, rng, workers, update, plies):
  states = workers.gather(rng_state(rng, workers.device))
  if workers.rank != 0:
    return None
  # 字段与既有 Titan 完整断点相同，保存原模型而非 DDP 包装器。
  weights = model.state_dict()
  quiet_head = getattr(model, "quiet_draw_value", None)
  pass_policy = getattr(model, "pass_policy", None)
  state = {
    "version": CHECKPOINT_VERSION,
    "ruleset": RULESET,
    "update": update,
    "plies": plies,
    "config": asdict(config),
    "model_config": move_config(config),
    "history_limit": config.history_limit,
    "model": (
      {
        key: value
        for key, value in weights.items()
        if not key.startswith(("quiet_draw_value.", PASS_POLICY_PREFIX))
      }
      if quiet_head is not None or pass_policy is not None
      else weights
    ),
    "optimizer": optimizer.state_dict(),
    "world_size": workers.size,
    "rank_rng": states,
  }
  if quiet_head is not None:
    state["quiet_draw_value"] = quiet_head.state_dict()
  if pass_policy is not None:
    state["pass_policy"] = {
      key: value for key, value in weights.items() if key.startswith(PASS_POLICY_PREFIX)
    }
  return state


def read_setup_checkpoint(path):
  import torch

  checkpoint = torch.load(path, map_location="cpu", weights_only=True)
  if (
    not isinstance(checkpoint, dict)
    or checkpoint.get("format") != SETUP_FORMAT
    or checkpoint.get("ruleset") != RULESET
  ):
    raise ValueError("incompatible Ataraxos setup format or ruleset")
  return checkpoint


def save_setup_checkpoint(path, policy, optimizer, rng, iteration, config, initial=None):
  atomic_save(
    {
      "format": SETUP_FORMAT,
      "ruleset": RULESET,
      "model_config": policy.model.config,
      "model": policy.model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "iteration": iteration,
      "rng": rng.bit_generator.state,
      "config": config,
      "initial": str(initial) if initial is not None else None,
    },
    path,
  )


def latest_snapshots(directory, count):
  snapshots = []
  for path in directory.glob("checkpoint_*.pt"):
    suffix = path.stem.removeprefix("checkpoint_")
    if suffix.isascii() and suffix.isdecimal() and path.is_file():
      snapshots.append((int(suffix), path))
  return [path for _, path in sorted(snapshots)[-count:]]


def device_rng_state(device):
  import torch

  return {
    "torch": torch.get_rng_state(),
    "cuda": torch.cuda.get_rng_state(device),
  }


def restore_device_rng(state, device):
  import torch

  if state is None:
    return
  torch.set_rng_state(state["torch"].cpu())
  torch.cuda.set_rng_state(state["cuda"].cpu(), device=device)
