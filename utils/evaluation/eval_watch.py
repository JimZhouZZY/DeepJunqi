#!/usr/bin/env python3
"""在指定更新代数评测保存的双暗模型。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch


def checkpoint_update(path: Path) -> tuple[int, int]:
  checkpoint = torch.load(path, map_location="cpu", weights_only=False)
  return int(checkpoint["update"]), int(checkpoint.get("env_steps_total", 0))


def atomic_copy(source: Path, destination: Path) -> None:
  temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
  try:
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)
  finally:
    temporary.unlink(missing_ok=True)


def evaluated_updates(schedule: Path) -> set[int]:
  result = set()
  summary = schedule / "summary.jsonl"
  if not summary.exists():
    return result
  for line in summary.read_text(encoding="utf-8").splitlines():
    try:
      payload = json.loads(line)
      result.add(int(payload["target_update"]))
    except (ValueError, KeyError):
      continue
  return result


def next_pending_target(
  schedule: Path, completed: set[int], current_update: int, milestone: int
) -> int:
  candidates = [
    target
    for target in range(milestone, current_update + 1, milestone)
    if target not in completed and (schedule / f"checkpoint-update-{target}.pt").exists()
  ]
  if candidates:
    return min(candidates)
  return ((current_update // milestone) + 1) * milestone


def run_eval(args: argparse.Namespace, target: int, checkpoint: Path, schedule: Path) -> None:
  checkpoint_copy = schedule / f"checkpoint-update-{target}.pt"
  if checkpoint != checkpoint_copy:
    atomic_copy(checkpoint, checkpoint_copy)
  actual_update, _ = checkpoint_update(checkpoint_copy)
  if actual_update != target:
    checkpoint_copy.unlink(missing_ok=True)
    raise RuntimeError(
      f"checkpoint update changed during copy: expected {target}, got {actual_update}"
    )

  eval_path = schedule / f"eval-{target}.json"
  command = [
    sys.executable,
    "-m",
    "junqi.arena",
    "--ruleset",
    "two-dark-v1",
    "--checkpoint",
    str(checkpoint_copy),
    "--reference-checkpoint",
    str(args.reference_checkpoint),
    "--layout-library",
    str(args.layout_library),
    "--games",
    str(args.games),
    "--seed",
    str(args.seed + target),
    "--stochastic",
    "--device",
    args.device,
    "--output",
    str(eval_path),
  ]
  subprocess.run(command, check=True)
  fixed_path = schedule / f"fixed-baseline-eval-{target}.json"
  atomic_copy(eval_path, fixed_path)

  summary = schedule / "summary.jsonl"
  progress = schedule / "progress.json"
  manage = Path(__file__).with_name("schedule.py")
  subprocess.run(
    [
      sys.executable,
      str(manage),
      "summarize",
      "--checkpoint",
      str(checkpoint_copy),
      "--metrics",
      str(args.run_dir / "metrics.jsonl"),
      "--eval",
      str(eval_path),
      "--fixed-eval",
      str(fixed_path),
      "--fixed-reference-update",
      str(args.reference_update),
      "--summary",
      str(summary),
      "--progress",
      str(progress),
      "--target",
      str(target),
      "--games",
      str(args.games),
      "--window-updates",
      str(args.window_updates),
      "--base-update",
      str(args.base_update),
      "--base-env-steps",
      str(args.base_env_steps),
      "--target-env-steps",
      str(args.target_env_steps),
    ],
    check=True,
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--reference-checkpoint", type=Path, required=True)
  parser.add_argument("--layout-library", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--games", type=int, default=512)
  parser.add_argument("--seed", type=int, default=20262227)
  parser.add_argument("--reference-update", type=int, default=3000)
  parser.add_argument("--milestone-updates", type=int, default=50)
  parser.add_argument("--window-updates", type=int, default=50)
  parser.add_argument("--base-update", type=int, default=0)
  parser.add_argument("--base-env-steps", type=int, default=0)
  parser.add_argument("--target-env-steps", type=int, default=1_000_000_000)
  parser.add_argument("--poll-seconds", type=float, default=10.0)
  args = parser.parse_args()
  if args.games < 1:
    parser.error("--games must be positive")
  if args.milestone_updates < 1 or args.window_updates < 1:
    parser.error("milestone and summary intervals must be positive")
  args.run_dir = args.run_dir.resolve()
  args.reference_checkpoint = args.reference_checkpoint.resolve()
  args.layout_library = args.layout_library.resolve()
  schedule = args.run_dir / "evaluation-schedule"
  schedule.mkdir(parents=True, exist_ok=True)
  latest = args.run_dir / "latest.pt"
  completed = evaluated_updates(schedule)
  current_update, _ = checkpoint_update(latest)
  next_target = next_pending_target(schedule, completed, current_update, args.milestone_updates)
  print(json.dumps({"current_update": current_update, "next_target": next_target}), flush=True)
  while True:
    current_update, _ = checkpoint_update(latest)
    if current_update >= next_target:
      saved_checkpoint = schedule / f"checkpoint-update-{next_target}.pt"
      if current_update == next_target or saved_checkpoint.exists():
        try:
          run_eval(
            args, next_target, saved_checkpoint if saved_checkpoint.exists() else latest, schedule
          )
        except Exception as error:
          print(json.dumps({"target": next_target, "evaluation_error": str(error)}), flush=True)
          time.sleep(max(10.0, args.poll_seconds))
          continue
        completed.add(next_target)
        next_target = next_pending_target(
          schedule, completed, current_update, args.milestone_updates
        )
        continue
      next_target = next_pending_target(schedule, completed, current_update, args.milestone_updates)
    time.sleep(max(1.0, args.poll_seconds))


if __name__ == "__main__":
  main()
