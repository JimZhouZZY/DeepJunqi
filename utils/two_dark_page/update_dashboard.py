#!/usr/bin/env python3
"""从本地训练指标和评测记录生成独立看板。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import ROOT

DEFAULT_OUTPUT = ROOT / "artifacts" / "two-dark-training-dashboard.html"


def snapshot_jsonl(source: Path, destination: Path) -> None:
  payload = source.read_bytes()
  lines = payload.splitlines(keepends=True)
  for index, line in enumerate(lines):
    if not line.strip():
      continue
    try:
      json.loads(line)
    except json.JSONDecodeError:
      if index == len(lines) - 1 and not line.endswith(b"\n"):
        lines.pop()
        break
      raise
  destination.write_bytes(b"".join(lines))


def refresh(args: argparse.Namespace) -> None:
  source = args.local_run_dir.resolve()
  metrics = source / "training" / "metrics.jsonl"
  if not metrics.is_file():
    metrics = source / "metrics.jsonl"
  schedule = source / "evaluation-schedule"
  summary = schedule / "summary.jsonl"
  output = Path(args.output).resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  svg = output.with_name(output.stem + ".svg")
  with tempfile.TemporaryDirectory(prefix=".dashboard-", dir=output.parent) as folder:
    staging = Path(folder)
    snapshot_metrics = staging / "metrics.jsonl"
    snapshot_summary = staging / "summary.jsonl"
    snapshot_jsonl(metrics, snapshot_metrics)
    if summary.is_file():
      snapshot_jsonl(summary, snapshot_summary)
    else:
      snapshot_summary.touch()
    telemetry = [
      "--metrics",
      str(snapshot_metrics),
      "--summary",
      str(snapshot_summary),
      "--fixed-evals-dir",
      str(schedule),
      "--fixed-reference-update",
      str(args.fixed_reference_update),
    ]
    staged_svg = staging / svg.name
    staged_html = staging / output.name
    subprocess.run(
      [
        sys.executable,
        "-m",
        "utils.two_dark_page.plot_training",
        *telemetry,
        "--output",
        str(staged_svg),
      ],
      check=True,
      stdout=subprocess.DEVNULL,
    )
    subprocess.run(
      [
        sys.executable,
        "-m",
        "utils.two_dark_page.dashboard",
        *telemetry,
        "--svg",
        str(staged_svg),
        "--output",
        str(staged_html),
      ],
      check=True,
      stdout=subprocess.DEVNULL,
    )
    staged_svg.replace(svg)
    staged_html.replace(output)
  print(json.dumps({"dashboard": str(output), "svg": str(svg)}, ensure_ascii=False))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--local-run-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
  parser.add_argument("--fixed-reference-update", type=int, default=3000)
  parser.add_argument("--watch", action="store_true", help="refresh until interrupted")
  parser.add_argument("--interval", type=float, default=60.0, help="seconds between refreshes")
  args = parser.parse_args()
  while True:
    try:
      refresh(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
      print(f"dashboard refresh failed: {error}", file=sys.stderr)
      if not args.watch:
        raise SystemExit(1) from None
    if not args.watch:
      return
    time.sleep(max(1.0, args.interval))


if __name__ == "__main__":
  main()
