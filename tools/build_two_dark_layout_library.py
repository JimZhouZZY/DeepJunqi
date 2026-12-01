"""Build a reproducible legal two-dark layout bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from junqi.two_dark import RULESET, random_layouts


def build(output: Path, count: int, seed: int):
  if count < 1:
    raise ValueError("count must be positive")
  rows = {}
  for index in range(count):
    layouts = np.asarray(random_layouts(seed + index), dtype=np.uint8)
    rows.setdefault(layouts.tobytes(), layouts)
  layouts = np.stack(list(rows.values()))
  digest = hashlib.sha256(layouts.tobytes()).hexdigest()
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(output, layouts=layouts)
  metadata = {
    "format": "two-dark-layout-bank-v1",
    "ruleset": RULESET,
    "requested": count,
    "unique": len(layouts),
    "seed": seed,
    "sha256": digest,
    "shape": list(layouts.shape),
  }
  output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
  print(json.dumps(metadata))


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", required=True)
  parser.add_argument("--count", type=int, default=8192)
  parser.add_argument("--seed", type=int, default=20261122)
  args = parser.parse_args()
  build(Path(args.output), args.count, args.seed)
