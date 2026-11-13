"""Convert QQ Game JQL deployments into reproducible, seat-local layout pools."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from . import KINDS, LAYOUT_SIZE, RULESET, SEATS, Kind, board, deployment_mask
from .setup_policy import _geometry


FORMAT = "junqi-human-layouts-v2"
_JQL_HEADER = b"QQGame JQL File\0"
_JQL_KINDS = (Kind.FLAG, Kind.MINE, Kind.BOMB, Kind.MARSHAL, Kind.ARMY, Kind.DIVISION,
              Kind.BRIGADE, Kind.REGIMENT, Kind.BATTALION, Kind.COMPANY, Kind.PLATOON, Kind.ENGINEER)


def decode_jql(record):
    """Decode the occupied cells of a 20-byte header plus 6×5 QQ board."""
    if len(record) != 50 or not record.startswith(_JQL_HEADER):
        raise ValueError("expected a 50-byte QQ Game JQL file")
    grid = np.frombuffer(record[20:], dtype=np.uint8)
    occupied = board()["deployment_cells"][0]
    codes = grid[occupied]
    if np.count_nonzero(grid) != LAYOUT_SIZE or np.any((codes < 2) | (codes > 13)):
        raise ValueError("invalid JQL board cells or piece codes")
    layout = bytes(_JQL_KINDS[code - 2] for code in codes)
    deployment_mask(0, layout)
    return layout


def _compatible_category(components):
    if any(any(tag in component for tag in ("全明", "单挑", "單挑", "两国", "兩國"))
           or ("双明" in component and "四暗" not in component)
           or ("双控" in component and "非双控" not in component)
           for component in components):
        return "other-mode"
    return "four-dark" if any("四暗" in component for component in components) else "unlabelled"


def _family(layout, mirror):
    reflected = bytes(layout[index] for index in mirror)
    return min(layout, reflected)


def _split_families(families, holdout_fraction, seed):
    if len(families) < 2:
        raise ValueError("need at least two distinct layout families")
    salt = str(seed).encode("ascii") + b":"
    ordered = sorted(families, key=lambda layout: hashlib.sha256(salt + layout).digest())
    held_out = min(len(ordered) - 1, max(1, round(len(ordered) * holdout_fraction)))
    return ordered[held_out:], ordered[:held_out]


def import_layouts(source, *, include_unlabelled=False, holdout_fraction=0.1, seed=0):
    """Keep source orientations and keep mirror pairs together when splitting."""
    source = Path(source)
    if not source.is_dir():
        raise ValueError(f"expected an extracted JQL directory: {source}")
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout fraction must be between zero and one")
    _, _, mirror = _geometry()
    stats = Counter()
    families = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() != ".jql" or not path.is_file() or path.is_symlink():
            continue
        stats["jql_files"] += 1
        category = _compatible_category((source.name, *path.relative_to(source).parts[:-1]))
        try:
            layout = decode_jql(path.read_bytes())
        except ValueError:
            stats["invalid_jql"] += 1
            continue
        stats["valid_jql"] += 1
        stats[f"valid_{category.replace('-', '_')}"] += 1
        if category == "other-mode" or (category == "unlabelled" and not include_unlabelled):
            continue
        stats["selected_files"] += 1
        families.setdefault(_family(layout, mirror), set()).add(layout)
    train_keys, holdout_keys = _split_families(families, holdout_fraction, seed)
    training = [row for key in train_keys for row in sorted(families[key])]
    holdout = [row for key in holdout_keys for row in sorted(families[key])]
    stats.update(
        unique_layouts=len(training) + len(holdout), unique_mirror_families=len(families),
        train_layouts=len(training), holdout_layouts=len(holdout),
        train_families=len(train_keys), holdout_families=len(holdout_keys),
    )
    return training, holdout, dict(stats)


class HumanLayoutPolicy:
    """Uniform over distinct layouts in their original recorded orientations."""

    def __init__(self, layouts):
        rows = np.asarray(layouts)
        if rows.ndim != 2 or rows.shape[1] != LAYOUT_SIZE or not len(rows):
            raise ValueError(f"expected a nonempty [N, {LAYOUT_SIZE}] array of layouts")
        if not np.issubdtype(rows.dtype, np.integer) or np.any((rows < 0) | (rows >= KINDS)):
            raise ValueError("layout entries must be valid integer piece kinds")
        unique = {}
        for row in rows.astype(np.uint8):
            layout = row.tobytes()
            deployment_mask(0, layout)
            unique.setdefault(layout, None)
        self.layouts = np.frombuffer(b"".join(unique), dtype=np.uint8).reshape(-1, LAYOUT_SIZE)

    def sample(self, rng, count=None):
        size = 1 if count is None else count
        if size < 0:
            raise ValueError("layout count must be nonnegative")
        layouts = self.layouts[rng.integers(len(self.layouts), size=size)]
        return layouts[0] if count is None else layouts

    def sample_layouts(self, rng, count):
        return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

    @classmethod
    def from_data(cls, data):
        if (not isinstance(data, dict) or data.get("format") != FORMAT or
                data.get("ruleset") != RULESET):
            raise ValueError("incompatible human layout format or ruleset")
        return cls(data.get("layouts"))

    @classmethod
    def load(cls, path):
        return cls.from_data(json.loads(Path(path).read_text(encoding="utf-8")))


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory containing extracted JQL files")
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--holdout-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="optional input archive for source provenance")
    parser.add_argument("--include-unlabelled", action="store_true")
    parser.add_argument("--holdout-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    try:
        outputs = (args.train_output, args.holdout_output, args.report)
        if len({path.resolve() for path in outputs}) != len(outputs):
            raise ValueError("train, holdout and report outputs must be different paths")
        training, holdout, stats = import_layouts(
            args.source, include_unlabelled=args.include_unlabelled,
            holdout_fraction=args.holdout_fraction, seed=args.seed,
        )
        metadata = {
            "source": args.archive.name if args.archive else args.source.name,
            "source_sha256": (hashlib.sha256(args.archive.read_bytes()).hexdigest()
                              if args.archive else None),
            "selection": "four-dark-and-unlabelled" if args.include_unlabelled else "tagged-four-dark",
            "split_seed": args.seed,
            "holdout_fraction": args.holdout_fraction,
            "deduplication": "exact-layout",
            "split_group": "mirror-family",
            "sampling": "original-orientation",
        }
        for path, layouts, split in ((args.train_output, training, "train"),
                                     (args.holdout_output, holdout, "holdout")):
            _write_json(path, {
                "format": FORMAT, "ruleset": RULESET, "split": split, "provenance": metadata,
                "layouts": [list(layout) for layout in layouts],
            })
        _write_json(args.report, {"provenance": metadata, **stats})
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
