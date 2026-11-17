"""Evaluate immutable training checkpoints periodically."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
import traceback

import torch

from .evaluation import _latest_snapshots, evaluate, make_policy
from .setup_policy import load_setup_policy


_SHANGHAI = timezone(timedelta(hours=8))


def _checkpoint(run_dir):
    snapshots = _latest_snapshots(run_dir, 1)
    if snapshots:
        return snapshots[0]
    initial = run_dir / "initial.pt"
    return initial if initial.is_file() else None


def _write_report(output, rows):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent,
                            prefix=f".{output.name}.", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(rows, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)


def _evaluate_snapshot(checkpoint, output, args, setup, opponents):
    if output.exists():
        return
    stamp = datetime.now(_SHANGHAI).isoformat(timespec="seconds")
    print(f"{stamp} evaluating {checkpoint}", flush=True)
    candidate = make_policy(str(checkpoint), device=args.device)
    rows = []
    for opponent in opponents:
        row = evaluate(candidate, opponent, pairs=args.pairs, batch_size=args.batch_size,
                       seed=args.seed, shared_setup=setup, diagnostics=True)
        row["shared_setup"] = str(args.setup)
        row["checkpoint_sampling"] = "categorical"
        row["evaluation_started_at"] = stamp
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    _write_report(output, rows)


def _prune_snapshots(run_dir, evaluated, keep_recent, keep_daily, protected):
    """Prune old weights-only snapshots after a successful periodic evaluation."""
    snapshots = _latest_snapshots(run_dir, sys.maxsize)
    if evaluated not in snapshots:
        return
    recent = set(snapshots[-keep_recent:])
    first_day = datetime.now(_SHANGHAI).date() - timedelta(days=keep_daily - 1)
    newest_by_day = {}
    for path in snapshots:
        try:
            day = datetime.fromtimestamp(path.stat().st_mtime, _SHANGHAI).date()
        except FileNotFoundError:
            continue
        if day >= first_day:
            newest_by_day[day] = path
    retain = recent | set(newest_by_day.values())
    for path in snapshots[:snapshots.index(evaluated)]:
        if path in retain or path.is_symlink() or path.resolve() in protected:
            continue
        try:
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            step = int(path.stem.removeprefix("checkpoint_"))
            if (isinstance(state, dict) and "model" in state and state.get("update") == step
                    and "optimizer" not in state and "rank_rng" not in state):
                path.unlink()
                print(f"pruned old weights-only snapshot {path}", flush=True)
        except FileNotFoundError:
            continue
        except Exception as error:
            print(f"retained unreadable snapshot {path}: {error}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path,
                        help="directory with immutable checkpoint_NNNN.pt files")
    parser.add_argument("--report-dir", type=Path,
                        help="report directory for this evaluation panel (default: RUN_DIR/eval)")
    parser.add_argument("--setup", required=True, type=Path, help="fixed shared evaluation layout pool")
    parser.add_argument("--opponent", required=True, action="append", help="fixed checkpoint or named heuristic")
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026111399)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--interval-seconds", type=float, default=1800)
    parser.add_argument("--once", action="store_true", help="evaluate one snapshot and exit")
    parser.add_argument("--checkpoint", type=Path, help="use this snapshot for a one-off evaluation")
    parser.add_argument("--keep-recent", type=int, default=0,
                        help="keep this many recent snapshots and prune older weights-only snapshots")
    parser.add_argument("--keep-daily", type=int, default=0,
                        help="also keep the newest snapshot of each of these Shanghai calendar days")
    args = parser.parse_args()

    if min(args.pairs, args.batch_size, args.threads) < 1 or args.seed < 0:
        parser.error("pairs, batch size and threads must be positive, and seed must be nonnegative")
    if not math.isfinite(args.interval_seconds) or args.interval_seconds <= 0:
        parser.error("interval seconds must be positive and finite")
    if args.checkpoint is not None and not args.once:
        parser.error("--checkpoint requires --once")
    if min(args.keep_recent, args.keep_daily) < 0 or (args.keep_daily and not args.keep_recent):
        parser.error("retention requires positive --keep-recent and nonnegative --keep-daily")
    if args.checkpoint is not None and args.keep_recent:
        parser.error("snapshot retention requires automatic checkpoint selection")
    if not args.run_dir.is_dir():
        parser.error("--run-dir must be an existing directory")

    torch.set_num_threads(args.threads)
    setup = load_setup_policy(args.setup, device=args.device)
    opponents = [make_policy(spec, device=args.device) for spec in dict.fromkeys(args.opponent)]
    protected = {Path(spec).resolve() for spec in args.opponent} if args.keep_recent else set()
    output_dir = args.report_dir if args.report_dir is not None else args.run_dir / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)
    while True:
        started = monotonic()
        checkpoint = args.checkpoint or _checkpoint(args.run_dir)
        if checkpoint is not None:
            output = output_dir / f"{checkpoint.stem}.json"
            try:
                _evaluate_snapshot(checkpoint, output, args, setup, opponents)
                if args.keep_recent:
                    _prune_snapshots(args.run_dir, checkpoint, args.keep_recent,
                                     args.keep_daily, protected)
            except Exception:
                if args.once:
                    raise
                traceback.print_exc(file=sys.stderr)
        elif args.once:
            parser.error("no completed snapshot or initial.pt in --run-dir")
        if args.once:
            return
        sleep(max(1.0, args.interval_seconds - (monotonic() - started)))


if __name__ == "__main__":
    main()
