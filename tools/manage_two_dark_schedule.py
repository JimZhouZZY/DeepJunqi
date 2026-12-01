#!/usr/bin/env python3
"""State, throughput, metadata, and retention management for long two-dark runs."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

CHECKPOINT_RE = re.compile(r"^checkpoint-update-(\d+)\.pt$")
EVAL_RE = re.compile(r"^eval-(\d+)\.json$")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(text)
        temporary = Path(handle.name)
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_meta(path: Path) -> dict[str, Any]:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") not in ("two-dark-ataraxos-v1", "two-dark-ataraxos-v2", "two-dark-ataraxos-v5"):
        raise RuntimeError(f"unsupported checkpoint format in {path}")
    if "update" not in checkpoint or "env_steps_total" not in checkpoint:
        raise RuntimeError(f"checkpoint lacks authoritative env_steps_total: {path}")
    return {
        "update": int(checkpoint["update"]),
        "env_steps_total": int(checkpoint["env_steps_total"]),
        "sha256": sha256(path),
    }


def parse_metrics(path: Path) -> tuple[dict[int, dict[str, Any]], list[str]]:
    if not path.exists():
        return {}, []
    rows: dict[int, dict[str, Any]] = {}
    malformed: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines):
                malformed.append(f"tail line {index}")
                continue
            raise RuntimeError(f"invalid metrics JSON at line {index} in {path}")
        update = int(row["update"])
        if update in rows:
            previous = json.dumps(rows[update], ensure_ascii=False, sort_keys=True)
            current = json.dumps(row, ensure_ascii=False, sort_keys=True)
            if previous != current:
                malformed.append(f"duplicate update {update} differs")
        rows[update] = row
    return rows, malformed


def repair_metrics(args: argparse.Namespace) -> None:
    path = Path(args.metrics)
    meta = checkpoint_meta(Path(args.checkpoint))
    rows, issues = parse_metrics(path)
    conflicting = [issue for issue in issues if issue.startswith("duplicate update")]
    if conflicting:
        raise RuntimeError("; ".join(conflicting))
    kept = {update: row for update, row in rows.items() if update <= meta["update"]}
    kept_updates = sorted(kept)
    if kept_updates:
        expected = list(range(args.base_update + 1, kept_updates[-1] + 1))
        missing = sorted(set(expected) - set(kept_updates))
        if missing:
            raise RuntimeError(f"metrics has missing updates before {meta['update']}: {missing[:8]}")
    changed = issues or len(kept) != len(rows) or path.read_text(encoding="utf-8").splitlines() != [json.dumps(kept[u], ensure_ascii=False) for u in kept_updates]
    if changed and path.exists():
        backup = path.with_name(f"{path.name}.repair-{time.strftime('%Y%m%dT%H%M%S')}")
        shutil.copy2(path, backup)
        text = "".join(json.dumps(kept[u], ensure_ascii=False) + "\n" for u in kept_updates)
        atomic_write(path, text)
        print(json.dumps({"repaired": True, "backup": str(backup), "issues": issues, "kept_updates": len(kept_updates)}))
    else:
        print(json.dumps({"repaired": False, "kept_updates": len(kept_updates)}))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def eval_score(eval_path: Path, target: int | None = None) -> tuple[float | None, float | None, float | None]:
    if not eval_path.exists():
        return None, None, None
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if target is not None and int(data.get("checkpoint_update", -1)) != target:
        return None, None, None
    cases = data.get("cases", [])
    expected_full = {"current_vs_random_seat0", "current_vs_random_seat1", "current_vs_reference_seat0", "current_vs_reference_seat1"}
    expected_reference_only = {"current_vs_reference_seat0", "current_vs_reference_seat1"}
    names = {case.get("name") for case in cases}
    if names not in (expected_full, expected_reference_only) or any(int(case.get("games", -1)) != 512 for case in cases):
        return None, None, None
    def score(case):
        if "current_score_all" in case:
            return float(case["current_score_all"])
        draws = int(case["games"]) - int(case["decisive"])
        return (float(case["current_wins"]) + 0.5 * draws) / max(1, int(case["games"]))

    random_scores = [score(case) for case in cases if case["name"].startswith("current_vs_random")]
    reference_scores = [score(case) for case in cases if case["name"].startswith("current_vs_reference")]
    random_score = sum(random_scores) / len(random_scores) if random_scores else None
    reference_score = sum(reference_scores) / len(reference_scores)
    combined = reference_score if random_score is None else (random_score + reference_score) / 2
    return combined, random_score, reference_score


def fixed_reference_score(
    eval_path: Path,
    target: int | None = None,
    reference_update: int | None = None,
) -> float | None:
    if not eval_path.exists():
        return None
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if target is not None and int(data.get("checkpoint_update", -1)) != target:
        return None
    if reference_update is not None and int(data.get("reference_update", -1)) != reference_update:
        return None
    cases = [case for case in data.get("cases", []) if case.get("name", "").startswith("current_vs_reference")]
    if len(cases) != 2 or any(int(case.get("games", -1)) != 512 for case in cases):
        return None
    scores = []
    for case in cases:
        if "current_score_all" in case:
            scores.append(float(case["current_score_all"]))
        else:
            draws = int(case["games"]) - int(case["decisive"])
            scores.append((float(case["current_wins"]) + 0.5 * draws) / max(1, int(case["games"])))
    return sum(scores) / len(scores)


def random_evaluation_score(eval_path: Path, target: int | None = None) -> float | None:
    if not eval_path.exists():
        return None
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    if target is not None and int(data.get("checkpoint_update", -1)) != target:
        return None
    cases = [case for case in data.get("cases", []) if case.get("name", "").startswith("current_vs_random")]
    if len(cases) != 2 or any(int(case.get("games", -1)) != 512 for case in cases):
        return None
    scores = []
    for case in cases:
        if "current_score_all" in case:
            scores.append(float(case["current_score_all"]))
        else:
            draws = int(case["games"]) - int(case["decisive"])
            scores.append((float(case["current_wins"]) + 0.5 * draws) / max(1, int(case["games"])))
    return sum(scores) / len(scores)


def status(args: argparse.Namespace) -> None:
    meta = checkpoint_meta(Path(args.checkpoint))
    rows, _ = parse_metrics(Path(args.metrics))
    accepted = {update: row for update, row in rows.items() if update <= meta["update"]}
    accepted_updates = sorted(accepted)
    if accepted_updates:
        expected = list(range(args.base_update + 1, accepted_updates[-1] + 1))
        missing = sorted(set(expected) - set(accepted_updates))
        if missing:
            raise RuntimeError(f"metrics missing updates: {missing[:8]}")
    milestones = []
    for path in Path(args.schedule).glob("eval-*.json"):
        match = EVAL_RE.match(path.name)
        if match:
            target = int(match.group(1))
            if eval_score(path, target)[0] is not None:
                milestones.append(target)
    milestones.sort()
    if not milestones:
        expected_milestones = []
    else:
        start = args.base_update if milestones[0] == args.base_update else args.base_update + args.milestone_updates
        expected_milestones = list(range(start, milestones[-1] + 1, args.milestone_updates))
    if milestones != expected_milestones:
        raise RuntimeError(f"evaluation milestones are not contiguous: {milestones}")
    latest_eval = milestones[-1] if milestones else args.base_update
    total = meta["env_steps_total"]
    result = {
        "checkpoint_update": meta["update"],
        "checkpoint_env_steps_total": total,
        "latest_evaluated_update": latest_eval,
        "base_update": args.base_update,
        "base_env_steps": args.base_env_steps,
        "new_env_steps": total - args.base_env_steps,
        "total_env_steps": total,
        "target_env_steps": args.target_env_steps,
        "remaining_env_steps": max(0, args.target_env_steps - total),
        "overshoot_env_steps": max(0, total - args.target_env_steps),
    }
    print(json.dumps(result, sort_keys=True))


def summarize(args: argparse.Namespace) -> None:
    target = int(args.target)
    checkpoint = checkpoint_meta(Path(args.checkpoint))
    if checkpoint["update"] != target:
        raise RuntimeError(f"summary checkpoint update {checkpoint['update']} != target {target}")
    metrics, _ = parse_metrics(Path(args.metrics))
    first = max(target - args.window_updates + 1, min(metrics, default=target), args.base_update + 1)
    rows = [row for update, row in metrics.items() if first <= update <= target]
    expected = target - first + 1
    if not rows or len(rows) != expected:
        raise RuntimeError(f"expected {expected} complete metric updates for target {target}, got {len(rows)}")
    steps = sum(int(rank["steps"]) for row in rows for rank in row["ranks"])
    wall_seconds = sum(max(float(rank["seconds"]) for rank in row["ranks"]) for row in rows)
    rate = steps / wall_seconds if wall_seconds else 0.0
    combined, random_score, reference_score = eval_score(Path(args.eval), target)
    if combined is None:
        raise RuntimeError(f"invalid evaluation file {args.eval}")
    fixed_score = None
    if args.fixed_eval:
        fixed_score = fixed_reference_score(
            Path(args.fixed_eval), target, args.fixed_reference_update
        )
        if fixed_score is None:
            raise RuntimeError(f"invalid fixed-reference evaluation file {args.fixed_eval}")
    total_steps = checkpoint["env_steps_total"]
    summary = {
        "target_update": target,
        "window_start_update": first,
        "window_updates": len(rows),
        "env_steps": steps,
        "wall_seconds": wall_seconds,
        "env_steps_per_second": rate,
        "one_billion_env_steps_hours": 1_000_000_000 / rate / 3600 if rate else None,
        "total_env_steps": total_steps,
        "remaining_env_steps": max(0, args.target_env_steps - total_steps),
        "overshoot_env_steps": max(0, total_steps - args.target_env_steps),
        "random_score_all": random_score,
        "reference_score_all": reference_score,
        "combined_eval_score": combined,
        "checkpoint_sha256": checkpoint["sha256"],
        "evaluation_file": Path(args.eval).name,
    }
    if fixed_score is not None:
        summary["fixed_reference_update"] = int(args.fixed_reference_update)
        summary["fixed_reference_score_all"] = fixed_score
        summary["fixed_evaluation_file"] = Path(args.fixed_eval).name
    if args.random_eval:
        random_eval_score = random_evaluation_score(Path(args.random_eval), target)
        if random_eval_score is None:
            raise RuntimeError(f"invalid random evaluation file {args.random_eval}")
        summary["random_score_all"] = random_eval_score
        summary["random_evaluation_file"] = Path(args.random_eval).name
    summary_path = Path(args.summary)
    rows_out = [row for row in read_jsonl(summary_path) if int(row.get("target_update", -1)) != target]
    rows_out.append(summary)
    rows_out.sort(key=lambda row: int(row["target_update"]))
    write_jsonl(summary_path, rows_out)
    progress = {
        "target_update": target,
        "checkpoint_sha256": checkpoint["sha256"],
        "base_update": args.base_update,
        "base_env_steps": args.base_env_steps,
        "total_env_steps": total_steps,
        "target_env_steps": args.target_env_steps,
        "remaining_env_steps": max(0, args.target_env_steps - total_steps),
        "overshoot_env_steps": max(0, total_steps - args.target_env_steps),
        "latest_rate_env_steps_per_second": rate,
        "latest_one_billion_env_steps_hours": summary["one_billion_env_steps_hours"],
        "combined_eval_score": combined,
    }
    atomic_write(Path(args.progress), json.dumps(progress, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


def prune(args: argparse.Namespace) -> None:
    schedule = Path(args.schedule).resolve()
    summaries = read_jsonl(schedule / "summary.jsonl")
    ranked = []
    for row in summaries:
        target = row.get("target_update")
        if target is None:
            continue
        score = row.get("combined_eval_score")
        if score is None:
            score, _, _ = eval_score(schedule / f"eval-{int(target)}.json", int(target))
        if score is not None:
            ranked.append((float(score), int(target)))
    ranked.sort(reverse=True)
    keep = {target for _, target in ranked[: max(0, args.keep_best)]}
    keep.update(int(target) for target in args.preserve_update)
    checkpoints = []
    for path in schedule.glob("checkpoint-update-*.pt"):
        match = CHECKPOINT_RE.match(path.name)
        if match:
            checkpoints.append((int(match.group(1)), path))
    checkpoints.sort()
    if args.keep_recent > 0:
        keep.update(target for target, _ in checkpoints[-args.keep_recent :])
    deleted = []
    completed = {int(row["target_update"]) for row in summaries if "target_update" in row}
    for target, path in checkpoints:
        if target in keep or target not in completed:
            continue
        if path.resolve().parent != schedule:
            raise RuntimeError(f"refusing to delete outside schedule directory: {path}")
        path.unlink()
        deleted.append(target)
    result = {"kept_updates": sorted(keep), "deleted_updates": deleted}
    atomic_write(schedule / "retention.json", json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True))


def metadata(args: argparse.Namespace) -> None:
    metadata_path = Path(args.output)
    layout_library = Path(args.layout_library).resolve() if args.layout_library else None
    payload = {
        "schema": "two-dark-long-run-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_update": args.base_update,
        "base_env_steps": args.base_env_steps,
        "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
        "base_checkpoint_sha256": sha256(Path(args.base_checkpoint)),
        "layout_library": str(layout_library) if layout_library else None,
        "layout_library_sha256": sha256(layout_library) if layout_library else None,
        "target_env_steps": args.target_env_steps,
        "training_config": json.loads(args.training_config),
    }
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in ("base_update", "base_env_steps", "base_checkpoint_sha256", "layout_library_sha256", "target_env_steps", "training_config"):
            if old.get(key) != payload[key]:
                raise RuntimeError(f"run metadata mismatch for {key}")
        print(json.dumps(old, sort_keys=True))
        return
    atomic_write(metadata_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("repair-metrics")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--base-update", type=int, required=True)
    p.set_defaults(function=repair_metrics)

    p = sub.add_parser("status")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--schedule", required=True)
    p.add_argument("--base-update", type=int, required=True)
    p.add_argument("--base-env-steps", type=int, required=True)
    p.add_argument("--target-env-steps", type=int, required=True)
    p.add_argument("--milestone-updates", type=int, default=50)
    p.set_defaults(function=status)

    p = sub.add_parser("summarize")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--metrics", required=True)
    p.add_argument("--eval", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--progress", required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--window-updates", type=int, default=50)
    p.add_argument("--base-update", type=int, required=True)
    p.add_argument("--base-env-steps", type=int, required=True)
    p.add_argument("--target-env-steps", type=int, required=True)
    p.add_argument("--fixed-eval")
    p.add_argument("--fixed-reference-update", type=int)
    p.add_argument("--random-eval")
    p.set_defaults(function=summarize)

    p = sub.add_parser("prune")
    p.add_argument("--schedule", required=True)
    p.add_argument("--keep-recent", type=int, default=3)
    p.add_argument("--keep-best", type=int, default=3)
    p.add_argument("--preserve-update", type=int, action="append", default=[])
    p.set_defaults(function=prune)

    p = sub.add_parser("metadata")
    p.add_argument("--output", required=True)
    p.add_argument("--base-checkpoint", required=True)
    p.add_argument("--layout-library")
    p.add_argument("--base-update", type=int, required=True)
    p.add_argument("--base-env-steps", type=int, required=True)
    p.add_argument("--target-env-steps", type=int, required=True)
    p.add_argument("--training-config", required=True)
    p.set_defaults(function=metadata)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
