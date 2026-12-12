"""评测依次发布的行棋权重，达到得分门槛后固定同版本网络作为对手。"""

import argparse
import errno
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter

import numpy as np

from junqi import LAYOUT_SIZE, RULESET, SEATS, judge
from junqi.agent import load_setup_policy, make_policy
from junqi.arena import _Diagnostics, _result, _sample_layouts, play_leg
from junqi.checkpoint import latest_snapshots, write_json
from utils.elo import file_hash

SHANGHAI = timezone(timedelta(hours=8))
STABLE_SNAPSHOTS = 3
SCORE_THRESHOLD = Fraction(4, 5)
STRONG = "strong"


def _now():
  return datetime.now(SHANGHAI).isoformat(timespec="seconds")


def _read(path):
  return json.loads(path.read_text(encoding="utf-8"))


def _snapshot_update(path):
  return int(path.stem.removeprefix("checkpoint_"))


def _strong_score_streaks(reports):
  consecutive = 0
  for row in reports:
    # 用赛果计数比较，和棋计半分，恰好 80% 不达标。
    score = Fraction(2 * row["wins"] + row["draws"], 2 * row["games"])
    consecutive = consecutive + 1 if row["opponent"] == STRONG and score > SCORE_THRESHOLD else 0
    yield consecutive


def _freeze_opponent(reports, snapshots, directory):
  selection = directory / "frozen_opponent.json"
  if selection.is_file():
    selected = _read(selection)
    anchor = next(
      (
        row
        for row in reports
        if row["candidate_update"] == selected["candidate_update"]
        and row["candidate_sha256"] == selected["candidate_sha256"]
        and row["evaluation_completed_at"]
      ),
      None,
    )
    if anchor is None:
      raise ValueError(f"frozen opponent has no matching completed evaluation: {selection}")
  else:
    anchor = _strong_anchor(reports)
  if anchor is None:
    return STRONG, None, None

  name = Path(anchor["candidate"]).name
  digest = anchor["candidate_sha256"]
  frozen = directory / "frozen" / name
  if not frozen.exists():
    frozen.parent.mkdir(exist_ok=True)
    source = snapshots / name
    if file_hash(source) != digest:
      raise ValueError(f"promotion source changed since evaluation: {source}")
    os.link(source, frozen)
  if file_hash(frozen) != digest:
    raise ValueError(f"frozen opponent does not match its evaluation: {frozen}")
  return str(frozen), anchor["candidate_update"], digest


def _strong_anchor(reports):
  # 保留旧门槛已选定的对手。尚未切换的面板用已有完整赛果重算。
  anchor = next((row for row in reports if row.get("strong_win_streak") == STABLE_SNAPSHOTS), None)
  if anchor is None:
    anchor = next(
      (
        row
        for row, streak in zip(reports, _strong_score_streaks(reports))
        if streak == STABLE_SNAPSHOTS
      ),
      None,
    )
  return anchor


def _init_worker(devices, candidate, opponent, history_length):
  import torch

  global _candidate, _opponent
  torch.set_num_threads(1)
  torch.set_num_interop_threads(1)
  device = devices.get()
  if device.startswith("cuda"):
    torch.cuda.set_device(device)
  _candidate = make_policy(candidate, device)
  if _candidate.history_length != history_length:
    raise ValueError(f"expected history length {history_length}: {candidate}")
  _opponent = make_policy(opponent, device)


def _play_shard(index, layouts, seed):
  # 种子只依赖分片编号，使并行度、完成顺序和重试均不影响对局。
  leg_seeds = np.random.SeedSequence([seed, index]).spawn(2)
  diagnostics = _Diagnostics()
  outcomes, lengths, max_quiet = [], [], []
  start = perf_counter()
  for side, leg_seed in enumerate(leg_seeds):
    quiet = np.zeros(len(layouts), dtype=np.int32)
    scores, plies = play_leg(
      _candidate,
      _opponent,
      layouts,
      side,
      np.random.default_rng(leg_seed),
      diagnostics=diagnostics,
      max_quiet=quiet,
    )
    outcomes.append(scores.tolist())
    lengths.append(plies.tolist())
    max_quiet.append(quiet.tolist())
  return {
    "index": index,
    "outcomes": outcomes,
    "plies": lengths,
    "max_quiet": max_quiet,
    "diagnostics": {"quiet_limit_draws": diagnostics.quiet_limit_draws},
    "wall_seconds": perf_counter() - start,
  }


def _play_shards(args, checkpoint, manifest, directory, layouts):
  directory.mkdir(parents=True, exist_ok=True)
  shards = {}
  jobs = []
  for index, begin in enumerate(range(0, len(layouts), args.batch_size)):
    path = directory / f"{index:05d}.json"
    rows = layouts[begin : begin + args.batch_size]
    if path.is_file():
      shard = _read(path)
      if shard["index"] != index or np.shape(shard["outcomes"]) != (2, len(rows)):
        raise ValueError(f"invalid completed shard: {path}")
      shards[index] = shard
    else:
      jobs.append((index, rows))
  if not jobs:
    return list(shards.values())
  total = len(shards) + len(jobs)
  context = get_context("spawn")
  devices = context.Queue()
  workers = min(args.workers, len(jobs))
  for index in range(workers):
    devices.put(args.devices[index % len(args.devices)])
  with ProcessPoolExecutor(
    max_workers=workers,
    mp_context=context,
    initializer=_init_worker,
    initargs=(devices, str(checkpoint), manifest["opponent"], args.history_length),
  ) as pool:
    futures = {pool.submit(_play_shard, index, rows, args.seed): index for index, rows in jobs}
    try:
      for future in as_completed(futures):
        index = futures[future]
        shard = future.result()
        write_json(directory / f"{index:05d}.json", shard)
        shards[index] = shard
        print(f"{_now()} {checkpoint.name} completed {len(shards)}/{total} shards", flush=True)
    except BaseException:
      for future in futures:
        future.cancel()
      raise
  return [shards[index] for index in sorted(shards)]


def _summarize(shards, args, rng):
  outcomes = np.concatenate([row["outcomes"] for row in shards], axis=1).T
  plies = np.concatenate([row["plies"] for row in shards], axis=1).T
  max_quiet = np.concatenate([row["max_quiet"] for row in shards], axis=1).T
  if outcomes.shape != (args.pairs, 2):
    raise ValueError("expected two completed legs for every pair")
  values = np.column_stack(((outcomes.mean(axis=1) + 1) / 2, (outcomes > 0).mean(axis=1)))
  intervals = [None, None]
  if args.pairs > 1:
    samples = np.empty((4_000, 2))
    for begin in range(0, len(samples), 128):
      end = min(begin + 128, len(samples))
      indices = rng.integers(args.pairs, size=(end - begin, args.pairs))
      samples[begin:end] = values[indices].mean(axis=1)
    intervals = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
  quiet_limit_draws = sum(shard["diagnostics"]["quiet_limit_draws"] for shard in shards)
  rows = np.arange(args.pairs)
  starts = (rows % args.batch_size) % 2
  result = _result(outcomes)
  return dict(
    result,
    win_rate=result["wins"] / result["games"],
    paired_bootstrap_95=intervals[0],
    paired_win_rate_bootstrap_95=intervals[1],
    candidate_starts=_result(outcomes[rows, starts]),
    candidate_moves_second=_result(outcomes[rows, 1 - starts]),
    plies=int(plies.sum()),
    mean_plies_per_game=float(plies.mean()),
    diagnostic_shard_seconds=sum(shard["wall_seconds"] for shard in shards),
    diagnostics={
      "quiet_limit_draws": quiet_limit_draws,
      "quiet_limit_draw_rate": quiet_limit_draws / outcomes.size,
      "median_max_quiet_plies": float(np.median(max_quiet)),
    },
  )


def pending_snapshots(run_dir, reports, drain, backfill=None):
  """这一轮还该评哪些检查点，从旧到新。

  不排空时只看最新的一个。排空时取报告里最后那个之后的全部：训练机几天的产出
  可能一次性同步过来，只取最新的会让中间那些永远补不上。

  `backfill` 给了代数时改取它往后所有还没有报告的，包括代数比最后一份报告小的。
  面板按某个间隔走过一遍之后，想在其中一段里加密点，那些检查点的代数都落在最后
  一份报告之前，前两条路都会把它们当成“旧的”跳过。要个起点而不是一个开关，是因
  为收件箱里常年躺着几百个从没打算评的旧检查点，不划范围就会把它们全部评一遍。
  """
  if backfill is not None:
    done = {row["candidate_update"] for row in reports}
    return [
      path
      for path in latest_snapshots(run_dir, 2**31)
      if backfill <= _snapshot_update(path) and _snapshot_update(path) not in done
    ]
  if not drain:
    return latest_snapshots(run_dir, 1)
  last = reports[-1]["candidate_update"] if reports else 0
  return [path for path in latest_snapshots(run_dir, 2**31) if _snapshot_update(path) > last]


def judge_fingerprint(games=4, plies=240, seed=20261211):
  """裁判行为的指纹：同一套规则必然相同，规则一变必然不同。

  走子生成与退场计数都走这条路，所以行营可否通行、跳过算不算静默手数这类改动
  都会改掉它。面板用它拦住“换了引擎还往同一份报告里追加”，因为评测协议本身
  不记代码版本，分数却会跟着规则走。
  """
  trace = hashlib.sha256()
  for index in range(games):
    game = judge.game_from_layouts(
      judge.random_layouts(seed + index), first=index % SEATS, allow_pass=True
    )
    rng = np.random.default_rng(seed + index)
    for _ in range(plies):
      if game.done:
        break
      choices = game.legal_actions(canonical=True)
      if not len(choices):
        break
      action = int(rng.choice(choices))
      game.step(action, canonical=True)
      trace.update(np.asarray(game.observe(history_limit=8, canonical=True)["global"]).tobytes())
      trace.update(action.to_bytes(4, "little"))
  return trace.hexdigest()[:16]


def _validate_protocol(args):
  protocol = {
    "version": 1,
    "ruleset": RULESET,
    "pairs": args.pairs,
    "seed": args.seed,
    "batch_size": args.batch_size,
    "history_length": args.history_length,
    "checkpoint_sampling": "categorical",
    "inference_backends": sorted({device.split(":")[0] for device in args.devices}),
    "deployment": "paired_shared_setups",
    "shared_setup": str(args.setup),
    "shared_setup_sha256": file_hash(args.setup),
    "judge_fingerprint": judge_fingerprint(),
    "promotion": {
      "strict_score_threshold": float(SCORE_THRESHOLD),
      "consecutive_snapshots": STABLE_SNAPSHOTS,
    },
  }
  path = args.report_dir / "protocol.json"
  if not path.exists():
    write_json(path, protocol)
  else:
    previous = _read(path)
    legacy = dict(
      protocol,
      promotion={"strict_win_rate_threshold": 0.9, "consecutive_snapshots": STABLE_SNAPSHOTS},
    )
    recorded = previous.get("judge_fingerprint")
    if recorded is not None and recorded != protocol["judge_fingerprint"]:
      raise ValueError(
        f"{path} was written by a judge whose fingerprint is {recorded}, and this one is "
        f"{protocol['judge_fingerprint']}: the rules differ, so the scores in this panel are "
        "not comparable with the ones it would get now. Point the evaluation at a new panel."
      )
    if recorded is None:
      # 指纹是后加的，先前写下的面板里没有。首次见到就按当前裁判补上：这些报告
      # 本来就是用它打出来的。但“本来就是用它打出来的”只在裁判没换时成立，所以
      # 先问手工维护的 revision.json——换代时在那里记下旧指纹，就能拦住这一次补写。
      revision = args.report_dir / "revision.json"
      if revision.is_file():
        declared = _read(revision).get("judge_fingerprint")
        if declared is not None and declared != protocol["judge_fingerprint"]:
          raise ValueError(
            f"{revision} declares judge fingerprint {declared}, and this one is "
            f"{protocol['judge_fingerprint']}: the rules differ, so these reports are not "
            "comparable with the ones this judge would produce. Point it at a new panel."
          )
      previous = dict(previous, judge_fingerprint=protocol["judge_fingerprint"])
      legacy = dict(legacy, judge_fingerprint=protocol["judge_fingerprint"])
      print(f"{_now()} adopting judge fingerprint {protocol['judge_fingerprint']}", flush=True)
      write_json(path, dict(previous))
    if previous == legacy:
      write_json(path, protocol)
    elif previous != protocol:
      raise ValueError(f"the requested evaluation protocol differs from {path}")
  return protocol


def _run(args):
  protocol = _validate_protocol(args)
  reports = sorted(
    (_read(path)[0] for path in args.report_dir.glob("checkpoint_*.json")),
    key=lambda row: row["candidate_update"],
  )
  opponent, opponent_update, opponent_hash = _freeze_opponent(
    reports, args.run_dir, args.report_dir
  )
  pending = args.report_dir / "pending.json"
  if pending.is_file():
    manifest = _read(pending)
    path = args.report_dir / Path(manifest["candidate"]).with_suffix(".json").name
    if path.is_file():
      pending.unlink()
  if pending.is_file():
    checkpoint = args.run_dir / manifest["candidate"]
    if file_hash(checkpoint) != manifest["candidate_sha256"]:
      raise ValueError(f"pending checkpoint changed: {checkpoint}")
    # 切换前已开始的强启发评测仍按原对手打完，已有分片才能继续使用。
    if manifest["opponent"] != STRONG and (
      opponent != manifest["opponent"] or opponent_hash != manifest["opponent_sha256"]
    ):
      raise ValueError("pending evaluation does not match the frozen opponent")
  else:
    snapshots = pending_snapshots(args.run_dir, reports, args.drain, args.backfill)
    if not snapshots:
      # 排空时这条路也走“已经全部评完”，别报成“一个都还没有”。
      done = reports[-1]["candidate_update"] if reports else None
      print(
        f"{_now()} no numbered checkpoint yet"
        if done is None
        else f"{_now()} every numbered checkpoint past {args.backfill} has a report"
        if args.backfill is not None
        else f"{_now()} no numbered checkpoint past {done}",
        flush=True,
      )
      return
    checkpoint = snapshots[0]
    update = _snapshot_update(checkpoint)
    # 补密要的就是往回填，这条前向守卫会把它想评的全部挡掉。
    if args.backfill is None and reports and update <= reports[-1]["candidate_update"]:
      print(f"{_now()} no new numbered checkpoint", flush=True)
      return
    digest = file_hash(checkpoint)
    if digest == opponent_hash:
      print(f"{_now()} skipping candidate identical to the frozen opponent", flush=True)
      return
    manifest = {
      "candidate": checkpoint.name,
      "candidate_update": update,
      "candidate_sha256": digest,
      "opponent": opponent,
      "opponent_update": opponent_update,
      "opponent_sha256": opponent_hash,
      "evaluation_started_at": _now(),
    }
    write_json(pending, manifest)
  print(f"{_now()} evaluating {checkpoint.name} against {opponent}", flush=True)
  seed_children = np.random.SeedSequence(args.seed).spawn(5)
  setup_rng = np.random.default_rng(seed_children[4])
  interval_rng = np.random.default_rng(seed_children[3])
  setup = load_setup_policy(args.setup)
  layouts = _sample_layouts(setup, args.pairs * SEATS, setup_rng)
  if file_hash(args.setup) != protocol["shared_setup_sha256"]:
    raise ValueError(f"the shared setup changed while being read: {args.setup}")
  layouts = layouts.reshape(args.pairs, SEATS, LAYOUT_SIZE)
  shard_dir = args.report_dir / ".shards" / checkpoint.stem
  shards = _play_shards(args, checkpoint, manifest, shard_dir, layouts)
  report = dict(protocol, **manifest, **_summarize(shards, args, interval_rng))
  report["strong_score_streak"] = list(_strong_score_streaks([*reports, report]))[-1]
  completed = datetime.now(SHANGHAI)
  report["evaluation_completed_at"] = completed.isoformat(timespec="seconds")
  report["wall_seconds"] = (
    completed - datetime.fromisoformat(manifest["evaluation_started_at"])
  ).total_seconds()
  write_json(args.report_dir / f"{checkpoint.stem}.json", [report])
  _freeze_opponent([*reports, report], args.run_dir, args.report_dir)
  pending.unlink()
  print(json.dumps(report, allow_nan=False), flush=True)
  return True


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--report-dir", type=Path, required=True)
  parser.add_argument("--setup", type=Path, required=True)
  parser.add_argument("--pairs", type=int, default=256)
  parser.add_argument("--batch-size", type=int, default=4)
  parser.add_argument("--seed", type=int, default=2026111399)
  parser.add_argument("--history-length", type=int, default=64)
  parser.add_argument("--workers", type=int, default=1)
  parser.add_argument("--devices", nargs="+", default=["cpu"])
  parser.add_argument("--drain", action="store_true")
  parser.add_argument(
    "--backfill",
    type=int,
    metavar="UPDATE",
    help="从这一代起，评掉收件箱里所有还没有报告的检查点，代数比最后一份报告小的也评",
  )
  args = parser.parse_args(argv)
  if args.backfill is not None and args.backfill < 0:
    parser.error("backfill must start at a nonnegative update")
  if min(args.pairs, args.batch_size, args.history_length, args.workers) < 1 or args.seed < 0:
    parser.error(
      "pairs, batch-size, history-length and workers must be positive. seed must be nonnegative"
    )
  args.report_dir = args.report_dir.resolve()
  args.run_dir = args.run_dir.resolve()
  args.setup = args.setup.resolve()
  args.report_dir.mkdir(parents=True, exist_ok=True)
  with (args.report_dir / ".lock").open("a") as lock:
    try:
      if os.name == "nt":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
      else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
      if error.errno not in (errno.EAGAIN, errno.EACCES):
        raise
      print(f"{_now()} evaluation already running", flush=True)
      return
    while _run(args) and (args.drain or args.backfill is not None):
      pass


if __name__ == "__main__":
  main()
