import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from junqi import CELLS, RULESET, SEATS, checkpoint, judge, move_train
from junqi.agent import four_dark_policy_inputs, make_move_network, subset_legal
from junqi.move_train import (
  Config,
  ataraxos_returns,
  resolved_config,
  run,
  source_uniform_log_prior,
  team_targets,
)


class TrainingTests(unittest.TestCase):
  def test_fresh_and_resumed_direction_defaults(self):
    command = ["--output-dir", "unused"]
    legacy = {
      "config": {},
      "model_config": {"width": Config.width, "history_length": Config.history_limit},
    }
    default = move_train.parse_args(command)
    self.assertEqual(resolved_config(default, None).direction, -1)
    self.assertEqual(resolved_config(default, None, warm=legacy).direction, -1)
    self.assertEqual(resolved_config(default, legacy).direction, 1)
    clockwise = move_train.parse_args([*command, "--direction", "1"])
    self.assertEqual(resolved_config(clockwise, None).direction, 1)
    self.assertEqual(resolved_config(clockwise, legacy).direction, 1)
    saved = {**legacy, "config": {"direction": -1}}
    self.assertEqual(resolved_config(default, saved).direction, -1)
    with self.assertRaisesRegex(ValueError, "resume would change direction"):
      resolved_config(clockwise, saved)
    switch = move_train.parse_args([*command, "--retune-batches", "--direction", "-1"])
    self.assertEqual(resolved_config(switch, legacy).direction, -1)

  def test_cpu_ccw_rollout_matches_games_on_original_openings(self):
    from types import SimpleNamespace

    layouts = np.stack([judge.random_layouts(20 + seat) for seat in range(SEATS)])
    originals = layouts.copy()
    games = [
      judge.game_from_layouts(layout, first=i, direction=-1) for i, layout in enumerate(layouts)
    ]
    decisions = []

    def teacher(obs, ids, offsets, rng):
      selected = []
      active = [(i, game) for i, game in enumerate(games) if not game.done]
      for row, (index, game) in enumerate(active):
        expected, model_actions, original_actions = four_dark_policy_inputs(game, 4)
        for field, values in expected.items():
          np.testing.assert_array_equal(obs[field][row], values)
        np.testing.assert_array_equal(ids[offsets[row] : offsets[row + 1]], model_actions)
        choice = int(rng.integers(len(model_actions)))
        selected.append(model_actions[choice])
        decisions.append((index, game.turn))
        game.step(int(original_actions[choice]), canonical=True)
      return np.asarray(selected, dtype=np.int32)

    rollout, _ = move_train.collect(
      torch.nn.Identity(),
      Config(envs=SEATS, history_limit=4, greedy_fraction=0),
      np.random.default_rng(73),
      torch.device("cpu"),
      imitation=True,
      setup=SimpleNamespace(sample_layouts=lambda rng, count: layouts),
      teacher=teacher,
    )
    self.assertTrue(all(game.done for game in games))
    environment, seat = np.asarray(decisions).T
    expected = team_targets(np.array([game.winner for game in games]), environment, seat)
    np.testing.assert_array_equal(rollout.targets, expected)
    np.testing.assert_array_equal(layouts, originals)

  def test_cuda_collection_uploads_ccw_equivalent_openings(self):
    from types import SimpleNamespace

    layouts = np.stack([judge.random_layouts(50 + seat) for seat in range(SEATS)])
    originals = layouts.copy()

    class ReachedCudaJudge(Exception):
      pass

    def check_openings(uploaded, first, **options):
      np.testing.assert_array_equal(first, np.arange(SEATS))
      for seat, layout in enumerate(uploaded):
        ccw = judge.game_from_layouts(originals[seat], first=seat, direction=-1)
        cw = judge.game_from_layouts(layout, first=seat)
        expected, expected_actions, _ = four_dark_policy_inputs(ccw, 4)
        for key, value in cw.observe(history_limit=4, canonical=True).items():
          np.testing.assert_array_equal(value, expected[key])
        np.testing.assert_array_equal(cw.legal_actions(canonical=True), expected_actions)
      raise ReachedCudaJudge

    config = Config(
      envs=SEATS,
      architecture="ataraxos",
      greedy_fraction=0,
      quiet_draw_penalty=0.5,
      quiet_draw_penalty_basis="remaining-pieces",
    )
    with patch.object(move_train, "CudaBatch", side_effect=check_openings):
      with self.assertRaises(ReachedCudaJudge):
        move_train.collect_gpu(
          torch.nn.Identity(),
          config,
          np.random.default_rng(7),
          "cuda",
          None,
          SimpleNamespace(sample_layouts=lambda rng, count: layouts),
        )
    np.testing.assert_array_equal(layouts, originals)

  def test_ataraxos_fresh_history_default_and_explicit_limit(self):
    command = ["move_train", "--output-dir", "unused", "--architecture", "ataraxos"]
    for overrides, expected in (([], 64), (["--history-limit", "128"], 128)):
      with patch.object(sys, "argv", command + overrides):
        config = resolved_config(move_train.parse_args(), saved=None)
      self.assertEqual(config.history_limit, expected)
      self.assertTrue(config.use_capture_counts)
    with patch.object(sys, "argv", command + ["--no-capture-counts"]):
      self.assertFalse(resolved_config(move_train.parse_args(), saved=None).use_capture_counts)

  def test_teacher_keeps_inventory_while_learner_stores_only_model_inputs(self):
    def teacher(obs, ids, offsets, rng):
      self.assertEqual(obs["remaining_inventory"].shape, (1, 4, 12))
      self.assertIn("capture_counts", obs)
      return ids[offsets[:-1]]

    for use_counts in (False, True):
      with self.subTest(use_counts=use_counts):
        config = Config(
          envs=1, architecture="ataraxos", greedy_fraction=0, use_capture_counts=use_counts
        )
        rollout, _ = move_train.collect(
          torch.nn.Identity(),
          config,
          np.random.default_rng(73),
          "cpu",
          imitation=True,
          teacher=teacher,
        )
        self.assertGreater(len(rollout), 0)
        self.assertNotIn("remaining_inventory", rollout.obs)
        self.assertEqual("capture_counts" in rollout.obs, use_counts)

  def test_team_targets_are_from_acting_seat_even_if_eliminated(self):
    # Seat 2 could already be eliminated by game 0's final move. Its earlier
    # decisions have the same target as seat 0's, since their team won.
    winners = np.array([0, 1, -1])
    env = np.array([0, 0, 0, 1, 1, 2])
    seats = np.array([0, 1, 2, 3, 2, 1])
    np.testing.assert_array_equal(team_targets(winners, env, seats), [1, -1, 1, 1, -1, 0])

  def test_subset_legal_reorders_rows_without_shifting_local_action_indices(self):
    ids = np.arange(5, dtype=np.int32)
    packed, offsets = subset_legal(ids, np.array([0, 2, 2, 5]), np.array([2, 1, 0, 2]))
    np.testing.assert_array_equal(packed, [2, 3, 4, 0, 1, 2, 3, 4])
    np.testing.assert_array_equal(offsets, [0, 3, 3, 5, 8])

  def test_damping_prior_gives_each_movable_piece_equal_mass(self):
    actions = torch.tensor([[1, 2, CELLS + 2, -1]])
    prior = source_uniform_log_prior(actions, torch.float32).exp()
    torch.testing.assert_close(prior[0, :3], torch.tensor([0.25, 0.25, 0.50]))

  def test_ataraxos_returns_follow_the_next_decision_of_the_same_seat(self):
    from types import SimpleNamespace

    rollout = SimpleNamespace(
      targets=np.array([1, -1, 1, 1], dtype=np.float32),
      trajectories=np.array([0, 1, 2, 0]),
      outcome_probs=np.array(
        [[0.2, 0.6, 0.2], [0.4, 0.2, 0.4], [0.3, 0.4, 0.3], [0.1, 0.4, 0.5]],
        dtype=np.float32,
      ),
    )
    advantage, value = ataraxos_returns(rollout)
    np.testing.assert_allclose(advantage, [0.7, -1, 1, 0.6], atol=1e-6)
    np.testing.assert_allclose(
      value, [[0.02, 0.08, 0.9], [1, 0, 0], [0, 0, 1], [0, 0, 1]], atol=1e-6
    )

  def test_simultaneous_elimination_at_quiet_limit_has_no_training_penalty(self):
    state = np.zeros((3, 12), dtype=np.int32)
    state[:, 3:6] = [70, 1, -1]
    state[0, 6:10] = 1
    state[2, 4] = 0
    np.testing.assert_array_equal(move_train._quiet_draw_mask(state), [True, False, False])

  def test_quiet_draw_returns_penalize_both_teams_without_changing_draw_label(self):
    from types import SimpleNamespace

    rollout = SimpleNamespace(
      targets=np.zeros(4, dtype=np.float32),
      trajectories=np.array([0, 1, 4, 0]),
      frame_lengths=[1, 2, 1],
      outcome_probs=np.tile(np.array([0.2, 0.6, 0.2], dtype=np.float32), (4, 1)),
      quiet_draw_prediction=np.array([0.1, 0.3, 0.0, 0.2], dtype=np.float32),
      quiet_draw_fraction=np.array([0.8, 0.8, 0.0, 0.8], dtype=np.float32),
    )
    advantage, value, quiet = ataraxos_returns(rollout, 0.5)
    np.testing.assert_allclose(advantage, [-0.2, -0.25, 0, -0.3], atol=1e-6)
    np.testing.assert_allclose(
      value, [[0.04, 0.92, 0.04], [0, 1, 0], [0, 1, 0], [0, 1, 0]], atol=1e-6
    )
    np.testing.assert_allclose(quiet, [0.68, 0.8, 0, 0.8], atol=1e-6)

  def test_quiet_draw_training_checkpoint_can_resume_and_load_as_policy(self):
    from argparse import Namespace

    from junqi.agent import make_policy

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=1,
        max_seconds=None,
        checkpoint_every=1,
        snapshot_weights_only=True,
        device="cpu",
        threads=1,
        envs=2,
        architecture="ataraxos",
        width=8,
        history_limit=4,
        transformer_depth=1,
        transformer_heads=2,
        greedy_fraction=0.0,
        quiet_draw_penalty=0.5,
        quiet_draw_penalty_basis="remaining-pieces",
        minibatch=128,
        seed=23,
      )
      run(args)
      latest = output / "latest.pt"
      snapshot = output / "checkpoint_0001.pt"
      saved = checkpoint.read_checkpoint(latest)
      weights = checkpoint.read_checkpoint(snapshot)
      self.assertIn("quiet_draw_value", saved)
      self.assertNotIn("quiet_draw_value", weights)
      self.assertFalse(any(key.startswith("quiet_draw_value.") for key in saved["model"]))
      policy = make_policy(snapshot)
      self.assertEqual(policy.history_length, 4)
      self.assertTrue(policy.requires_capture_counts)
      self.assertTrue(saved["model_config"]["use_capture_counts"])
      self.assertTrue(torch.any(weights["model"]["capture_count_projection.weight"] != 0))
      args.resume = latest
      run(args)
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 2)
      args.use_capture_counts = False
      with self.assertRaisesRegex(ValueError, "resume would change use_capture_counts"):
        run(args)
      rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
      for row in rows:
        self.assertEqual(row["games"], 2)
        self.assertEqual(row["samples"], row["plies"])
        self.assertAlmostEqual(
          row["quiet_draw_penalty_sum"], row["quiet_draw_remaining_pieces"] / 200
        )

  def test_legacy_warm_start_only_upgrades_capture_counts_by_explicit_request(self):
    from argparse import Namespace

    model_config = dict(architecture="ataraxos", width=8, history_length=4, depth=1, heads=2)
    network = make_move_network(**model_config)
    legacy_weights = network.state_dict()
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      root = Path(tmp)
      source = root / "legacy.pt"
      checkpoint.atomic_save(
        {
          "version": checkpoint.CHECKPOINT_VERSION,
          "ruleset": RULESET,
          "update": 47,
          "plies": 15000,
          "model_config": model_config,
          "model": legacy_weights,
        },
        source,
      )
      stop = root / "stop"
      stop.touch()
      for requested in (None, True):
        output = root / ("upgraded" if requested else "legacy-warm")
        args = Namespace(
          output_dir=output,
          resume=None,
          warm_start=source,
          use_capture_counts=requested,
          updates=1,
          max_seconds=None,
          stop_file=stop,
          checkpoint_every=1,
          device="cpu",
          threads=1,
        )
        run(args)
        current = checkpoint.read_checkpoint(output / "latest.pt")
        self.assertEqual(current["update"], 0)
        self.assertEqual(current["optimizer"]["state"], {})
        projection = "capture_count_projection.weight"
        if requested:
          self.assertTrue(current["model_config"]["use_capture_counts"])
          self.assertTrue(torch.all(current["model"].pop(projection) == 0))
          with self.assertRaisesRegex(ValueError, "warm-start architecture must match"):
            args.use_capture_counts = False
            resolved_config(args, None, warm=current)
        else:
          self.assertNotIn("use_capture_counts", current["model_config"])
        self.assertEqual(current["model"].keys(), legacy_weights.keys())
        for key, original in legacy_weights.items():
          torch.testing.assert_close(current["model"][key], original, rtol=0, atol=0)

  @unittest.skipUnless(torch.distributed.is_gloo_available(), "requires Gloo")
  def test_distributed_resume_reproduces_two_rank_updates(self):
    def train(output, updates, *extra):
      cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "junqi.move_train",
        "--output-dir",
        str(output),
        "--updates",
        str(updates),
        "--envs",
        "2",
        "--width",
        "8",
        "--history-limit",
        "2",
        "--minibatch",
        "128",
        "--epochs",
        "1",
        "--threads",
        "1",
        "--seed",
        "19",
        "--greedy-fraction",
        "0.5",
        "--damping",
        "0.04",
        "--damping-updates",
        "2",
        "--target-kl",
        "0.1",
        *extra,
      ]
      env = dict(os.environ, OMP_NUM_THREADS="1", USE_LIBUV="0")
      if os.name == "nt":
        # 直接启动两个真实 worker，使用当前 Windows Gloo 提供的 TCP 后端。
        with socket.socket() as listener:
          listener.bind(("127.0.0.1", 0))
          port = listener.getsockname()[1]
        worker_cmd = [sys.executable, *cmd[cmd.index("junqi.move_train") - 1 :]]
        workers = [
          subprocess.Popen(
            worker_cmd,
            env=dict(
              env,
              MASTER_ADDR="127.0.0.1",
              MASTER_PORT=str(port),
              WORLD_SIZE="2",
              RANK=str(rank),
              LOCAL_RANK=str(rank),
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
          )
          for rank in range(2)
        ]
        try:
          for worker in workers:
            stdout, stderr = worker.communicate(timeout=50)
            self.assertEqual(worker.returncode, 0, stdout + stderr)
        finally:
          for worker in workers:
            if worker.poll() is None:
              worker.kill()
              worker.communicate()
        return
      result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=50)
      self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    with TemporaryDirectory() as tmp:
      whole, split = Path(tmp) / "whole", Path(tmp) / "split"
      train(whole, 2, "--profile-rollout-updates", "1", "--profile-rollout-skip", "1")
      train(split, 1)
      train(split, 1, "--resume", str(split / "latest.pt"))
      complete = torch.load(whole / "latest.pt", map_location="cpu", weights_only=True)
      resumed = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      self.assertEqual(resumed["world_size"], 2)
      self.assertEqual(len(resumed["rank_rng"]), 2)
      self.assertEqual(resumed["update"], 2)
      self.assertEqual(resumed["plies"], complete["plies"])
      for key, weight in complete["model"].items():
        torch.testing.assert_close(resumed["model"][key], weight, rtol=0, atol=0)
      for unprofiled, profiled in zip(resumed["rank_rng"], complete["rank_rng"], strict=True):
        self.assertEqual(unprofiled["numpy_rng"], profiled["numpy_rng"])
        torch.testing.assert_close(unprofiled["torch_rng"], profiled["torch_rng"], rtol=0, atol=0)
      rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
      self.assertTrue(all(row["games"] == 4 and row["used_samples"] % 2 == 0 for row in rows))
      self.assertAlmostEqual(rows[0]["damping"], 0.04)
      self.assertAlmostEqual(rows[1]["damping"], 0.02)
      self.assertTrue(all("rollout_profile" not in row for row in rows))
      first, second = [
        json.loads(line) for line in (whole / "metrics.jsonl").read_text().splitlines()
      ]
      self.assertNotIn("rollout_profile", first)
      profile = second["rollout_profile"]
      self.assertEqual(profile["clock"], "cpu_wall")
      ranks = profile["ranks"]
      self.assertEqual([entry["rank"] for entry in ranks], [0, 1])
      self.assertEqual(sum(entry["plies"] for entry in ranks), second["plies"])
      for entry in ranks:
        stages = entry["stage_seconds"]
        self.assertAlmostEqual(sum(stages.values()), entry["collect_seconds"])
        self.assertGreater(stages["learner_forward"], 0)
        self.assertGreater(stages["observe"], 0)
        self.assertEqual(stages["h2d"], 0)
        self.assertEqual(stages["d2h"], 0)
        self.assertGreaterEqual(entry["post_collective_seconds"], 0)
        self.assertEqual(
          sum(int(active) * ticks for active, ticks in entry["ticks_by_active_games"].items()),
          entry["plies"],
        )

  def test_resume_reproduces_uninterrupted_updates(self):
    from argparse import Namespace

    def args(output, updates, resume=None, **overrides):
      return Namespace(
        **({name: None for name in Config.__dataclass_fields__} | overrides),
        output_dir=output,
        resume=resume,
        fork_opponent=None,
        updates=updates,
        max_seconds=None,
        checkpoint_every=1,
        device="cpu",
        threads=1,
      )

    small = dict(
      envs=3,
      width=8,
      history_limit=3,
      seed=17,
      imitation_updates=1,
      teacher="tactical",
      minibatch=128,
      epochs=1,
    )
    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      whole, split = Path(tmp) / "whole", Path(tmp) / "split"
      run(args(whole, 2, **small))
      run(args(split, 1, **small))
      saved = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      with self.assertRaisesRegex(ValueError, "resume would change width"):
        resolved_config(args(split, 1, split / "latest.pt", width=16), saved)
      branch = args(Path(tmp) / "branch", 1, split / "latest.pt")
      branch.fork_opponent = "strategic"
      self.assertEqual(resolved_config(branch, saved).opponent, "strategic")
      with self.assertRaisesRegex(ValueError, "new empty output"):
        branch.output_dir = split
        run(branch)
      run(args(split, 1, split / "latest.pt"))

      complete = torch.load(whole / "latest.pt", map_location="cpu", weights_only=True)
      resumed = torch.load(split / "latest.pt", map_location="cpu", weights_only=True)
      self.assertEqual(resumed["update"], 2)
      self.assertEqual(resumed["plies"], complete["plies"])
      for key, weight in complete["model"].items():
        torch.testing.assert_close(resumed["model"][key], weight, rtol=0, atol=0)
      rows = [json.loads(line) for line in (split / "metrics.jsonl").read_text().splitlines()]
      self.assertEqual([row["stage"] for row in rows], ["imitation", "ppo"])
      self.assertGreater(rows[1]["opponent_games"], 0)
      self.assertLess(rows[1]["samples"], rows[1]["plies"])

  def test_unlimited_stop_commits_latest_and_resume_rolls_back_metrics(self):
    from argparse import Namespace

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      output = Path(tmp)
      stop = output / "stop"
      args = Namespace(
        output_dir=output,
        resume=None,
        updates=0,
        max_seconds=None,
        device="cpu",
        threads=1,
        stop_file=stop,
        checkpoint_every=2,
        latest_every=10,
        envs=1,
        width=8,
        history_limit=1,
        minibatch=128,
        epochs=1,
        damping=0.02,
        damping_end=0.01,
        damping_updates=2,
        snapshot_weights_only=True,
      )

      def request_after_three_updates(*values, **kwargs):
        metrics = real_optimize(*values, **kwargs)
        if values[7] == 3:
          stop.touch()
        return metrics

      real_optimize = move_train.optimize
      with patch.object(move_train, "optimize", side_effect=request_after_three_updates):
        run(args)
      latest = output / "latest.pt"
      snapshot = output / "checkpoint_0002.pt"
      snapshot_bytes = snapshot.read_bytes()
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 3)
      snapshot_state = checkpoint.read_checkpoint(snapshot)
      self.assertEqual(snapshot_state["update"], 2)
      self.assertNotIn("optimizer", snapshot_state)
      self.assertNotIn("rank_rng", snapshot_state)
      self.assertFalse((output / "checkpoint_0003.pt").exists())
      args.resume = snapshot
      with self.assertRaisesRegex(ValueError, "weights-only snapshots"):
        run(args)

      metrics_path = output / "metrics.jsonl"
      with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write('{"update": 4}\n{"update":')
      stop.unlink()
      args.resume = latest
      args.updates = 1
      run(args)
      rows = [json.loads(line) for line in metrics_path.read_text().splitlines()]
      self.assertEqual([row["update"] for row in rows], [1, 2, 3, 4])
      self.assertAlmostEqual(rows[-1]["damping"], 0.01)
      self.assertEqual(checkpoint.read_checkpoint(latest)["update"], 4)
      self.assertEqual(snapshot.read_bytes(), snapshot_bytes)

  def test_budget_stop_commits_only_completed_rng_progress(self):
    from argparse import Namespace

    with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
      root = Path(tmp)
      args = Namespace(
        output_dir=root / "limited",
        resume=None,
        updates=0,
        max_seconds=60,
        device="cpu",
        threads=1,
        checkpoint_every=10,
        latest_every=10,
        envs=1,
        width=8,
        history_limit=1,
        minibatch=128,
        epochs=1,
      )
      real_collect = move_train.collect
      calls = 0

      def expire_during_second_rollout(*values, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
          values[2].random()
          torch.rand(1)
          raise move_train.TimeBudgetReached
        return real_collect(*values, **kwargs)

      with patch.object(move_train, "collect", side_effect=expire_during_second_rollout):
        run(args)
      args.output_dir = root / "single"
      args.updates = 1
      args.max_seconds = None
      run(args)
      limited = checkpoint.read_checkpoint(root / "limited" / "latest.pt")
      single = checkpoint.read_checkpoint(root / "single" / "latest.pt")
      self.assertEqual(limited["update"], 1)
      self.assertEqual(limited["rank_rng"][0]["numpy_rng"], single["rank_rng"][0]["numpy_rng"])
      torch.testing.assert_close(
        limited["rank_rng"][0]["torch_rng"], single["rank_rng"][0]["torch_rng"]
      )


if __name__ == "__main__":
  unittest.main()
