"""四暗策略视角与物理镜像棋局的对照。"""

import json
from pathlib import Path

import numpy as np
import pytest

from junqi import CELLS, PASS_ACTION, PASS_LIMIT, SEATS, Game, Outcome, board, judge, rail_paths
from junqi.agent import analyze_policy, four_dark_policy_inputs, make_move_network, make_policy


def physical_reflection(topology, quarter_turns):
  coordinates = topology["coordinates"]
  cell_at = {tuple(point): index for index, point in enumerate(coordinates)}
  span = coordinates[:, 0].min() + coordinates[:, 0].max()
  reflected = [cell_at[(span - x, y)] for x, y in coordinates]
  return topology["rotations"][quarter_turns, reflected].astype(np.int64)


def map_actions(actions, cells):
  return cells[actions // CELLS] * CELLS + cells[actions % CELLS]


def test_physical_reflections_preserve_four_dark_board():
  topology = board()
  rays = rail_paths()
  for quarter_turns in range(SEATS):
    cells = physical_reflection(topology, quarter_turns)
    np.testing.assert_array_equal(cells[cells], np.arange(CELLS))
    np.testing.assert_array_equal(topology["terrain"][cells], topology["terrain"])
    for name in ("road_edges", "rail_edges"):
      edges = topology[name]
      assert {tuple(sorted(edge)) for edge in cells[edges]} == {
        tuple(sorted(edge)) for edge in edges
      }
    for source, paths in enumerate(rays):
      expected_paths = {tuple(path[path < CELLS]) for path in rays[cells[source]]}
      assert {tuple(cells[path[path < CELLS]]) for path in paths} == expected_paths
    for seat, deployment in enumerate(topology["deployment_cells"]):
      target_seat = (quarter_turns - seat) % SEATS
      assert set(cells[deployment]) == set(topology["deployment_cells"][target_seat])


@pytest.mark.parametrize("standard_rules", (False, True))
def test_policy_inputs_match_a_mirrored_clockwise_replay(standard_rules):
  path = Path(__file__).with_name("fixtures") / "flag-capture-inventory.json"
  record = json.loads(path.read_text(encoding="utf-8"))
  topology = board()
  # 奇数次旋转后的物理镜像还会交换绝对队伍，策略坐标仍始终以本席为 0。
  cells = physical_reflection(topology, 1)
  seats = (1 - np.arange(SEATS)) % SEATS
  deployment = topology["deployment_cells"]
  reflected_layouts = np.empty_like(record["layouts"])
  for seat, layout in enumerate(record["layouts"]):
    target_slots = {cell: index for index, cell in enumerate(deployment[seats[seat]])}
    for square, kind in zip(deployment[seat], layout, strict=True):
      reflected_layouts[seats[seat], target_slots[cells[square]]] = kind

  settings = dict(immediate_no_move_elimination=standard_rules, last_flag_draw=standard_rules)
  clockwise = judge.game_from_layouts(record["layouts"], first=record["first"], **settings)
  counterclockwise = judge.game_from_layouts(
    reflected_layouts, first=int(seats[record["first"]]), direction=-1, **settings
  )

  seen_seats, seen_outcomes = set(), set()
  reveals_flag = eliminates_seat = captures = False
  history_length = 64
  for action in record["actions"]:
    assert counterclockwise.turn == seats[clockwise.turn]
    seen_seats.add(counterclockwise.turn)
    expected_obs = clockwise.observe(history_limit=history_length, canonical=True)
    expected_actions = clockwise.legal_actions(canonical=True)
    direct_obs, direct_actions, direct_original = four_dark_policy_inputs(clockwise, history_length)
    mirrored_obs, mirrored_actions, original_actions = four_dark_policy_inputs(
      counterclockwise, history_length
    )
    assert direct_obs.keys() == mirrored_obs.keys() == expected_obs.keys()
    for name, expected in expected_obs.items():
      assert direct_obs[name].dtype == mirrored_obs[name].dtype == expected.dtype
      np.testing.assert_array_equal(direct_obs[name], expected, err_msg=name)
      np.testing.assert_array_equal(mirrored_obs[name], expected, err_msg=name)
    np.testing.assert_array_equal(direct_actions, expected_actions)
    np.testing.assert_array_equal(direct_original, expected_actions)
    np.testing.assert_array_equal(mirrored_actions, expected_actions)
    np.testing.assert_array_equal(
      np.sort(original_actions), counterclockwise.legal_actions(canonical=True)
    )
    # 从本席原始规范坐标回到绝对棋盘，物理镜像后再以顺时针局的本席为北。
    rotations = topology["rotations"]
    counterpart = rotations[-clockwise.turn, cells[rotations[counterclockwise.turn]]]
    np.testing.assert_array_equal(map_actions(original_actions, counterpart), mirrored_actions)

    clockwise.step(action)
    counterclockwise.step(int(map_actions(action, cells)))
    latest = clockwise.observe(history_limit=1, canonical=True)
    event = latest["history"][0]
    seen_outcomes.add(event[3])
    reveals_flag |= bool((event[4:8] >= 0).any())
    eliminates_seat |= bool(event[8])
    captures |= bool((latest["capture_counts"] > 1).any())

  assert clockwise.done and counterclockwise.done
  assert counterclockwise.winner == 1 - clockwise.winner
  assert seen_seats == set(range(SEATS)) and seen_outcomes == set(Outcome)
  assert reveals_flag and eliminates_seat and captures


def test_counterclockwise_pass_uses_the_same_action_and_rotates_public_history():
  game = judge.game_from_layouts(judge.random_layouts(27), direction=-1, allow_pass=True)
  game.step(PASS_ACTION, canonical=True)
  view, actions, originals = four_dark_policy_inputs(game, 2)
  assert actions[-1] == originals[-1] == PASS_ACTION
  np.testing.assert_array_equal(view["pass_history"], [-1, 3])
  np.testing.assert_array_equal(view["pass_remaining"], [PASS_LIMIT] * 3 + [PASS_LIMIT - 1])
  assert view["history"][-1, :3].tolist() == [3, -1, -1]


@pytest.mark.parametrize("architecture", ("graph", "ataraxos"))
def test_unchanged_move_weights_can_score_and_play_pass(tmp_path, architecture):
  import torch

  config = {"architecture": architecture, "width": 16, "history_length": 2}
  if architecture == "ataraxos":
    config.update(depth=1, heads=2, use_capture_counts=True)
  path = tmp_path / "old.pt"
  net = make_move_network(**config)
  torch.save({"model": net.state_dict(), "model_config": config}, path)
  policy = make_policy(str(path), greedy=True)
  new = Game(27, allow_pass=True)
  new_view, actions, _ = four_dark_policy_inputs(new, 2)
  old_view = {key: value for key, value in new_view.items() if not key.startswith("pass_")}
  moves = actions[actions != PASS_ACTION]
  _, original, original_value = policy.predict(old_view, moves, [0, len(moves)])
  _, with_pass, new_value = policy.predict(new_view, actions, [0, len(actions)])
  np.testing.assert_array_equal(actions, np.append(moves, PASS_ACTION))
  np.testing.assert_array_equal(with_pass[:, :-1], original)
  np.testing.assert_array_equal(new_value, original_value)
  assert np.isfinite(with_pass[0, -1]) and with_pass[0, -1] < original.max()

  forced = np.array([PASS_ACTION], dtype=np.int32)
  for subject in (policy, *(make_policy(name) for name in ("random", "railguard", "strong"))):
    _, probs, _ = analyze_policy(subject, new_view, forced, [0, 1])
    np.testing.assert_array_equal(probs, [1.0])
    batched_view = {field: values[None] for field, values in new_view.items()}
    chosen = subject(batched_view, forced, np.array([0, 1]), np.random.default_rng(1))
    assert int(chosen[0]) == PASS_ACTION


def test_zero_initialized_pass_policy_preserves_logits_and_learns_from_both_inputs():
  import torch
  from torch.nn import functional as F

  from junqi.agent import pad_legal, tensor_observation

  config = dict(architecture="ataraxos", width=16, history_length=4, depth=1, heads=2)
  with torch.random.fork_rng(devices=[]):
    torch.manual_seed(7)
    legacy = make_move_network(**config)
    old_rng = torch.get_rng_state()
    torch.manual_seed(7)
    model = make_move_network(**config, use_pass_policy=True)
    torch.testing.assert_close(torch.get_rng_state(), old_rng, rtol=0, atol=0)

  game = Game(27, allow_pass=True)
  game.step(PASS_ACTION)
  view, actions, _ = four_dark_policy_inputs(game, config["history_length"])
  obs = tensor_observation({name: data[None] for name, data in view.items()}, "cpu")
  ids = torch.from_numpy(pad_legal(actions, np.array([0, len(actions)])))
  baseline = legacy.forward_distribution(obs, ids)
  logits, outcome = model.forward_distribution(obs, ids)
  for actual, expected in zip((logits, outcome), baseline, strict=True):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

  pass_logprob = logits.log_softmax(dim=1)[ids == PASS_ACTION].mean()
  (-pass_logprob + F.cross_entropy(outcome, torch.tensor([2]))).backward()
  for parameter in model.pass_policy.parameters():
    assert torch.isfinite(parameter.grad).all() and torch.count_nonzero(parameter.grad)
  value_grad = model.pass_policy.value_projection.weight.grad
  assert torch.count_nonzero(value_grad[:, :-SEATS])
  assert torch.count_nonzero(value_grad[:, -SEATS:])


def test_pass_policy_sidecar_survives_numbered_checkpoint_without_changing_base(tmp_path):
  from types import SimpleNamespace

  import torch

  from junqi import checkpoint
  from junqi.move_train import Config

  config = Config(
    architecture="ataraxos",
    width=16,
    history_limit=2,
    transformer_depth=1,
    transformer_heads=2,
    use_capture_counts=True,
    allow_pass=True,
  )
  base_config = checkpoint.move_config(config)
  model = make_move_network(**base_config, use_pass_policy=True)
  with torch.no_grad():
    model.pass_policy.score.bias.fill_(2)
    model.pass_policy.value_projection.weight.fill_(0.125)
  latest, snapshot = tmp_path / "latest.pt", tmp_path / "checkpoint_0001.pt"
  workers = SimpleNamespace(rank=0, size=1, device=torch.device("cpu"), gather=lambda x: [x])
  checkpoint.save_progress(
    model,
    torch.optim.Adam(model.parameters()),
    config,
    np.random.default_rng(27),
    workers,
    1,
    10,
    latest,
    snapshot,
    snapshot_weights_only=True,
  )
  full = checkpoint.read_checkpoint(latest)
  saved = checkpoint.read_checkpoint(snapshot)
  assert saved["model_config"] == base_config == full["model_config"]
  assert "use_pass_policy" not in saved["model_config"]
  assert set(saved["pass_policy"]) == {
    "pass_policy.value_projection.weight",
    "pass_policy.score.weight",
    "pass_policy.score.bias",
  }
  assert set(saved["model"]) & set(saved["pass_policy"]) == set()
  assert "optimizer" not in saved and "optimizer" in full
  for name, tensor in saved["pass_policy"].items():
    torch.testing.assert_close(tensor, full["pass_policy"][name], rtol=0, atol=0)

  # 旧 Titan 加载器仍可严格读取原网络配置与权重，只忽略新增的顶层字段。
  legacy = make_move_network(**saved["model_config"])
  legacy.load_state_dict(saved["model"])
  old = tmp_path / "legacy.pt"
  torch.save({key: saved[key] for key in ("model_config", "model")}, old)
  old_policy, new_policy = make_policy(str(old)), make_policy(str(snapshot))
  assert old_policy.model.pass_policy is None and new_policy.model.pass_policy is not None

  game = Game(27)
  view, actions, _ = four_dark_policy_inputs(game, 2)
  offsets = np.array([0, len(actions)])
  for actual, expected in zip(
    new_policy.predict(view, actions, offsets),
    old_policy.predict(view, actions, offsets),
    strict=True,
  ):
    np.testing.assert_array_equal(actual, expected)

  game = Game(27, allow_pass=True)
  game.step(PASS_ACTION)
  view, actions, _ = four_dark_policy_inputs(game, 2)
  long_view, _, _ = four_dark_policy_inputs(game, 4)
  offsets = np.array([0, len(actions)])
  learned = new_policy.predict(view, actions, offsets)
  old_prediction = old_policy.predict(view, actions, offsets)
  assert learned[1][0, -1] > old_prediction[1][0, -1] + 1
  for actual, expected in zip(
    new_policy.predict(long_view, actions, offsets), learned, strict=True
  ):
    np.testing.assert_array_equal(actual, expected)


def test_a_pass_advances_the_ply_but_not_the_quiet_counter():
  """跳过不是走子，不计入连续无碰撞步数。

  旧版引擎在 apply_pass 里对两个计数器都加一，于是静默判和会被跳过推着走。
  这条规则升级改掉了它，而观测里 global[2] 是手数、global[3] 是静默手数——
  两者在旧规则下恰好相等，所以读错下标也看不出来。
  """
  game = judge.game_from_layouts(judge.random_layouts(0), first=0, allow_pass=True)
  before = game.observe(history_limit=16, canonical=True)["global"]
  assert (before[2], before[3]) == (0, 0)
  for ply in range(1, SEATS + 1):
    game.step(PASS_ACTION, canonical=True)
    observed = game.observe(history_limit=16, canonical=True)["global"]
    assert observed[2] == ply, "手数应当每跳过一次就加一"
    assert observed[3] == 0, "跳过不该推进静默手数"
    assert not game.done
