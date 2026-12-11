"""验证四暗自回归信念：网络解码、输入视角、相容世界采样和训练入口。"""

import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from junqi import INVENTORY, KINDS, LAYOUT_SIZE, SEATS, judge, search
from junqi.agent import inference_autocast, load_belief_model, pad_legal, tensor_observation
from junqi.arena import play_game
from junqi.belief_train import collect_four_dark, main, score_four_dark
from junqi.heuristics import HeuristicPolicy
from junqi.networks import BELIEF_BATTLE_CODES, BELIEF_PIECES, AtaraxosBeliefNet

SMALL = dict(width=32, history_length=8, depth=1, decoder_depth=2, heads=2)


class UniformPolicy:
  name = "uniform"
  history_length = 8

  def predict(self, observation, ids, offsets):
    padded = pad_legal(ids, offsets)
    logits = np.where(padded >= 0, 0.0, -np.inf).astype(np.float32)
    return padded, logits, np.zeros((len(padded), 3), dtype=np.float32)

  def __call__(self, observation, ids, offsets, rng):
    return np.array([rng.choice(ids[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])


def small_model(seed=0):
  torch.manual_seed(seed)
  return AtaraxosBeliefNet(**SMALL).eval()


def random_positions(seeds, rate, direction=1):
  rng = np.random.default_rng(11)
  for seed in seeds:
    game = judge.game_from_layouts(
      judge.random_layouts(seed), first=seed % SEATS, allow_pass=bool(seed % 2), direction=direction
    )
    while not game.done:
      if rng.random() < rate:
        yield game, rng
      game.step(int(rng.choice(game.legal_actions())))


def test_cached_decoding_matches_the_teacher_forced_pass():
  model = small_model()
  game, _ = next(random_positions([2], 0.05))
  state = search.information_state(game, model.history_length)
  observation = tensor_observation({k: v[None] for k, v in state.observation.items()}, "cpu")
  pieces = {
    key: torch.as_tensor(value[None].astype(np.int64))
    for key, value in search.belief_inputs(state, search.build_constraints(state)).items()
  }
  kinds = torch.randint(0, KINDS, (1, BELIEF_PIECES))
  expected = model(observation, pieces, kinds)

  memory, tokens = model.encode(observation, pieces)
  caches = [None] * len(model.blocks)
  previous = torch.full((1,), KINDS)
  for index in range(BELIEF_PIECES):
    logits = model.next_logits(memory, tokens, previous, index, caches)
    assert torch.allclose(logits, expected[:, index], atol=1e-5), index
    previous = kinds[:, index]
  # 后面的棋种不影响前面的评分。
  changed = kinds.clone()
  changed[0, 40:] = (changed[0, 40:] + 1) % KINDS
  assert torch.allclose(model(observation, pieces, changed)[:, :41], expected[:, :41], atol=1e-5)


def test_piece_inputs_follow_the_model_view_in_both_turn_directions():
  checked = 0
  for direction in (1, -1):
    for game, _ in random_positions(range(3), 0.03, direction):
      state = search.information_state(game, 8)
      constraints = search.build_constraints(state)
      order, index = search.belief_frame(state.seat, direction)
      inputs = search.belief_inputs(state, constraints)
      assert sorted(index) == list(range(SEATS * LAYOUT_SIZE))
      assert np.array_equal(index[order], np.arange(BELIEF_PIECES))
      assert not np.any(order // LAYOUT_SIZE == state.seat)

      # 解码顺序每 25 枚是模型视角下的一席，活子所在格的归属与之相符。
      relative = np.arange(BELIEF_PIECES) // LAYOUT_SIZE + 1
      live = inputs["cells"] >= 0
      owners = state.observation["cells"][inputs["cells"][live], 1]
      assert np.array_equal(owners, relative[live])
      support = state.observation["piece_support"][inputs["cells"][live]]
      assert not np.any(inputs["domains"][live] & ~support)

      truth = np.asarray(judge.record(game)["layouts"]).reshape(-1)[order]
      assert all(inputs["domains"][i] >> int(kind) & 1 for i, kind in enumerate(truth))
      assert inputs["battles"].min() >= 0 and inputs["battles"].max() <= BELIEF_BATTLE_CODES
      fought = (inputs["battles"] < BELIEF_BATTLE_CODES).sum()
      hidden = sum(
        (a // LAYOUT_SIZE != state.seat) + (b // LAYOUT_SIZE != state.seat)
        for a, b, _ in constraints.battles
      )
      assert fought <= hidden
      checked += 1
  assert checked > 20


def test_information_states_match_the_single_state_replay():
  game, _ = next(random_positions([5], 0.01))
  record = judge.record(game)
  seat = int(game.turn)
  states = list(search.information_states(record, seat, 8))
  final = search.information_state(game, 8)
  for name in ("actions", "events", "supports", "owners", "model_actions", "step_actions"):
    assert np.array_equal(getattr(states[-1], name), getattr(final, name)), name
  assert [len(state.actions) for state in states] == sorted({len(s.actions) for s in states})
  earlier = states[len(states) // 2]
  replayed = judge.replay(**{**record, "actions": record["actions"][: len(earlier.actions)]})
  expected = search.information_state(replayed, 8)
  assert np.array_equal(earlier.supports, expected.supports)
  assert all(
    np.array_equal(earlier.observation[k], expected.observation[k]) for k in expected.observation
  )


def test_belief_sampler_returns_worlds_the_seat_cannot_distinguish():
  sampler = search.BeliefSampler(small_model())
  accepted = positions = 0
  for direction in (1, -1):
    for game, rng in random_positions(range(4), 0.03, direction):
      state = search.information_state(game, 8)
      truth = np.asarray(judge.record(game)["layouts"])
      sample = sampler(state, 4, rng)
      assert sample.attempts == len(sample.games) + sample.unsolved + sample.rejected
      assert sample.fallback <= len(sample.games)
      for world in sample.games:
        layouts = np.asarray(judge.record(world)["layouts"])
        assert np.array_equal(layouts[state.seat], truth[state.seat])
        for layout in layouts:
          assert np.array_equal(np.bincount(layout, minlength=KINDS), INVENTORY)
        view = judge.observe_for(world, state.seat, history_limit=32)
        expected = judge.observe_for(game, state.seat, history_limit=32)
        assert all(np.array_equal(view[key], expected[key]) for key in expected)
      accepted += len(sample.games)
      positions += 1
  # 随机初始化的网络也应在绝大多数局面凑满世界，凑不满时有规则采样兜底。
  assert accepted >= 0.95 * 4 * positions


@pytest.mark.parametrize(("network_attempts", "expected_fallback"), [(8, 0), (1, 2)])
def test_belief_sampler_counts_learned_and_rule_worlds_separately(
  network_attempts, expected_fallback
):
  game = judge.game_from_layouts(judge.random_layouts(9))
  state = search.information_state(game, 8)
  sampler = search.BeliefSampler(small_model())

  # 同一开局允许多组阵型。只给一次解码机会时，其余两个世界必须由规则补齐。
  with (
    patch.object(search, "build_constraints", wraps=search.build_constraints) as build,
    patch.object(search, "_initial_assignment", wraps=search._initial_assignment) as initialize,
  ):
    sample = sampler(state, 3, np.random.default_rng(5), max_attempts=network_attempts)
  build.assert_called_once_with(state)
  initialize.assert_called_once()
  assert len(sample.games) == 3
  assert sample.fallback == expected_fallback
  assert sample.attempts == len(sample.games) + sample.rejected + sample.unsolved
  for world in sample.games:
    actual = judge.observe_for(world, state.seat, history_limit=judge.MAX_HISTORY)
    for key, expected in state.final.items():
      np.testing.assert_array_equal(actual[key], expected)


def test_inference_precision_is_validated_before_any_forward_pass():
  with pytest.raises(ValueError, match="precision"):
    search.BeliefSampler(small_model(), precision="fp16")
  with pytest.raises(ValueError, match="bf16"):
    search.BeliefSampler(small_model(), "cpu", precision="bf16")


def test_bf16_checks_and_enters_the_selected_cuda_device(monkeypatch):
  # 模拟 0 号卡不支持 BF16、1 号卡支持，避免测试依赖异构双卡机器。
  current = 0
  checked = []

  @contextlib.contextmanager
  def select_device(device):
    nonlocal current
    previous, current = current, torch.device(device).index
    try:
      yield
    finally:
      current = previous

  def supported(*, including_emulation):
    assert not including_emulation
    checked.append(current)
    return current == 1

  def autocast(device_type, *, dtype, enabled):
    assert current == 1 and device_type == "cuda" and dtype == torch.bfloat16 and enabled
    return contextlib.nullcontext()

  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  monkeypatch.setattr(torch.cuda, "device", select_device)
  monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
  monkeypatch.setattr(torch, "autocast", autocast)
  sampler = search.BeliefSampler(small_model(), "cuda:1", precision="bf16")
  assert current == 0
  for _ in range(2):
    with inference_autocast(sampler.device, sampler.precision):
      assert current == 1
    assert current == 0
  with pytest.raises(ValueError, match="bf16"):
    search.BeliefSampler(small_model(), "cuda:0", precision="bf16")
  assert checked == [1, 0]


def test_collected_labels_agree_with_masks_and_the_entry_trains_a_loadable_model(tmp_path):
  model = small_model()
  data = collect_four_dark(
    HeuristicPolicy("random"), None, 8, games=3, sample_every=4, seed=3, allow_pass=False
  )
  assert data["labels"].shape[1] == BELIEF_PIECES
  for block in data["labels"].reshape(len(data["labels"]), SEATS - 1, LAYOUT_SIZE):
    for layout in block:
      assert np.array_equal(np.bincount(layout, minlength=KINDS), INVENTORY)
  loss, baseline, accuracy, count = score_four_dark(
    model, data, np.arange(len(data["labels"])), "cpu"
  )
  assert torch.isfinite(loss) and torch.isfinite(baseline) and count > 0 and 0 <= accuracy <= 1

  path = Path(tmp_path) / "belief.pt"
  output = io.StringIO()
  options = ["--width", "32", "--depth", "1", "--decoder-depth", "1", "--heads", "2"]
  with contextlib.redirect_stdout(output):
    main(
      ["--checkpoint", "random", "--output", str(path), "--games", "4", "--validation-games", "2"]
      + ["--history", "8", "--batch-size", "16", "--rounds", "2", *options]
    )
  reports = [json.loads(line) for line in output.getvalue().splitlines()]
  assert [report["round"] for report in reports] == [1, 2]
  assert all(np.isfinite(report["nll"]) and report["ambiguous_labels"] > 0 for report in reports)
  loaded, checkpoint = load_belief_model(path)
  assert checkpoint["config"]["decoder_depth"] == 1 and not loaded.training

  resumed = Path(tmp_path) / "resumed.pt"
  with contextlib.redirect_stdout(io.StringIO()):
    main(
      ["--checkpoint", "random", "--output", str(resumed), "--initial", str(path)]
      + ["--games", "2", "--validation-games", "2", "--batch-size", "16"]
    )
  assert load_belief_model(resumed)[1]["config"] == checkpoint["config"]

  policy = search.SearchPolicy(
    UniformPolicy(),
    rollouts=8,
    depth=3,
    worlds=2,
    max_candidates=4,
    prior_floor=0.0,
    belief=search.BeliefSampler.load(path),
  )
  winner, _ = play_game(policy, UniformPolicy(), layout_seed=5, move_seed=6, allow_pass=True)
  summary = policy.summary()
  assert winner in (-1, 0, 1) and summary["searched"] > 0 and summary["no_world"] == 0


def test_the_best_output_keeps_the_round_with_the_lowest_validation_nll(tmp_path):
  """`--best-output` 只在验证 NLL 创新低时写盘，所以它留的是过拟合之前那一份。

  `--output` 那份是最新一轮，训久了会比它差；两者分开，才能放心让训练多跑几轮确认
  已经过了最低点，而不必掐着秒表停。
  """
  latest = Path(tmp_path) / "latest.pt"
  best = Path(tmp_path) / "best.pt"
  output = io.StringIO()
  with contextlib.redirect_stdout(output):
    main(
      ["--checkpoint", "random", "--output", str(latest), "--best-output", str(best)]
      + ["--games", "4", "--validation-games", "2", "--history", "8", "--batch-size", "16"]
      + ["--rounds", "4", "--width", "32", "--depth", "1", "--decoder-depth", "1"]
      + ["--heads", "2"]
    )
  reports = [json.loads(line) for line in output.getvalue().splitlines()]
  assert [report["round"] for report in reports] == [1, 2, 3, 4]
  # 第一轮一定创新低（此前没有基准），之后只有更低才写。
  assert reports[0]["saved_best"]
  improving = [report for report in reports if report["saved_best"]]
  assert [report["nll"] for report in improving] == sorted(
    (report["nll"] for report in improving), reverse=True
  )
  lowest = min(reports, key=lambda report: report["nll"])
  assert improving[-1]["round"] == lowest["round"]
  assert load_belief_model(best)[1]["validation"]["round"] == lowest["round"]
  assert load_belief_model(latest)[1]["validation"]["round"] == 4


def test_the_best_output_remembers_the_bar_across_a_restart(tmp_path):
  """重启不能把门槛清零：读回已有的 best，拿它的 NLL 当起点。

  否则每次重启第一轮都会「创新低」，把更好的那一份覆盖掉。
  """
  best = Path(tmp_path) / "best.pt"
  options = ["--games", "4", "--validation-games", "2", "--history", "8", "--batch-size", "16"]
  shape = ["--width", "32", "--depth", "1", "--decoder-depth", "1", "--heads", "2"]
  with contextlib.redirect_stdout(io.StringIO()):
    main(
      ["--checkpoint", "random", "--output", str(Path(tmp_path) / "a.pt")]
      + ["--best-output", str(best), "--rounds", "2", *options, *shape]
    )
  bar = load_belief_model(best)[1]["validation"]["nll"]

  output = io.StringIO()
  with contextlib.redirect_stdout(output):
    main(
      ["--checkpoint", "random", "--output", str(Path(tmp_path) / "b.pt")]
      + ["--best-output", str(best), "--rounds", "2", "--seed", "99", *options, *shape]
    )
  reports = [json.loads(line) for line in output.getvalue().splitlines()]
  for report in reports:
    assert report["saved_best"] == (report["nll"] < bar)
  assert load_belief_model(best)[1]["validation"]["nll"] <= bar


def test_the_learning_rate_halves_on_schedule_and_stops_at_the_floor(tmp_path):
  output = io.StringIO()
  with contextlib.redirect_stdout(output):
    main(
      ["--checkpoint", "random", "--output", str(Path(tmp_path) / "lr.pt")]
      + ["--games", "2", "--validation-games", "2", "--history", "8", "--batch-size", "16"]
      + ["--rounds", "3", "--lr", "0.004", "--lr-half-life", "1", "--min-lr", "0.002"]
      + ["--width", "32", "--depth", "1", "--decoder-depth", "1", "--heads", "2"]
    )
  rates = [json.loads(line)["lr"] for line in output.getvalue().splitlines()]
  # 半衰期 1 轮：0.004 → 0.002 → 撞上地板，不再往下。
  assert rates == [0.004, 0.002, 0.002]
