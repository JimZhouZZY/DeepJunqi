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
from junqi.belief_train import (
  FRAME_KEYS,
  OBSERVATION_KEYS,
  REPLAY_READERS,
  SELECTION_METRICS,
  Alex_JEPA,
  ReplaySource,
  _enemy_tokens,
  _merge_frames,
  _PieceSpectrum,
  build_replay_source,
  collect_four_dark,
  collect_replay_frames,
  four_dark_parser,
  load_replay_reader,
  main,
  record_frames,
  replay_paths,
  score_four_dark,
  uncertain_enemies,
)
from junqi.heuristics import HeuristicPolicy
from junqi.networks import BELIEF_BATTLE_CODES, BELIEF_PIECES, AtaraxosBeliefNet, AtaraxosMoveNet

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
  """best 按所选验证集的 NLL 更新，最新一轮另存。"""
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


# ---- 真人复盘混训：取帧与自对弈共用一段，档案格式由调用方指名 ----


def read_replay(path):
  """测试用的读取器：棋谱就是一份 JSON 裁判记录。"""
  return json.loads(Path(path).read_text(encoding="utf-8"))


def write_replays(directory, seeds, plies=60):
  """把裁判下出来的对局写成棋谱文件，返回路径和每局的记录。"""
  paths, records = [], []
  for seed in seeds:
    rng = np.random.default_rng(seed)
    game = judge.game_from_layouts(judge.random_layouts(seed))
    while game.ply < plies and not game.done:
      game.step(int(rng.choice(game.legal_actions())))
    record = judge.record(game)
    path = Path(directory) / f"junqi-{seed}.rec"
    path.write_text(json.dumps(record, default=lambda value: value.tolist()), encoding="utf-8")
    paths.append(path)
    records.append(record)
  return paths, records


def test_labels_are_the_other_seats_true_layouts_in_decode_order(tmp_path):
  paths, records = write_replays(tmp_path, [4])
  seat = int(np.random.default_rng(3).integers(SEATS))
  order, _ = search.belief_frame(seat, records[0].get("direction", 1))
  expected = np.asarray(records[0]["layouts"], dtype=np.uint8).reshape(-1)[order]

  frames = record_frames(read_replay(paths[0]), 8, sample_every=1, rng=np.random.default_rng(3))

  assert frames
  for frame in frames:
    assert np.array_equal(frame["labels"], expected)
    assert "game" not in frame


def test_replay_frames_satisfy_the_candidate_and_inventory_checks(tmp_path):
  paths, _ = write_replays(tmp_path, [4, 5, 6])
  data = collect_replay_frames(read_replay, paths, 8, sample_every=2, seed=[1, 2])

  assert sorted(data) == sorted(FRAME_KEYS)
  assert len({len(data[key]) for key in FRAME_KEYS}) == 1

  # score_four_dark 会在真值与候选集或剩余库存冲突时抛错，跑通就等于逐枚核对过。
  stats = score_four_dark(small_model(), data, np.arange(len(data["labels"])), torch.device("cpu"))
  assert stats is not None
  assert np.isfinite(float(stats[0].detach())) and 0 <= float(stats[2]) <= 1


@pytest.mark.parametrize("direction", [1, -1])
def test_alex_jepa_aligns_enemy_views_without_changing_student_inputs(direction):
  game = judge.game_from_layouts(judge.random_layouts(11), first=3, direction=direction)
  for _ in range(40):
    game.step(int(game.legal_actions()[0]))
  record = judge.record(game)
  plain = record_frames(record, 8, sample_every=1, rng=np.random.default_rng(2))
  frames = record_frames(record, 8, sample_every=1, rng=np.random.default_rng(2), teacher_history=6)
  assert len(plain) == len(frames) > 1
  model = Alex_JEPA(
    small_model(), AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=6), "final"
  )
  for frame, original in zip(frames, plain, strict=True):
    for key in FRAME_KEYS:
      np.testing.assert_array_equal(frame[key], original[key])
    cells = _enemy_tokens(torch.from_numpy(frame["piece_cells"][None]).long())[0]
    owners = torch.from_numpy(frame["teacher_cells"][:, :, 2])
    actual = owners.gather(1, model.rotations.gather(1, cells.clamp_min(0)))
    expected = _enemy_tokens(torch.from_numpy(frame["labels"][None]))[0]
    np.testing.assert_array_equal(actual[cells >= 0], expected[cells >= 0])


def test_jepa_target_selection():
  parser = four_dark_parser()
  argv = ["--checkpoint", "move.pt", "--output", "belief.pt"]
  assert parser.parse_args(argv).alex_jepa is None
  assert parser.parse_args([*argv, "--alex-jepa"]).alex_jepa == "final"
  for target in ("middle", "final", "residual", "interaction"):
    assert parser.parse_args([*argv, "--alex-jepa", target]).alex_jepa == target
  for target in ("residual", "interaction"):
    with pytest.raises(SystemExit):
      parser.parse_args([*argv, f"--{target}"])
  with pytest.raises(SystemExit):
    parser.parse_args([*argv, "--alex-jepa", "unknown"])


@pytest.mark.parametrize("target", ["residual", "interaction"])
def test_jepa_training_saves_only_the_deployable_student(tmp_path, target):
  policy = UniformPolicy()
  policy.model = AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=6)
  path = tmp_path / "student.pt"
  options = [
    "--checkpoint",
    "teacher.pt",
    "--output",
    str(path),
    "--alex-jepa",
    target,
    "--jepa-weight",
    "1",
    "--games",
    "2",
    "--validation-games",
    "2",
    "--batch-size",
    "16",
    "--width",
    "32",
    "--depth",
    "1",
    "--decoder-depth",
    "2",
    "--heads",
    "2",
    "--history",
    "8",
  ]
  with patch("junqi.belief_train.make_policy", return_value=policy):
    main(options)
  student, checkpoint = load_belief_model(path)
  metrics = checkpoint["validation"]
  assert metrics["alex_jepa"] == target and metrics["jepa_weight"] == 1
  assert np.isfinite(metrics["jepa_loss"]) and np.isfinite(metrics["train_nll"])
  assert student.state_dict().keys() == small_model().state_dict().keys()


def test_interaction_subtracts_history_free_residual_without_mutating_views(tmp_path):
  paths, _ = write_replays(tmp_path, [8])
  data = collect_replay_frames(read_replay, paths, 8, sample_every=1, seed=[2], teacher_history=6)
  views = tensor_observation({k: data[f"teacher_{k}"] for k in OBSERVATION_KEYS}, "cpu")
  before = {k: v.clone() for k, v in views.items()}
  empty = dict(views, history=torch.full_like(views["history"], -1))
  cells = _enemy_tokens(torch.from_numpy(data["piece_cells"]).long())
  model = small_model()
  teacher = AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=6)
  residual = Alex_JEPA(model, teacher, "residual")
  interaction = Alex_JEPA(model, teacher, "interaction")

  expected = residual.targets(views, cells) - residual.targets(empty, cells)
  assert expected.abs().sum() > 0
  torch.testing.assert_close(interaction.targets(views, cells), expected)
  for key in views:
    torch.testing.assert_close(views[key], before[key])

  # 无历史时两次差分相同，辅助项应为零，AR 仍然可训练。
  data["teacher_history"].fill(-1)
  loss, _, _, _, auxiliary = score_four_dark(interaction, data, np.arange(3), "cpu")
  assert auxiliary.item() == 0 and loss.item() > 0
  (loss + auxiliary).backward()
  assert all(torch.isfinite(p.grad).all() for p in interaction.predictor.parameters())


@pytest.mark.parametrize("target", ["middle", "final", "residual", "interaction"])
def test_alex_jepa_only_trains_predictor_and_predecoder_features(tmp_path, target):
  paths, _ = write_replays(tmp_path, [3, 6])
  data = collect_replay_frames(read_replay, paths, 8, sample_every=2, seed=[3], teacher_history=6)
  model = small_model()
  teacher = AtaraxosMoveNet(width=16, depth=2, heads=2, history_length=6)
  learner = Alex_JEPA(model, teacher, target)
  rows = np.arange(3)
  ar, _, _, _, loss = score_four_dark(learner, data, rows, "cpu")
  plain = {key: data[key] for key in FRAME_KEYS}
  torch.testing.assert_close(ar, score_four_dark(model, plain, rows, "cpu")[0])
  data["teacher_cells"] = data["teacher_cells"].copy()
  data["teacher_cells"][..., 2] = -1
  changed = score_four_dark(learner, data, rows, "cpu")
  torch.testing.assert_close(ar, changed[0])
  assert torch.isfinite(loss) and not torch.equal(loss, changed[-1])
  loss.backward()
  assert model.encoder.cell_projection.weight.grad.abs().sum() > 0
  assert learner.predictor[0].weight.grad.abs().sum() > 0
  assert model.previous.weight.grad is None and model.head.weight.grad is None
  assert all(p.grad is None for p in learner.teacher.parameters())
  assert len(teacher.layers) == 2


def test_piece_rank_removes_slot_bias_and_skips_allies_dead_and_identified():
  pieces = {k: torch.full((4, BELIEF_PIECES), v) for k, v in (("cells", 1), ("domains", 3))}
  pieces["cells"][:, 0] = -1
  pieces["domains"][:, -1] = 1
  assert uncertain_enemies(pieces).sum() == 4 * 48
  tokens = torch.arange(BELIEF_PIECES).view(1, -1, 1).expand(4, -1, 2).float().clone()
  tokens[:, :, 0] += torch.tensor([1, -1, 1, -1])[:, None]
  tokens[:, [0, 30, -1], 1] += torch.arange(4)[:, None]
  spectrum = _PieceSpectrum(2, "cpu")
  spectrum.add(tokens, pieces)
  assert spectrum.report()["rank_fraction"] == pytest.approx(0.5, abs=0.001)


def test_replay_frames_merge_with_self_play_frames(tmp_path):
  paths, _ = write_replays(tmp_path, [7, 8])
  replay = collect_replay_frames(read_replay, paths, 8, sample_every=2, seed=[3, 4])
  selfplay = collect_four_dark(
    UniformPolicy(), None, 8, games=2, sample_every=4, seed=[5], allow_pass=False
  )

  merged = _merge_frames(selfplay, replay)

  assert len(merged["labels"]) == len(selfplay["labels"]) + len(replay["labels"])
  assert "game" not in merged
  assert score_four_dark(
    small_model(), merged, np.arange(len(merged["labels"])), torch.device("cpu")
  )


def test_merge_refuses_frames_that_lack_the_observation(tmp_path):
  paths, _ = write_replays(tmp_path, [9])
  replay = collect_replay_frames(read_replay, paths, 8, sample_every=2, seed=[6])
  with pytest.raises(ValueError, match="replay frames lack"):
    _merge_frames(replay, {"labels": replay["labels"]})
  with pytest.raises(ValueError, match="teacher_"):
    _merge_frames(dict(replay, teacher_cells=replay["cells"]), replay)


def test_replay_validation_shares_metrics_but_keeps_selection_keys(tmp_path):
  write_replays(tmp_path, [18, 19])
  args = [
    "--checkpoint",
    "random",
    "--output",
    str(tmp_path / "latest.pt"),
    "--best-output",
    str(tmp_path / "best.pt"),
    "--games",
    "2",
    "--validation-games",
    "2",
    "--history",
    "8",
    "--width",
    "32",
    "--depth",
    "1",
    "--decoder-depth",
    "1",
    "--heads",
    "2",
    "--replays",
    str(tmp_path),
    "--replay-reader",
    "test_belief_train:read_replay",
    "--replay-suffix",
    ".rec",
    "--validation-replays",
    str(tmp_path),
    "--probe-rank",
  ]
  main(args)
  report = load_belief_model(tmp_path / "best.pt")[1]["validation"]
  assert report["replay_labels"] > 0 and report["ambiguous_labels"] > 0
  for prefix in ("", "replay_"):
    for key in ("nll", "inventory_nll", "accuracy", "effective_rank"):
      assert np.isfinite(report[prefix + key])
  with patch.dict("os.environ", WORLD_SIZE="3"):
    with pytest.raises(ValueError, match="one game per rank"):
      build_replay_source(four_dark_parser().parse_args(args), read_replay)


def test_training_takes_what_was_asked_and_redraws_with_a_new_seed(tmp_path):
  paths, _ = write_replays(tmp_path, [10, 11, 12, 13])
  source = ReplaySource(read_replay, paths, sample_every=2)

  first = source.training(9, [1], history_length=8)
  again = source.training(9, [1], history_length=8)
  other = source.training(9, [2], history_length=8)

  assert len(first["labels"]) == 9
  assert np.array_equal(first["labels"], again["labels"])
  assert not np.array_equal(first["labels"], other["labels"])


def test_validation_is_split_across_ranks_and_held_fixed(tmp_path):
  paths, _ = write_replays(tmp_path, [14, 15, 16, 17])
  shards = [
    ReplaySource(read_replay, paths, sample_every=2, validation_paths=paths, rank=r, world_size=2)
    for r in range(2)
  ]

  assert [len(shard.validation_paths) for shard in shards] == [2, 2]
  assert not set(shards[0].validation_paths) & set(shards[1].validation_paths)
  held = shards[0].validation(history_length=8)
  assert held is not None
  assert held["labels"] is shards[0].validation(history_length=8)["labels"]
  assert ReplaySource(read_replay, paths, sample_every=2).validation(history_length=8) is None


def test_names_come_from_the_split_when_an_index_is_given(tmp_path):
  paths, _ = write_replays(tmp_path, [18, 19])
  index = Path(tmp_path) / "index.json"
  index.write_text('{"splits": {"train": ["junqi-18"], "holdout": ["junqi-19.rec"]}}', "utf-8")

  assert replay_paths(tmp_path, index, "train", suffix=".rec") == [paths[0]]
  assert replay_paths(tmp_path, index, "holdout", suffix=".rec") == [paths[1]]
  assert sorted(replay_paths(tmp_path, suffix=".rec")) == sorted(paths)


def test_the_reader_is_named_on_the_command_line(tmp_path):
  assert load_replay_reader("test_belief_train:read_replay") is read_replay
  with pytest.raises(ValueError, match="MODULE:FUNCTION"):
    load_replay_reader("test_belief_train")

  write_replays(tmp_path, [20])
  argv = ["--checkpoint", "uniform", "--output", str(Path(tmp_path) / "out.pt")]
  # 核心不认识任何档案格式：给了 --replays 就必须指名谁会读。
  with pytest.raises(SystemExit):
    main(argv + ["--replays", str(tmp_path), "--replay-share", "0.5"])


def test_build_replay_source_splits_training_and_validation(tmp_path):
  paths, _ = write_replays(tmp_path, [22, 23, 24])
  index = Path(tmp_path) / "index.json"
  index.write_text('{"splits": {"train": ["junqi-22", "junqi-23"]}}', "utf-8")
  args = four_dark_parser().parse_args(
    [
      *("--checkpoint", "uniform", "--output", str(Path(tmp_path) / "out.pt")),
      *("--replays", str(tmp_path), "--replay-index", str(index)),
      *("--replay-reader", "test_belief_train:read_replay", "--replay-suffix", ".rec"),
      *("--validation-replays", str(tmp_path), "--validation-replay-games", "2"),
      *("--replay-share", "0.5", "--replay-sample-every", "3"),
    ]
  )

  source = build_replay_source(args, load_replay_reader(args.replay_reader))

  assert [path.name for path in source.paths] == ["junqi-22.rec", "junqi-23.rec"]
  assert len(source.validation_paths) == 2
  assert source.load is read_replay
  # 两侧的取帧间隔各自成名，复盘这边只认自己那一个。
  assert source.sample_every == 3
  assert args.selfplay_sample_every == 4


def test_a_short_reader_name_expands_before_the_import(monkeypatch):
  monkeypatch.setitem(REPLAY_READERS, "probe", "test_belief_train:read_replay")
  assert load_replay_reader("probe") is read_replay
  # 本机的 JGS 解析器有个简名，展开后仍是 模块:函数。
  assert ":" in REPLAY_READERS["jgs"]


def test_which_validation_set_picks_the_best_weights_can_be_named(tmp_path):
  argv = ["--checkpoint", "uniform", "--output", str(Path(tmp_path) / "out.pt")]
  assert sorted(SELECTION_METRICS) == ["replays", "selfplay"]
  assert four_dark_parser().parse_args(argv).select_on is None

  # 按复盘挑最优，就得真有一份复盘验证帧。
  with pytest.raises(SystemExit):
    main(argv + ["--select-on", "replays"])
