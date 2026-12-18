"""在有 CUDA 设备及共享库时验证两套裁判的 Python 入口。"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from junqi import NO_ACTION, PASS_ACTION, PASS_LIMIT, judge
from junqi.networks import AtaraxosMoveNet


@pytest.fixture(params=["two-dark-v1", "four-dark-v1"])
def compiled_backend(request):
  ruleset = request.param
  two = ruleset == "two-dark-v1"
  env_key = "JUNQI_TWO_CUDA_LIBRARY" if two else "JUNQI_FOUR_CUDA_LIBRARY"
  default = judge.rollout_library_path(ruleset)
  if not torch.cuda.is_available() or (env_key not in os.environ and not Path(default).is_file()):
    pytest.skip("需要 CUDA 设备及对应玩法的 rollout 共享库")
  library = os.environ.get(env_key, default)

  return ruleset, library


@pytest.fixture
def cuda_game(compiled_backend):
  ruleset, library = compiled_backend

  def new_batch(seeds, first):
    layouts = np.stack([judge.random_layouts(seed, ruleset=ruleset) for seed in seeds])
    return judge.CudaBatch(layouts, first=first, history_limit=2, ruleset=ruleset, library=library)

  return ruleset, new_batch


def test_each_view_overwrites_buffers_and_keeps_acting_seat_actions(cuda_game):
  ruleset, new_batch = cuda_game
  seats = judge.geometry(ruleset).seats
  batch = new_batch([11, 17], [0, 1])
  _, legal, _ = batch.read()
  batch.step(legal[:, 0].contiguous())
  obs, acting_ids, counts = batch.read()
  acting_ids, counts = acting_ids.clone(), counts.clone()
  model = AtaraxosMoveNet(ruleset=ruleset, width=16, depth=1, heads=2, history_length=2).cuda()
  for viewer in range(seats):
    # read 返回借用缓冲。有效字段与保留列都必须由本次读取完全确定。
    obs["global"].fill_(999)
    obs["history"].fill_(999)
    obs, ids, sizes = batch.read(viewer=viewer)
    assert not (obs["global"] == 999).any()
    assert not (obs["history"] == 999).any()
    assert (obs["history"][:, 0] == -1).all()
    if seats == 2:
      assert (obs["global"][:, 8:10] == 0).all()
      assert (obs["history"][:, -1, 6:8] == -1).all()
    torch.testing.assert_close(sizes, counts)
    torch.testing.assert_close(ids, acting_ids)
    with torch.no_grad():
      scores, outcome = model(obs, ids, return_outcome_logits=True)
    assert torch.isfinite(outcome).all()
    assert torch.isfinite(scores).equal(ids >= 0)
  batch.check()


def test_local_reset_preserves_other_games(cuda_game):
  ruleset, new_batch = cuda_game
  batch = new_batch([5, 9, 12], [0, 1, 0])
  _, ids, _ = batch.read()
  batch.step(ids[:, 0].contiguous())
  layouts = np.stack([judge.random_layouts(s, ruleset=ruleset) for s in (19, 23)])
  if ruleset == "four-dark-v1":
    with pytest.raises(NotImplementedError):
      batch.reset_at([2, 0], layouts, [1, 0])
    batch.check()
    return
  fresh = new_batch([19, 23], [1, 0])

  def snapshot(batch, viewer):
    obs, ids, counts = batch.read(viewer=viewer)
    return {k: v.clone() for k, v in dict(obs, ids=ids, counts=counts).items()}

  before = [snapshot(batch, v) for v in (0, 1)]
  batch.reset_at([2, 0], layouts, [1, 0])
  for viewer in (0, 1):
    current, expected = snapshot(batch, viewer), snapshot(fresh, viewer)
    for key in current:
      torch.testing.assert_close(current[key][[2, 0]], expected[key])
      torch.testing.assert_close(current[key][1], before[viewer][key][1])
  batch.check()


def test_four_dark_inventory_record_matches_cpu():
  from check_rollout import run_parity

  library = os.environ.get("JUNQI_FOUR_CUDA_LIBRARY", judge.rollout_library_path())
  if not torch.cuda.is_available() or not Path(library).is_file():
    pytest.skip("需要四暗 CUDA 裁判")
  args = SimpleNamespace(
    library=library,
    seed=17,
    games=0,
    history_limit=8,
    legal_width=512,
    max_ticks=8000,
    scenarios=Path(__file__).resolve().parents[1] / "fixtures" / "flag-capture-inventory.json",
  )
  report = run_parity(args, torch.device("cuda", torch.cuda.current_device()), judge.CudaBatch)
  assert report["completed_games"] == report["curated_games"] == 1
  assert report["recorded_plies"] > 10


@pytest.mark.parametrize("history_limit", [0, 3])
def test_four_dark_pass_actions_and_observation_match_cpu(history_limit):
  from check_rollout import GameCase, compare_position, initialize_cases

  library = os.environ.get("JUNQI_FOUR_CUDA_LIBRARY", judge.rollout_library_path())
  if not torch.cuda.is_available() or not Path(library).is_file():
    pytest.skip("需要四暗 CUDA 裁判")
  device = torch.device("cuda", torch.cuda.current_device())
  args = SimpleNamespace(library=library, history_limit=history_limit, legal_width=640)
  cases = [
    GameCase(f"pass-from-{first}", judge.random_layouts(seed), first)
    for first, seed in ((1, 59), (3, 61))
  ]
  batch, games = initialize_cases(args, device, judge.CudaBatch, cases, allow_pass=True)
  for tick in range(4 * PASS_LIMIT + 2):
    rows, _ = compare_position(batch, cases, games, tick, history_limit, args.legal_width, device)
    if all(game.done for game in games):
      break
    moves = np.full(len(games), NO_ACTION, dtype=np.int32)
    for index, (game, legal) in enumerate(zip(games, rows, strict=True)):
      if not game.done:
        assert legal[-1] == PASS_ACTION
        # 一局全用跳过，另一局混入正常走子，核对历史中两类事件。
        moves[index] = int(legal[0]) if index == 1 and tick == 0 else PASS_ACTION
        game.step(int(moves[index]), canonical=True)
    batch.step(torch.as_tensor(moves, device=device))
    batch.check()
  assert all(game.done for game in games)
  terminal, _, counts = batch.read(viewer=0)
  assert terminal["pass_remaining"][0].tolist() == [1, 0, 0, 0]
  # 第一局全程跳过，只增加总手数，静默步数保持为零。
  assert terminal["global"][0, 2:4].tolist() == [19, 0]
  assert (counts == 0).all()


def test_strided_action_column_uses_one_action_per_game(cuda_game):
  ruleset, new_batch = cuda_game
  batch = new_batch([11, 17], [0, 1])
  reference = new_batch([11, 17], [0, 1])
  _, legal, _ = batch.read()
  chosen = legal[:, 0]
  assert not chosen.is_contiguous()
  if ruleset == "four-dark-v1":
    with pytest.raises(ValueError):
      batch.step(chosen)
    return
  reference.step(chosen.contiguous())
  batch.step(chosen)
  for viewer in (0, 1):
    actual, _, _ = batch.read(viewer)
    expected, _, _ = reference.read(viewer)
    for key in actual:
      torch.testing.assert_close(actual[key], expected[key])
  batch.check()


def test_partial_reset_rejects_invalid_openings_before_upload(cuda_game):
  ruleset, new_batch = cuda_game
  batch = new_batch([1, 2], [0, 1])
  if ruleset != "two-dark-v1":
    with pytest.raises(NotImplementedError):
      batch.reset_at([], [], [])
    return
  layouts = np.stack([judge.random_layouts(i, ruleset=ruleset) for i in (3, 4)])
  for indices, pieces, first in (
    ([0, 0], layouts, [0, 1]),
    ([0, 1 << 32], layouts, [0, 1]),
    ([0, 1], layouts, [0, 256]),
    ([0, 1], layouts, [0, 0.5]),
    ([0, 1], layouts.astype(np.int32) + 256, [0, 1]),
  ):
    with pytest.raises(ValueError):
      batch.reset_at(indices, pieces, first)
  state, _, _ = batch.read()
  assert (state["global"][:, 2] == 0).all()
  batch.check()


def test_rollout_rejects_access_from_another_cuda_stream(cuda_game):
  ruleset, new_batch = cuda_game
  batch = new_batch([1, 2], [0, 1])
  _, ids, _ = batch.read()
  actions = ids[:, 0].contiguous()
  layouts = np.stack([judge.random_layouts(i, ruleset=ruleset) for i in (3, 4)])
  with torch.cuda.stream(torch.cuda.Stream()):
    for action in (batch.read, lambda: batch.step(actions), batch.check):
      with pytest.raises(RuntimeError, match="CUDA stream that created"):
        action()
    if ruleset == "two-dark-v1":
      with pytest.raises(RuntimeError, match="CUDA stream that created"):
        batch.reset_at([0, 1], layouts, [0, 1])
  batch.step(actions)
  batch.check()


def test_four_dark_replay_stops_each_game_at_its_own_cut():
  from check_rollout import GameCase, compare_position, initialize_cases

  library = os.environ.get("JUNQI_FOUR_CUDA_LIBRARY", judge.rollout_library_path())
  if not torch.cuda.is_available() or not Path(library).is_file():
    pytest.skip("需要四暗 CUDA 裁判")
  device = torch.device("cuda", torch.cuda.current_device())
  args = SimpleNamespace(library=library, history_limit=8, legal_width=640)
  cases = [GameCase(str(i), judge.random_layouts(11 + i), i) for i in range(4)]
  batch, games = initialize_cases(args, device, judge.CudaBatch, cases)

  rows, cuts = [3, 0, 2], [3, 17, 0]
  prefixes = np.full((len(rows), max(cuts)), NO_ACTION, dtype=np.int32)
  for prefix, row, cut in zip(prefixes, rows, cuts, strict=True):
    for step in range(cut):
      prefix[step] = games[row].legal_actions(canonical=True)[0]
      games[row].step(int(prefix[step]), canonical=True)
  batch.replay_at(rows, prefixes, cuts)
  batch.check()
  compare_position(batch, cases, games, max(cuts), args.history_limit, args.legal_width, device)


@pytest.mark.parametrize("direction", [-1, [1, -1]])
def test_four_dark_counterclockwise_matches_cpu(direction):
  """整批逆时针和混合方向的原始棋谱，设备裁判与 CPU 裁判逐手核对轮转和合法着法。"""
  library = os.environ.get("JUNQI_FOUR_CUDA_LIBRARY", judge.rollout_library_path())
  if not torch.cuda.is_available() or not Path(library).is_file():
    pytest.skip("需要四暗 CUDA 裁判")
  device = torch.device("cuda", torch.cuda.current_device())

  seeds, firsts = (23, 29), (0, 2)
  layouts = np.stack([judge.random_layouts(seed) for seed in seeds])
  directions = np.broadcast_to(np.asarray(direction), (len(seeds),))
  batch = judge.CudaBatch(
    layouts,
    first=np.asarray(firsts),
    history_limit=2,
    direction=direction,
    library=library,
  )
  games = [
    judge.game_from_layouts(layout, first, direction=int(value))
    for layout, first, value in zip(layouts, firsts, directions, strict=True)
  ]

  # 合法着法由当前席位的子力决定，所以两边逐手相同就说明设备裁判轮到了同一席。
  seen = [[game.turn] for game in games]
  for _ in range(24):
    _, legal, counts = batch.read()
    moves = np.full(len(games), NO_ACTION, dtype=np.int32)
    for index, game in enumerate(games):
      if game.done:
        continue
      device_actions = legal[index, : counts[index]].tolist()
      assert device_actions == game.legal_actions(canonical=True).tolist()
      moves[index] = device_actions[0]
      game.step(int(moves[index]), canonical=True)
      seen[index].append(game.turn)
    if all(game.done for game in games):
      break
    batch.step(torch.as_tensor(moves, device=device))

  # 开局四席都在，所以第一次轮转必然正好迈出一个方向；再往后可能跨过被淘汰的席位。
  for order, value in zip(seen, directions, strict=True):
    assert order[1] == (order[0] + int(value)) % 4, "轮转方向与请求的不一致"
