from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from unittest.mock import Mock, patch

import numpy as np
import pytest

from junqi import (
  CELLS,
  INVENTORY,
  KINDS,
  LAYOUT_SIZE,
  PASS_ACTION,
  RESIGN_ACTION,
  SEATS,
  Kind,
  Terrain,
  board,
  board_adjacency,
  judge,
  search,
  transform_action,
)
from junqi.agent import (
  four_dark_batch_policy_inputs,
  four_dark_model_cells,
  four_dark_policy_inputs,
  pad_legal,
)
from junqi.arena import play_game
from junqi.search import SearchPolicy


class UniformPolicy:
  """只提供搜索用到的推理接口：均匀走法评分与中性价值。"""

  name = "uniform"
  history_length = 8

  def predict(self, observation, ids, offsets):
    padded = pad_legal(ids, offsets)
    logits = np.where(padded >= 0, 0.0, -np.inf).astype(np.float32)
    return padded, logits, np.zeros((len(padded), 3), dtype=np.float32)

  def __call__(self, observation, ids, offsets, rng):
    return np.array([rng.choice(ids[a:b]) for a, b in zip(offsets[:-1], offsets[1:])])


def random_positions(seeds, rate=0.04):
  rng = np.random.default_rng(7)
  for seed in seeds:
    game = judge.game_from_layouts(
      judge.random_layouts(seed), first=seed % SEATS, allow_pass=bool(seed % 2)
    )
    while not game.done:
      if rng.random() < rate:
        yield game, rng
      game.step(int(rng.choice(game.legal_actions())))


def public_path(layouts, actions, seat, options):
  """独立验收口径：从开局起逐手读取完整本席观测、公开状态与轮到本席的合法动作。"""
  game = judge.game_from_layouts(layouts, **options)

  def snapshot():
    view = judge.observe_for(game, seat, history_limit=1)
    status = game.status()
    moves = tuple(game.legal_actions()) if game.turn == seat and not game.done else ()
    return tuple(field.tobytes() for field in view.values()), status, moves

  yield snapshot()
  for action in actions:
    game.step(int(action))
    yield snapshot()


def same_public_path(layouts, actions, seat, options, expected):
  try:
    return all(
      a == b for a, b in zip(public_path(layouts, actions, seat, options), expected, strict=True)
    )
  except ValueError:
    return False


def test_world_validation_keeps_the_initial_private_layout_after_own_casualties():
  # 两枚己子（排长、营长）在这段交战中都已阵亡，对调它们不改变末帧或公开战果。
  actions = [
    546,
    4061,
    7830,
    12128,
    1195,
    4451,
    8346,
    11679,
    69,
    5096,
    9615,
    12776,
    1841,
    5746,
    10260,
    13451,
    4555,
    6340,
    9729,
    8985,
    5269,
    5824,
    8705,
    14769,
    3115,
    2531,
    7929,
    729,
  ]
  layouts = np.asarray(judge.random_layouts(0))
  other = layouts.copy()
  other[0, [0, 5]] = other[0, [5, 0]]
  original = judge.game_from_layouts(layouts)
  swapped = judge.game_from_layouts(other)
  for action in actions:
    original.step(action)
    swapped.step(action)
  state = search.information_state(original, 8)
  assert state.seat == 0 and not np.array_equal(other[0], state.layout)
  view = judge.observe_for(swapped, 0, history_limit=search.MAX_HISTORY)
  assert all(np.array_equal(value, view[k]) for k, value in state.final.items())
  assert search.replay_world(state, layouts) is not None
  assert search.replay_world(state, other) is None

  # 即使提议阶段连续给出错误世界，也只能返回空样本。
  with patch.object(search, "_sample_layout", return_value=other):
    sample = search.sample_worlds(state, 8, np.random.default_rng(17))
  assert not sample.games and sample.rejected == sample.attempts == 32


@pytest.mark.parametrize("direction, allow_pass", [(1, False), (-1, True)])
def test_eight_worlds_match_every_private_view_and_legal_move(direction, allow_pass):
  layouts = judge.random_layouts(19)
  options = dict(first=3, direction=direction, allow_pass=allow_pass, last_flag_draw=True)
  game = judge.game_from_layouts(layouts, **options)
  rng = np.random.default_rng(97)
  for ply in range(90):
    moves = game.legal_actions()
    if ply == 12:
      action = RESIGN_ACTION + (game.turn + 1) % SEATS
    elif allow_pass and ply in (0, 5):
      action = PASS_ACTION
    else:
      action = rng.choice(moves)
    game.step(int(action))
  state = search.information_state(game, 8)
  expected = list(public_path(layouts, state.actions, state.seat, options))
  sample = search.sample_worlds(state, 8, rng)
  assert 0 < len(sample.games) <= 8
  assert sample.attempts == len(sample.games) + sample.rejected + sample.unsolved
  for world in sample.games:
    candidate = judge.record(world)["layouts"]
    assert same_public_path(candidate, state.actions, state.seat, options, expected)


def test_acceptance_matches_exhaustive_permutations_after_combat():
  rng = np.random.default_rng(0)
  layouts = np.asarray(judge.random_layouts(0))
  game = judge.game_from_layouts(layouts)
  for _ in range(24):
    moves = game.legal_actions()
    fights = judge.snapshot(game)["board"][moves % CELLS, 0] >= 0
    game.step(int(rng.choice(moves[fights] if fights.any() else moves)))
  state = search.information_state(game, 8)
  expected = list(public_path(layouts, state.actions, state.seat, {}))
  seat = (state.seat + 1) % SEATS
  slots = [
    int(np.flatnonzero(layouts[seat] == k)[0])
    for k in (Kind.MARSHAL, Kind.FLAG, Kind.BOMB, Kind.ENGINEER, Kind.MINE)
  ]
  accepted = 0
  for kinds in permutations(layouts[seat, slots]):
    candidate = layouts.copy()
    candidate[seat, slots] = kinds
    possible = same_public_path(candidate, state.actions, state.seat, {}, expected)
    assert (search.replay_world(state, candidate) is not None) == possible
    accepted += possible
  assert 0 < accepted < 120


def test_hidden_combat_rejects_a_jointly_impossible_pair():
  layouts = judge.random_layouts(0)
  swapped = layouts.copy()
  swapped[0, [0, 4]] = swapped[0, [4, 0]]
  game = judge.game_from_layouts(layouts)
  other = judge.game_from_layouts(swapped)
  game.step(546)
  other.step(546)
  game.step(4061)
  state = search.information_state(game, 8)
  assert state.seat == 2

  # 每枚暗子的身份单看都容许，交换两枚同席棋子也保留库存，但第一手的碰子结果变了。
  domains = search.build_constraints(state).domains
  assert all(mask >> int(kind) & 1 for mask, kind in zip(domains, swapped.flat, strict=True))
  outcome = judge.observe_for(other, state.seat, history_limit=1)["history"][-1, 3]
  assert outcome != state.events[0, 3]
  assert search.replay_world(state, swapped) is None


@pytest.mark.parametrize("allow_pass", [False, True])
def test_no_move_constraints_respect_all_neighbor_owners_and_occupied_camps(allow_pass):
  terrain = board()["terrain"]
  adjacent = board_adjacency()
  # 全盘封死，只更换一个目标格的占位，分别验证每个起点是否真的有出口。
  for owner in (-1, 0, 1, 2, 3):
    owners = np.zeros(CELLS, dtype=np.int16)
    for cell in range(CELLS):
      owners[cell] = owner
      open_cells = (owners == -1) | ((owners % 2 == 1) & (terrain != Terrain.CAMP))
      if allow_pass:
        open_cells |= terrain == Terrain.CAMP
      expected = adjacent[:, open_cells].any(axis=1) & (terrain != Terrain.HEADQUARTERS)
      np.testing.assert_array_equal(search._mobile_if_movable(owners, 0, allow_pass), expected)
      owners[cell] = 0


def test_evaluation_swaps_policies_on_the_same_opening(monkeypatch):
  candidate = search.SearchPolicy(UniformPolicy())
  direct = UniformPolicy()
  legs = []

  def first_team_wins(north_south, east_west, *, layouts, first, **options):
    legs.append((north_south, east_west, layouts.copy(), first))
    return first % 2, {"actions": []}

  monkeypatch.setattr("junqi.arena.play_game", first_team_wins)
  report = search.evaluate_search(candidate, direct, pairs=4, seed=7)
  assert (report["win"], report["loss"], report["score"]) == (4, 4, 0.5)
  for first, (a, b) in enumerate(zip(legs[::2], legs[1::2], strict=True)):
    assert a[:2] == (candidate, direct) and b[:2] == (direct, candidate)
    assert a[3] == b[3] == first
    np.testing.assert_array_equal(a[2], b[2])


def test_constraints_keep_the_true_layouts_and_samples_replay_to_the_same_view():
  accepted = 0
  for game, rng in random_positions(range(6)):
    state = search.information_state(game, 8)
    truth = np.asarray(judge.record(game)["layouts"])
    constraints = search.build_constraints(state)
    assert all(constraints.domains[piece] >> int(kind) & 1 for piece, kind in enumerate(truth.flat))
    assert search.replay_world(state, truth) is not None

    sample = search.sample_worlds(state, 3, rng)
    assert sample.attempts == len(sample.games) + sample.unsolved + sample.rejected
    for world in sample.games:
      layouts = np.asarray(judge.record(world)["layouts"])
      assert np.array_equal(layouts[state.seat], truth[state.seat])
      for layout in layouts:
        assert np.array_equal(np.bincount(layout, minlength=KINDS), INVENTORY)
      view = judge.observe_for(world, state.seat, history_limit=32)
      expected = judge.observe_for(game, state.seat, history_limit=32)
      assert all(np.array_equal(view[key], expected[key]) for key in expected)
      assert np.array_equal(world.legal_actions(), game.legal_actions())
    accepted += len(sample.games)
  assert accepted > 100


def test_replay_rejects_a_world_that_contradicts_an_observed_battle():
  for game, _ in random_positions(range(20, 24), rate=1.0):
    state = search.information_state(game, 8)
    battles = np.flatnonzero(state.events[:, 3] != 0) if len(state.events) else []
    if len(battles) < 3:
      continue
    constraints = search.build_constraints(state)
    mover, defender, outcome = next(
      battle for battle in constraints.battles if battle[0] // LAYOUT_SIZE != state.seat
    )
    # 把进攻子与本席位的炸弹或非炸弹互换，使这次碰子的结果改变。
    layouts = np.array(judge.record(game)["layouts"])
    seat, slot = divmod(mover, LAYOUT_SIZE)
    bomb = layouts[seat, slot] == Kind.BOMB
    other = int(np.flatnonzero((layouts[seat] == Kind.BOMB) != bomb)[0])
    layouts[seat, [slot, other]] = layouts[seat, [other, slot]]
    assert search.replay_world(state, layouts) is None
    return
  pytest.fail("no battle between hidden pieces was generated")


def test_information_state_is_identical_across_worlds_the_seat_cannot_distinguish():
  game, rng = next(random_positions([3], rate=0.2))
  state = search.information_state(game, 8)
  world = search.sample_worlds(state, 1, rng).games[0]
  other = search.information_state(world, 8)
  for name in ("actions", "events", "supports", "owners", "layout", "model_actions"):
    assert np.array_equal(getattr(state, name), getattr(other, name)), name
  assert all(np.array_equal(state.observation[k], other.observation[k]) for k in state.observation)


def test_updated_policy_matches_the_regularized_objective():
  rng = np.random.default_rng(0)
  values = rng.normal(size=5)
  prior = rng.dirichlet(np.ones(5))
  magnet = rng.dirichlet(np.ones(5))
  alpha, beta = 0.3, 0.7
  policy = search.updated_policy(
    values, np.log(prior), np.log(magnet), network_kl=beta, magnet_kl=alpha
  )

  def objective(p):
    return p @ values - alpha * p @ np.log(p / magnet) - beta * p @ np.log(p / prior)

  best = objective(policy)
  for _ in range(200):
    assert objective(rng.dirichlet(np.ones(5))) <= best + 1e-12
  frozen = search.updated_policy(
    values, np.log(prior), np.log(magnet), network_kl=1e6, magnet_kl=0.0
  )
  assert np.allclose(frozen, prior, atol=1e-4)
  with pytest.raises(ValueError):
    search.updated_policy(values, np.log(prior), np.log(magnet), network_kl=0, magnet_kl=0)


def _after(state, action):
  """按本席观测走完一手，返回绝对坐标下的占位与本席棋种。"""
  rotation = np.asarray(board()["rotations"][state.seat])
  source, target = divmod(int(action), CELLS)
  source, target = int(rotation[source]), int(rotation[target])
  owners = np.asarray(state.final["cells"][:, 1]).copy()
  kinds = np.asarray(state.final["cells"][:, 2]).copy()
  owners[target], kinds[target] = state.seat, kinds[source]
  owners[source], kinds[source] = -1, -1
  return owners, kinds


def test_material_risk_averages_the_profitable_captures_over_the_sampled_worlds():
  """按文档逐世界重算一遍：只有吃得划算的敌子记账，取本席最坏的那一笔。"""
  from junqi.heuristics import exchange_values
  from junqi.rewards import FOUR_DARK_PIECE_WORTH, FOUR_DARK_TEAM_WORTH

  game = judge.game_from_layouts(judge.random_layouts(5), first=0, direction=1)
  state = search.information_state(game, 8)
  worlds = search.sample_worlds(state, 4, np.random.default_rng(0)).games
  assert worlds
  risks = search.candidate_material_risk(state, state.step_actions, worlds)
  boards = [judge.snapshot(world)["board"][:, 1] for world in worlds]
  table = -np.asarray(exchange_values(FOUR_DARK_PIECE_WORTH))

  for index, action in enumerate(state.step_actions):
    if not 0 <= int(action) < CELLS * CELLS:
      assert risks[index] == 0.0
      continue
    owners, kinds = _after(state, action)
    worst = 0.0
    for enemy in range(SEATS):
      if enemy % 2 == state.seat % 2:
        continue
      plain, sapper = (np.asarray(moves) for moves in search.position_moves(owners, enemy))
      for target in np.flatnonzero((owners == state.seat) & (kinds >= 0)):
        if int(kinds[target]) in (Kind.MINE, Kind.FLAG):
          continue
        for source in np.flatnonzero(owners == enemy):
          if not sapper[source, target]:
            continue
          losses = []
          for pieces in boards:
            attacker = int(pieces[source])
            engineer_only = not plain[source, target]
            if attacker in (Kind.MINE, Kind.FLAG) or (engineer_only and attacker != Kind.ENGINEER):
              losses.append(0.0)
              continue
            losses.append(min(float(table[attacker, int(kinds[target])]), 0.0))
          worst = min(worst, float(np.mean(losses)))
    assert risks[index] == pytest.approx(worst / FOUR_DARK_TEAM_WORTH)


def test_material_risk_stays_within_one_capture_and_never_rewards_a_move():
  from junqi.rewards import FOUR_DARK_PIECE_WORTH, FOUR_DARK_TEAM_WORTH

  game = judge.game_from_layouts(judge.random_layouts(7), first=0, direction=1)
  state = search.information_state(game, 8)
  worlds = search.sample_worlds(state, 4, np.random.default_rng(1)).games
  risks = search.candidate_material_risk(state, state.step_actions, worlds)
  # 只数一次吃子，所以最多丢掉最贵的一枚，而且永远不会算成收益。
  assert risks.max() <= 0
  assert risks.min() >= -max(FOUR_DARK_PIECE_WORTH) / FOUR_DARK_TEAM_WORTH - 1e-12
  # 开局整条前排都在对方够得着的范围里，于是这一项大半是共模，候选之间的差额很小。
  assert risks.max() - risks.min() < -risks.min()


def _tuned(policy, **options):
  """复制一份搜索策略，只改给定的旋钮。"""
  return SearchPolicy(
    policy.policy,
    rollouts=policy.rollouts,
    depth=policy.depth,
    worlds=policy.worlds,
    max_candidates=policy.max_candidates,
    record_values=True,
    **options,
  )


def test_material_filter_drops_the_risky_candidates_and_weight_picks_the_safest():
  game = judge.game_from_layouts(judge.random_layouts(11), first=0, direction=1)
  state = search.information_state(game, 8)
  base = SearchPolicy(UniformPolicy(), rollouts=8, depth=2, worlds=2, max_candidates=6)
  probe = _tuned(base)
  _, record = probe.distribution(state, np.random.default_rng(3))
  risks = np.asarray(record["candidate_material"])
  if risks.max() == risks.min():
    pytest.skip("这个局面上候选之间没有子力差别")

  spread = risks.max() - risks.min()
  _, filtered = _tuned(base, material_filter=spread / 2).distribution(
    state, np.random.default_rng(3)
  )
  assert filtered["material_dropped"] >= 1
  kept = np.asarray(filtered["candidate_material"]) if "candidate_material" in filtered else risks
  assert kept.min() >= risks.max() - spread / 2 - 1e-12

  weights, weighted = _tuned(base, material_weight=1e6).distribution(
    state, np.random.default_rng(3)
  )
  chosen = np.asarray(weighted["candidate_index"])[
    int(np.argmax(np.asarray(weighted["candidate_posterior"])))
  ]
  assert weights[chosen] == weights.max()
  material = np.asarray(weighted["candidate_material"])
  assert (
    material[np.flatnonzero(np.asarray(weighted["candidate_index"]) == chosen)[0]] == material.max()
  )


@pytest.mark.parametrize("direction", [1, -1])
def test_combat_strata_follow_the_candidate_target_in_both_directions(direction):
  game = judge.game_from_layouts(
    judge.random_layouts(12), first=3, direction=direction, allow_pass=True
  )
  state = search.information_state(game, 8)
  targets = set()
  for step in state.step_actions:
    strata = search._combat_strata(state, [step])
    if step == PASS_ACTION:
      assert not strata
      continue
    src, dst = divmod(transform_action(int(step), state.seat), CELLS)
    if state.final["cells"][dst, 1] < 0:
      assert not strata
      continue
    [(target, outcomes)] = strata
    targets.add(target)
    assert target == dst
    expected = search.combat_outcomes()[state.final["cells"][src, 2]].copy()
    expected[Kind.FLAG] = 0
    np.testing.assert_array_equal(outcomes, expected)

    # 已知身份和两种身份战果相同的目标不需要扩大采样池。
    supports = state.supports.copy()
    for domain in (1 << Kind.ENGINEER, (1 << Kind.ENGINEER) | (1 << Kind.PLATOON)):
      supports[-1, dst] = domain
      assert not search._combat_strata(replace(state, supports=supports), [step])
    supports[-1, dst] |= 1 << Kind.FLAG
    assert search._combat_strata(replace(state, supports=supports), [step])
  assert len(targets) == 2


def test_stratified_selection_preserves_mass_without_forcing_rare_outcomes(monkeypatch):
  games = list(range(13))
  kinds = np.array([0] + [1] * 4 + [2] * 8)
  monkeypatch.setattr(judge, "snapshot", lambda i: {"board": np.array([[1, kinds[i]]])})
  strata = [(0, np.arange(3))]
  rng = np.random.default_rng(20)
  assert search._select_worlds(games, 14, strata, rng) is games

  # 穷举所有随机起点，池大小不整除预算时也应保证每个世界等概率入选。
  totals = np.zeros(len(games), dtype=int)
  for offset in range(len(games)):
    draw = Mock()
    draw.permutation.return_value = np.arange(len(games))
    draw.integers.return_value = offset
    selected = search._select_worlds(games, 5, strata, draw)
    assert len(set(selected)) == 5
    counts = np.bincount(kinds[selected], minlength=3)
    assert np.all(np.abs(counts - np.array([1, 4, 8]) * 5 / 13) < 1)
    totals[selected] += 1
  np.testing.assert_array_equal(totals, 5)


def test_stratification_expands_only_the_world_pool_and_shares_the_selected_games():
  game = judge.game_from_layouts(judge.random_layouts(12), first=3, direction=-1, allow_pass=True)
  state = search.information_state(game, 8)
  attacks = [i for i, step in enumerate(state.step_actions) if search._combat_strata(state, [step])]
  quiet = [
    i for i, step in enumerate(state.step_actions) if not search._combat_strata(state, [step])
  ]
  for indices, pool in ((attacks, 8), (quiet, 4)):
    logits = np.full(len(state.step_actions), -100.0)
    logits[indices[:2]] = [0.0, 1.0]
    policy = search.SearchPolicy(
      UniformPolicy(),
      worlds=4,
      rollouts=8,
      depth=1,
      max_candidates=2,
      stratify=True,
      greedy=True,
      rollout_temperature=0,
    )
    with patch.object(policy, "_rollout", wraps=policy._rollout) as rollout:
      _, row = policy.distribution(state, np.random.default_rng(3), root_logits=logits)
    assert row["pool_size"] == pool and row["worlds"] == 4 and row["rollouts"] == 8
    games = rollout.call_args.args[1]
    assert games[:4] == games[4:]
    assert policy.summary()["stratified_searches"] == int(pool == 8)


def test_greedy_search_cli_selects_top_moves_on_both_teams_and_in_rollouts(monkeypatch):
  def verify(candidate, direct, **options):
    assert candidate.greedy and candidate.rollout_temperature == 0
    assert candidate.policy is direct
    assert candidate.world_budget == "prune-reallocate"
    return {}

  monkeypatch.setattr(search, "evaluate_search", verify)
  with patch("junqi.agent.CheckpointPolicy") as load:
    load.return_value = UniformPolicy()
    search.main(["--checkpoint", "test.pt", "--greedy", "--world-budget", "prune-reallocate"])
    load.assert_called_once()
    assert load.call_args.kwargs["temperature"] == 0


def _cli_policy(monkeypatch, argv):
  """跑一遍命令行，返回它构造出来的搜索策略和直接行棋队的温度。"""
  built = {}

  def verify(candidate, direct, **options):
    built["search"] = candidate
    return {}

  monkeypatch.setattr(search, "evaluate_search", verify)
  with patch("junqi.agent.CheckpointPolicy") as load:
    load.return_value = UniformPolicy()
    search.main(["--checkpoint", "test.pt", *argv])
    built["temperature"] = load.call_args.kwargs["temperature"]
  return built


@pytest.mark.parametrize(
  "argv,greedy,rollout,direct",
  [
    ([], True, 0.0, 0.0),
    (["--greedy"], True, 0.0, 0.0),
    (["--no-greedy"], False, 1.0, 1.0),
    (["--rollout-temperature", "1.0"], True, 1.0, 0.0),
    (["--no-greedy", "--rollout-temperature", "0"], False, 0.0, 1.0),
    (["--direct-temperature", "0.5"], True, 0.0, 0.5),
  ],
)
def test_temperatures_follow_greedy_unless_given_outright(
  monkeypatch, argv, greedy, rollout, direct
):
  built = _cli_policy(monkeypatch, argv)
  assert built["search"].greedy is greedy
  assert built["search"].rollout_temperature == rollout
  assert built["temperature"] == direct


def test_search_policy_takes_the_top_move_unless_told_to_sample():
  assert search.SearchPolicy(UniformPolicy()).rollout_temperature == 0.0
  assert search.SearchPolicy(UniformPolicy(), greedy=False).rollout_temperature == 1.0
  sampled = search.SearchPolicy(UniformPolicy(), rollout_temperature=0.7)
  assert sampled.greedy and sampled.rollout_temperature == 0.7


def test_raptor_is_opt_in_and_preserves_explicit_options(monkeypatch):
  assert not _cli_policy(monkeypatch, [])["search"].raptor
  policy = _cli_policy(
    monkeypatch, ["--raptor", "--depth", "8", "--rollouts", "64", "--no-greedy"]
  )["search"]
  assert policy.raptor and (policy.depth, policy.rollouts) == (8, 64)
  assert not policy.greedy and policy.rollout_temperature == 1
  for mode in ("early-stop", "prune-reallocate"):
    with pytest.raises(ValueError, match="raptor"):
      SearchPolicy(UniformPolicy(), raptor=True, world_budget=mode)
    with pytest.raises(SystemExit):
      _cli_policy(monkeypatch, ["--raptor", "--world-budget", mode])


@pytest.mark.parametrize(
  "first,second,prior,trigger",
  [
    ([0, 0], [0, 1], 8, True),  # 均值差恰好等于一个配对标准误
    ([0, 1], [0, 0], 2, False),  # 网络和搜索首选一致
    ([-0.8, 0.7], [-0.7, 0.8], 8, False),  # 两手同步波动，配对差几乎恒定
    ([0], [1], 8, False),  # 单个世界无法估计标准误
  ],
)
def test_raptor_uses_the_paired_gap_of_the_two_search_leaders(first, second, prior, trigger):
  # 网络首选可能落到第三名，配对的两手必须按搜索评分定位。
  values = np.array([first, second, [-1] * len(first)])
  candidates = np.array([2, 4, 8])
  assert bool(search._raptor_needs_more(values.mean(1), values, 1, candidates, prior)) == trigger


@pytest.mark.parametrize("extra", [[], [2], [2, 3]])
def test_raptor_pools_only_new_worlds_and_handles_short_draws(extra):
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  logits = np.full(len(state.step_actions), -100.0)
  logits[:2] = [1.0, 0.0]
  draw = Mock(
    spec=[],
    side_effect=[
      search.WorldSample([0, 1], 2, 0, 0),
      search.WorldSample(extra, 2, 2 - len(extra), 0),
    ],
  )
  policy = SearchPolicy(
    UniformPolicy(),
    belief=draw,
    raptor=True,
    worlds=2,
    rollouts=4,
    max_candidates=2,
    network_kl=0.1,
    magnet_kl=0,
    batch_size=3,
    record_values=True,
  )
  # 首批第二手均值领先 0.25，扣除先验差后领先 0.15，标准误为 0.25。
  results = np.array([[0, 0, 1, 1], [0, 0.5, 0, 0]])
  seen = []

  def simulate(state, games, forced, rng):
    rows = (forced == state.step_actions[1]).astype(int)
    seen.extend(zip(rows, games))
    return results[rows, games]

  with (
    patch.object(policy, "_rollout", simulate),
    patch.object(search, "candidate_material_risk", return_value=np.zeros(2)),
  ):
    prob, row = policy.distribution(state, np.random.default_rng(3), root_logits=logits)

  n = 2 + len(extra)
  assert [call.args[1] for call in draw.call_args_list] == [2, 2]
  assert sorted(seen) == [(a, w) for a in range(2) for w in range(n)]
  assert row["worlds"] == row["pool_size"] == n
  assert row["raptor_worlds"] == len(extra) and row["rollouts"] == 2 * n
  assert row["attempts"] == 4 and row["unsolved"] == 2 - len(extra)
  assert policy.summary()["raptor_searches"] == 1
  expected = results[:, :n].mean(1)
  assert np.allclose(row["candidate_value"], expected)
  assert np.allclose(
    prob[:2], search.updated_policy(expected, logits[:2], np.zeros(2), network_kl=0.1, magnet_kl=0)
  )
  assert prob.argmax() == (0 if extra else 1)


def test_raptor_uses_active_kl_and_keeps_the_filtered_candidates():
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  logits = np.full(len(state.step_actions), -100.0)
  logits[:3] = [1, 0.5, 0]
  draw = Mock(spec=[], side_effect=[search.WorldSample(w, 2, 0, 0) for w in ([0, 1], [2, 3])])
  policy = SearchPolicy(
    UniformPolicy(),
    belief=draw,
    raptor=True,
    worlds=2,
    max_candidates=3,
    crowded_network_kl=0.2,
    magnet_kl=0,
    material_filter=0.1,
    material_weight=1,
    record_values=True,
  )
  # 移除中间一手。第三手领先 0.3，按开局 KL 扣 0.2 后，落入 0.15 的标准误。
  with (
    patch.object(
      search,
      "candidate_material_risk",
      side_effect=[np.array([0, -0.5, 0]), np.array([0, -0.2])],
    ) as assess,
    patch.object(policy, "_rollout", return_value=np.array([0, 0, 0.15, 0.45])),
  ):
    prob, row = policy.distribution(state, np.random.default_rng(3), root_logits=logits)
  assert row["network_kl"] == 0.2 and row["raptor_worlds"] == 2
  assert assess.call_args.args[2] == [0, 1, 2, 3]
  assert row["candidate_index"].tolist() == [0, 2]
  assert row["material_dropped"] == 1 and row["material_spread"] == 0.2
  assert prob[1] == 0 and prob.argmax() == 0


@pytest.mark.parametrize(
  "mode,clear_leader,requested,stages",
  [
    ("fixed", True, [8], [32]),
    ("early-stop", True, [8], [16]),
    ("early-stop", False, [8], [16, 16]),
    ("prune-reallocate", True, [8], [16]),
    ("prune-reallocate", False, [8, 4], [16, 8, 8]),
  ],
)
def test_world_budgets_share_worlds_and_preserve_the_rollout_cap(
  mode, clear_leader, requested, stages
):
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  logits = np.full(len(state.step_actions), -100.0)
  logits[:4] = 0
  draws, batches, seen = [], [], set()

  def draw(state, count, rng):
    start = sum(draws)
    draws.append(count)
    return search.WorldSample(list(range(start, start + count)), count, 0, 0)

  def simulate(state, worlds, forced, rng):
    trials = list(zip(forced.tolist(), worlds))
    assert len(set(trials)) == len(trials) and seen.isdisjoint(trials)
    seen.update(trials)
    batches.append(len(trials))
    # 首选测试保留一个明显赢家；淘汰测试保留最后两个并列候选。
    winners = state.step_actions[3:4] if clear_leader else state.step_actions[2:4]
    return np.isin(forced, winners).astype(float)

  policy = search.SearchPolicy(
    UniformPolicy(),
    belief=draw,
    world_budget=mode,
    worlds=8,
    rollouts=32,
    max_candidates=4,
    greedy=True,
    magnet_kl=0,
  )
  with patch.object(policy, "_rollout", simulate):
    prob, row = policy.distribution(state, np.random.default_rng(4), root_logits=logits)
  assert prob.argmax() == (3 if clear_leader else 2)
  assert np.isclose(prob.sum(), 1) and row["changed"]
  assert draws == requested and batches == stages
  assert row["rollouts"] == sum(stages) <= 32
  assert row["pool_size"] == row["attempts"] == sum(draws)
  assert row["worlds"] == (4 if len(stages) == 1 and mode != "fixed" else sum(draws))
  assert not policy.summary()["stratified_searches"]
  if len(draws) == 2:
    assert np.count_nonzero(prob) == 2


def test_adaptive_budget_handles_incomplete_world_pool_without_extra_sampling():
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  draw = Mock(spec=[], return_value=search.WorldSample([0, 1], 8, 6, 0))
  policy = search.SearchPolicy(
    UniformPolicy(),
    belief=draw,
    world_budget="prune-reallocate",
    worlds=8,
    max_candidates=4,
    rollouts=32,
    batch_size=3,
    prior_floor=0,
  )
  with patch.object(
    policy, "_rollout", side_effect=lambda state, games, forced, rng: np.zeros(len(games))
  ):
    _, row = policy.distribution(state, np.random.default_rng(0))
  draw.assert_called_once()
  assert (row["rollouts"], row["worlds"], row["unsolved"]) == (8, 2, 6)
  with pytest.raises(ValueError, match="world budget"):
    search.SearchPolicy(UniformPolicy(), world_budget="typo")


def test_greedy_plays_the_maximum_of_the_final_policy_after_search_changes_the_favorite():
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  prior = np.zeros(len(state.step_actions))
  prior[:2] = [0.999, 0.001]
  log_prior = np.log(prior, where=prior > 0, out=np.full_like(prior, -np.inf))
  policy = search.SearchPolicy(
    UniformPolicy(),
    greedy=True,
    worlds=1,
    rollouts=2,
    max_candidates=2,
    belief=lambda state, count, rng: search.WorldSample([0], 1, 0, 0),
  )
  # 网络偏好第一手，推演后第二手更好；选择时直接映射回裁判动作编号。
  with (
    patch.object(policy, "_root", return_value=(log_prior, np.zeros_like(prior))),
    patch.object(policy, "_rollout", return_value=np.array([-1.0, 1.0])),
  ):
    rng = Mock(spec=[])
    probabilities, _ = policy.distribution(state, rng)
    assert prior.argmax() == 0 and probabilities.argmax() == 1
    assert policy.choose(state, rng) == state.step_actions[probabilities.argmax()]


def test_prior_floor_is_opt_in(monkeypatch):
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  logits = np.full(len(state.step_actions), -12.0)
  logits[0] = 0.0
  for argv, expected in [([], 16), (["--prior-floor", "0.01"], 1)]:
    policy = _cli_policy(monkeypatch, argv)["search"]
    policy.belief = lambda *_: search.WorldSample([], 0, 0, 0)
    _, info = policy.distribution(state, None, root_logits=logits)
    assert info["candidates"] == min(expected, len(logits))


def test_greedy_rollout_does_not_repeat_the_same_world():
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  policy = search.SearchPolicy(
    UniformPolicy(),
    worlds=3,
    max_candidates=2,
    rollouts=32,
    depth=3,
    greedy=True,
    prior_floor=0,
  )
  worlds = search.sample_worlds(state, 3, np.random.default_rng(7))
  policy.belief = lambda *_: worlds
  # 固定世界后，根节点和续走都不应再向随机数生成器索取动作噪声。
  assert policy.choose(state, None) in state.step_actions
  assert policy.statistics[-1]["rollouts"] == 6


def test_search_weight_uses_dispersion_between_candidate_means():
  q = np.array([-0.02, 0.02])
  assert search._search_weight(q, 1, 0) == 1
  assert search._search_weight(np.zeros(3), 1, 0.0004) == 0.5
  assert search._search_weight(q, 1, 0.0004) == pytest.approx(1)
  assert 1 < search._search_weight(4 * q, 1, 0.0004) < 2
  assert search._search_weight(1 + q, 1, 0.0004) == pytest.approx(1)


def test_rule_sampler_reaches_every_completion_of_a_small_inventory_problem():
  layouts = np.asarray(judge.random_layouts(73))
  slots = [np.flatnonzero(layouts[1] == k)[0] for k in range(1, 5)]
  domains = [1 << int(k) for k in layouts.flat]
  allowed = [(1, 2), (2, 3, 4), (2, 3, 4), (1, 3, 4)]
  for slot, kinds in zip(slots, allowed):
    domains[LAYOUT_SIZE + slot] = sum(1 << k for k in kinds)
  initial = search._initial_assignment(search.Constraints(0, layouts[0], domains))
  expected = {s for s in permutations(range(1, 5)) if all(k in d for k, d in zip(s, allowed))}
  rng = np.random.default_rng(121024)
  observed = {tuple(search._sample_layout(initial, rng, None)[1, slots]) for _ in range(128)}
  assert len(expected) == 6
  assert observed == expected


@pytest.mark.parametrize("length", [0, 1, search.MAX_HISTORY, search.MAX_HISTORY + 1])
def test_replay_checks_each_history_chunk_and_final_view(length):
  rng = np.random.default_rng(40)
  game = judge.game_from_layouts(judge.random_layouts(8), direction=-1, allow_pass=True)
  for _ in range(length):
    game.step(int(rng.choice(game.legal_actions())))
  state = search.information_state(game, 8)
  truth = judge.record(game)["layouts"]
  with patch.object(judge, "observe_for", wraps=judge.observe_for) as observe:
    assert search.replay_world(state, truth) is not None
    assert observe.call_count == max(1, (length + search.MAX_HISTORY - 1) // search.MAX_HISTORY)
  for index in {0, length - 1} if length else []:
    events = state.events.copy()
    events[index, 3] += 1
    assert search.replay_world(replace(state, events=events), truth) is None
  final = deepcopy(state.final)
  final["capture_counts"][0] += 1
  assert search.replay_world(replace(state, final=final), truth) is None


def test_exchange_trigger_uses_recent_battles_and_legal_recapture():
  events = np.zeros((5, 4, 10), dtype=int)
  events[:, -1, 2] = 5
  events[:3, -1, 3] = 1
  events[3:, -3:-1, 3] = 1
  cells = np.zeros((5, search.CELLS, 8), dtype=int)
  cells[:, 5, 1] = [1, 2, -1, 0, 0]
  info = np.zeros((5, 12), dtype=int)
  info[:, 3] = [0, 0, 0, 1, 2]
  rows = dict(history=events, cells=cells, **{"global": info})
  ids = np.array([2 * search.CELLS + 5, 5, 5, 6, 7])
  np.testing.assert_array_equal(
    search._ongoing_exchanges(rows, ids, np.arange(6)), [True, False, False, True, False]
  )


@pytest.mark.parametrize("direction", [-1, 1])
def test_only_selected_rollout_gets_extra_plies(monkeypatch, direction):
  class PlyValue(UniformPolicy):
    history_length = 1

    def predict(self, observation, ids, offsets):
      assert observation["history"].shape[1] == 1
      padded, logits, _ = super().predict(observation, ids, offsets)
      return padded, logits, observation["global"][:, 2].astype(float) / 100

  game = judge.game_from_layouts(judge.random_layouts(8), direction=direction)
  state = search.information_state(game, 8)
  kwargs = dict(rollout_temperature=0.0)
  rng = np.random.default_rng(12)
  forced = state.step_actions[:2]

  def values(depth, extension):
    p = search.SearchPolicy(PlyValue(), depth=depth, exchange_extension=extension, **kwargs)
    return p._rollout(state, [game, game], forced, rng)

  shallow, deep = values(2, 0), values(6, 0)

  def select_second(rows, ids, offsets):
    assert rows["history"].shape[1] == SEATS
    return np.array([False, True])

  monkeypatch.setattr(search, "_ongoing_exchanges", select_second)
  np.testing.assert_allclose(values(2, 4), [shallow[0], deep[1]])
  assert abs(deep[1]) > abs(shallow[1])


def test_quiet_skip_keeps_the_prior_and_active_combat_still_searches():
  game = judge.game_from_layouts(judge.random_layouts(7), direction=-1)
  state = search.information_state(game, 8)
  moves = state.model_actions
  empty = np.flatnonzero(state.observation["cells"][moves % search.CELLS, 1] < 0)
  logits = np.full(len(moves), -25.0)
  logits[empty[:2]] = [2.0, 0.0]
  p = search.SearchPolicy(UniformPolicy(), depth=1, worlds=1, rollouts=2, quiet_prior_threshold=0.7)
  rng = np.random.default_rng(7)
  probs, row = p.distribution(state, rng, root_logits=logits)
  assert row["quiet_skip"] and not row["searched"]
  np.testing.assert_allclose(probs, np.exp(logits) / np.exp(logits).sum())
  # 保持走法和可见盘面不变，仅把近一轮改成刚有交战，用空世界检测是否进入采样。
  p.belief = lambda *args: search.WorldSample([], 1, 0, 1)
  _, row = p.distribution(replace(state, actions=np.zeros(4)), rng, root_logits=logits)
  assert row["worlds"] == 0 and "quiet_skip" not in row


def test_batch_from_games_copies_arbitrary_positions():
  games = [game for game, _ in zip(random_positions([4], rate=0.3), range(3))]
  games = [judge.replay(**judge.record(game)) for game, _ in games]
  batch = judge.batch_from_games(games)
  ids, offsets = batch.legal_actions()
  for index, game in enumerate(games):
    assert np.array_equal(ids[offsets[index] : offsets[index + 1]], game.legal_actions())
  plies = [game.ply for game in games]
  batch.step(np.array([ids[offset] for offset in offsets[:-1]], dtype=np.int32))
  assert [game.ply for game in games] == plies
  with pytest.raises(ValueError):
    judge.batch_from_games(
      [judge.game_from_layouts(judge.random_layouts(0), allow_pass=True), games[0]]
    )


def test_search_policy_plays_legal_moves_and_reports_its_cost():
  policy = search.SearchPolicy(
    UniformPolicy(), rollouts=8, depth=3, worlds=2, max_candidates=4, prior_floor=0.0
  )
  winner, record = play_game(policy, UniformPolicy(), layout_seed=5, move_seed=6, allow_pass=True)
  assert winner in (-1, 0, 1)
  summary = policy.summary()
  assert summary["searched"] > 0 and summary["no_world"] == 0
  assert summary["rollouts_per_search"] == 8
  replayed = judge.replay(
    **{**record, "layouts": np.asarray(record["layouts"]), "actions": np.asarray(record["actions"])}
  )
  assert replayed.done


def test_terminal_rollouts_are_scored_for_the_searching_team():
  policy = search.SearchPolicy(UniformPolicy(), rollouts=4, depth=2000, worlds=1)
  game, rng = next(random_positions([9], rate=0.05))
  state = search.information_state(game, 8)
  world = judge.replay(**judge.record(game))
  values = policy._rollout(state, [world, world], state.step_actions[:2], rng)
  assert set(values) <= {-1.0, 0.0, 1.0}


def test_batched_counterclockwise_inputs_match_the_single_game_adapter():
  rng = np.random.default_rng(11)
  games = []
  for seed in range(4):
    game = judge.game_from_layouts(
      judge.random_layouts(seed), first=seed, direction=-1, allow_pass=True
    )
    for _ in range(30 + 20 * seed):
      game.step(int(rng.choice(game.legal_actions())))
    games.append(game)
  batch = judge.batch_from_games(games)
  observation = batch.observe(history_limit=16, canonical=True)
  ids, offsets = batch.legal_actions(canonical=True)
  mirrored, model_ids = four_dark_batch_policy_inputs(observation, ids, -1)
  for row, game in enumerate(games):
    view, model_actions, step_actions = four_dark_policy_inputs(game, 16)
    for key in view:
      assert np.array_equal(mirrored[key][row], view[key]), key
    span = slice(offsets[row], offsets[row + 1])
    order = np.argsort(model_ids[span])
    assert np.array_equal(model_ids[span][order], model_actions)
    assert np.array_equal(ids[span][order], step_actions)
  same, same_ids = four_dark_batch_policy_inputs(observation, ids, 1)
  assert same is observation and same_ids is ids


def test_search_policy_plays_counterclockwise_games():
  policy = search.SearchPolicy(
    UniformPolicy(), rollouts=8, depth=3, worlds=2, max_candidates=4, prior_floor=0.0
  )
  winner, record = play_game(
    policy, UniformPolicy(), layout_seed=8, move_seed=9, allow_pass=True, direction=-1
  )
  assert record["direction"] == -1 and winner in (-1, 0, 1)
  summary = policy.summary()
  assert summary["searched"] > 0 and summary["no_world"] == 0


def test_workbench_analysis_uses_the_search_distribution_in_live_and_reported_games():
  from utils.web_session import FourDarkSession, MoveReport, ReportedOpening

  searcher = search.SearchPolicy(
    UniformPolicy(), rollouts=8, depth=2, worlds=2, max_candidates=4, prior_floor=0.0
  )
  rng = np.random.default_rng(3)
  layouts = judge.random_layouts(12)
  live = judge.game_from_layouts(layouts, first=1, direction=-1, allow_pass=True)
  opening = ReportedOpening(layouts[1].tolist(), 1, 1, -1)
  reported = FourDarkSession("r", opening.start(), "external", 1, (None, None), 0.0, rng)
  reported.reported_opening = opening
  for _ in range(4 * 6):
    action = int(rng.choice(live.legal_actions()))
    live.step(action)
    event = judge.observe_for(live, 1, history_limit=1)["history"][0]
    flags = tuple(int(cell) for cell in event[4:8])
    reported.report(MoveReport(action, int(event[3]), flags, False, int(event[8]), None))
  assert live.turn == reported.game.turn == 1

  session = FourDarkSession("l", live, "watch", 0, ("m", "m"), 0.0, rng)
  for current in (session, reported):
    view, model_actions, actions = four_dark_policy_inputs(current.game, searcher.history_length)
    state = current._information_state(view, model_actions, actions)
    expected, _ = searcher.distribution(state, deepcopy(current.rng))
    with patch.object(searcher.policy, "predict", wraps=searcher.policy.predict) as predict:
      result = current.analysis(searcher)
    # rollout 都在强制首步之后；当前手数只应出现在网页读取胜率的那一次前向。
    root_calls = sum(
      np.any(call.args[0]["global"][..., 2] == current.game.ply) for call in predict.call_args_list
    )
    assert root_calls == 1
    np.testing.assert_array_equal(current.decision.probabilities, expected)
    assert result["search"]["searched"] and result["search"]["rollouts"] == 8
    assert abs(sum(current.decision.probabilities) - 1) < 1e-9
    assert np.count_nonzero(current.decision.probabilities) <= 4
    assert result["moves"][0]["probability"] == max(current.decision.probabilities)


def _capture_scores(owners, padded):
  """给吃子的走法加分，让模拟里真的发生交手。"""
  target = np.where((padded >= 0) & (padded < CELLS * CELLS), padded % CELLS, 0)
  taken = np.take_along_axis(owners, target, axis=1) > 0
  return np.where(padded >= 0, taken * 4.0, -np.inf).astype(np.float32)


class CapturePolicy(UniformPolicy):
  """优先吃子，并记下每次推理拿到的候选集。"""

  def __init__(self):
    self.seen = []

  def predict(self, observation, ids, offsets):
    padded = pad_legal(ids, offsets)
    self.seen.append(np.asarray(observation["piece_support"]).copy())
    logits = _capture_scores(observation["cells"][..., 1], padded)
    return padded, logits, np.zeros((len(padded), 3), dtype=np.float32)


def _same_line(game):
  """按 CapturePolicy 的口径选同一手，让平行重放跟住模拟的那条线。"""
  ids = np.asarray(game.legal_actions(canonical=True))
  padded = pad_legal(ids, np.array([0, len(ids)]))
  owners = game.observe(history_limit=0, canonical=True)["cells"][None, :, 1]
  return int(padded[0, int(_capture_scores(owners, padded)[0].argmax())])


def _oracle_trace(state, revealed, depth):
  """在同一个采样世界上续走，逐步取出推理拿到的候选集与那一步的真实占位。"""

  def draw():
    return search.sample_worlds(state, 1, np.random.default_rng(99)).games[0]

  world, mirror = draw(), draw()
  forced = np.asarray([state.step_actions[0]], dtype=np.int32)
  policy = CapturePolicy()
  extra = {} if revealed is None else {"revealed": np.array([True])}
  search.SearchPolicy(policy, depth=depth, rollout_temperature=0.0)._rollout(
    state, [world], forced, np.random.default_rng(1), **extra
  )
  mirror.step(int(forced[0]), canonical=True)
  steps = []
  for support in policy.seen:
    if mirror.done:
      break
    view = judge.observe_for(mirror, state.seat)
    steps.append((int(mirror.turn), view["cells"][:, 1].copy(), view["cells"][:, 2].copy()))
    mirror.step(_same_line(mirror), canonical=True)
  return steps, [support[0] for support in policy.seen]


@pytest.mark.parametrize("direction", (1, -1))
@pytest.mark.parametrize(("seed", "plies"), ((3, 8), (11, 60), (17, 200)))
def test_opponent_oracle_shows_this_seat_only_to_the_other_team(direction, seed, plies):
  """开挂的那一行里，对手看清本席每一枚在场的子，别的格一位不动。

  被吃掉的格要随占位核销，队友和对家自己的候选集都不许沾。
  """
  game = judge.game_from_layouts(judge.random_layouts(seed), first=0, direction=direction)
  state = search.information_state(game, plies)
  steps, plain = _oracle_trace(state, None, 16)
  _, shown = _oracle_trace(state, True, 16)
  assert len(steps) >= 4

  held = []
  for (actor, owners, kinds), before, after in zip(steps, plain, shown):
    model = four_dark_model_cells(actor, direction)
    mine = np.flatnonzero(owners == state.seat)
    held.append(len(mine))
    opposing = actor % 2 != state.seat % 2
    revealed = set(model[mine].tolist()) if opposing else set()
    if opposing:
      truth = np.uint16(1) << kinds[mine].astype(np.uint16)
      assert np.array_equal(after[model[mine]], truth)
    assert set(np.flatnonzero(before != after).tolist()) <= revealed
  # 这条线上本席确实被吃掉过子，上面的核销不是空跑。
  assert min(held) < held[0]


def test_opponent_oracle_leaves_the_search_untouched_until_it_is_turned_on():
  """默认不开挂时搜索走的还是原来那条路，比率越界直接拒绝。"""
  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  options = dict(worlds=4, rollouts=16, depth=6, max_candidates=3)
  plain, _ = search.SearchPolicy(UniformPolicy(), **options).distribution(
    state, np.random.default_rng(11)
  )
  idle, _ = search.SearchPolicy(UniformPolicy(), opponent_oracle=0.0, **options).distribution(
    state, np.random.default_rng(11)
  )
  assert np.array_equal(plain, idle)
  with pytest.raises(ValueError, match="opponent oracle"):
    search.SearchPolicy(UniformPolicy(), opponent_oracle=1.5)
  with pytest.raises(ValueError, match="opponent oracle"):
    search.SearchPolicy(UniformPolicy(), opponent_oracle=-0.1)


def test_opponent_oracle_marks_whole_worlds_so_candidates_stay_paired():
  """开挂按世界定而不是按行抽，每个候选拿到的是同一组世界、同一组标记。"""
  assert search._oracle_flags(16, 0) is None
  assert search._oracle_flags(4, 0.1) is None
  assert np.array_equal(np.flatnonzero(search._oracle_flags(16, 0.25)), [0, 4, 8, 12])
  assert search._oracle_flags(16, 1.0).all()

  state = search.information_state(judge.game_from_layouts(judge.random_layouts(2)), 8)
  policy = search.SearchPolicy(
    UniformPolicy(), worlds=4, rollouts=12, depth=2, max_candidates=3, opponent_oracle=0.5
  )
  seen = []

  def record(state, games, forced, rng, *, revealed=None):
    seen.append(revealed)
    return np.zeros(len(games))

  with patch.object(policy, "_rollout", record):
    policy.distribution(state, np.random.default_rng(5))
  marks = np.concatenate(seen)
  assert marks.dtype == bool and marks.any() and not marks.all()
  # 每个候选拿到的标记逐位相同，成对分差里没有混进开挂与否的差别。
  per_candidate = marks.reshape(3, -1)
  assert np.array_equal(per_candidate[0], per_candidate[1])
  assert np.array_equal(per_candidate[0], per_candidate[2])


def test_recorded_candidate_values_line_up_with_the_returned_distribution():
  """诊断开关打开后，记下的候选估值要和真正返回的分布对得上，关着时一个字段都不留。"""
  game, rng = next(random_positions([40], rate=0.4))
  state = search.information_state(game, 8)

  quiet = search.SearchPolicy(UniformPolicy(), rollouts=8, depth=3, worlds=2, max_candidates=4)
  quiet.distribution(state, np.random.default_rng(3))
  assert all("candidate_value" not in row for row in quiet.statistics)

  loud = search.SearchPolicy(
    UniformPolicy(), rollouts=8, depth=3, worlds=2, max_candidates=4, record_values=True
  )
  probabilities, record = loud.distribution(state, np.random.default_rng(3))
  if not record.get("searched"):
    pytest.skip("这个局面没走到搜索")
  index = record["candidate_index"]
  # 返回的分布只在候选上有质量，而且就是记下来的那一份后验。
  assert np.flatnonzero(probabilities).tolist() == sorted(index.tolist())
  assert np.allclose(probabilities[index], record["candidate_posterior"])
  # 估值与后验同长，且 changed 说的就是后验首选换没换。
  assert len(record["candidate_value"]) == len(index)
  assert np.isclose(record["value_spread"], np.ptp(record["candidate_value"]))


def test_staged_network_kl_interpolates_between_two_plateaus():
  """按存子数调信赖域：两端各是一段平台，中间按对数插值。"""

  def kl(pieces):
    return search.staged_network_kl(pieces, 0.05, 0.6, 49, 42)

  # 关着的时候原样返回，和这条曲线的参数无关。
  assert search.staged_network_kl(50, 0.05, 0.0, 49, 42) == 0.05
  assert search.staged_network_kl(2, 0.05, 0.0, 49, 42) == 0.05
  # 满员一侧的平台：开局数十手几乎不掉子，这一段一直是满员系数。
  assert kl(50) == pytest.approx(0.6)
  assert kl(49) == pytest.approx(0.6)
  # 残局一侧的平台：42 枚往下一直是 network_kl，和不开曲线时相同。
  assert kl(42) == pytest.approx(0.05)
  assert kl(20) == pytest.approx(0.05)
  assert kl(0) == pytest.approx(0.05)
  # 中间严格单调下降；对数插值意味着每少一枚，系数乘同一个比例。
  middle = [kl(p) for p in range(49, 41, -1)]
  assert all(a > b for a, b in zip(middle, middle[1:]))
  ratios = [b / a for a, b in zip(middle, middle[1:])]
  assert all(r == pytest.approx(ratios[0]) for r in ratios)


def test_staged_network_kl_defaults_leave_the_opening_to_the_network():
  """默认平台是按 200 局自对弈定的：满员那一段只管开局，之后很快回到 network_kl。"""
  policy = search.SearchPolicy(
    UniformPolicy(), rollouts=8, depth=3, worlds=2, max_candidates=4, crowded_network_kl=0.6
  )
  assert (policy.crowded_pieces, policy.settled_pieces) == (49, 42)
  # 开局两家敌席满员 50 枚，落在满员平台上。
  full = 2 * sum(INVENTORY)
  assert search.staged_network_kl(full, 0.05, 0.6, 49, 42) == pytest.approx(0.6)
  # 存子掉到 42 枚（约第 150 手）就已经回到默认系数。
  assert search.staged_network_kl(42, 0.05, 0.6, 49, 42) == pytest.approx(0.05)


def test_enemy_pieces_counts_only_the_two_opposing_seats():
  """敌方存子按席位奇偶数，队友和本席都不算；固定一席看，只会减不会增。"""
  game = judge.game_from_layouts(judge.random_layouts(5), first=0)
  full = 2 * sum(INVENTORY)
  assert search.enemy_pieces(search.information_state(game, 8)) == full

  rng = np.random.default_rng(11)
  counts = []
  while not game.done and len(counts) < 25:
    if game.turn == 0:
      counts.append(search.enemy_pieces(search.information_state(game, 8)))
    game.step(int(rng.choice(game.legal_actions())))
  # 同一视角下敌方存子单调不增，且不会越过满员。
  assert counts[0] == full
  assert all(a >= b for a, b in zip(counts, counts[1:]))
  assert all(0 <= n <= full for n in counts)


def test_search_policy_uses_the_staged_coefficient_at_full_strength():
  """开着曲线时，满盘那一步用的是满员系数，而且记进了这一步的记录。"""
  game, rng = next(random_positions([41], rate=0.4))
  state = search.information_state(game, 8)
  options = dict(rollouts=8, depth=3, worlds=2, max_candidates=4)

  staged = search.SearchPolicy(UniformPolicy(), crowded_network_kl=0.6, **options)
  staged.distribution(state, np.random.default_rng(3))
  record = staged.statistics[-1]
  pieces = search.enemy_pieces(state)
  assert record["enemy_pieces"] == pieces
  assert record["network_kl"] == pytest.approx(search.staged_network_kl(pieces, 0.05, 0.6, 49, 42))

  # 关着的时候记录里不写这两项，行为也和原来一样。
  fixed = search.SearchPolicy(UniformPolicy(), **options)
  fixed.distribution(state, np.random.default_rng(3))
  assert "enemy_pieces" not in fixed.statistics[-1]


def test_search_policy_rejects_an_unusable_staged_curve():
  """两端都要取对数，所以残局那一端必须是正的；平台次序也得对。"""
  options = dict(rollouts=8, depth=3, worlds=2, max_candidates=4)
  with pytest.raises(ValueError, match="settled end"):
    search.SearchPolicy(UniformPolicy(), network_kl=0.0, crowded_network_kl=0.6, **options)
  with pytest.raises(ValueError, match="crowded_pieces"):
    search.SearchPolicy(
      UniformPolicy(), crowded_network_kl=0.6, crowded_pieces=42, settled_pieces=49, **options
    )
  with pytest.raises(ValueError, match="crowded network KL"):
    search.SearchPolicy(UniformPolicy(), crowded_network_kl=-1.0, **options)
