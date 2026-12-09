from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from junqi import INVENTORY, KINDS, LAYOUT_SIZE, SEATS, Kind, judge, search
from junqi.agent import four_dark_batch_policy_inputs, four_dark_policy_inputs, pad_legal
from junqi.arena import play_game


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
