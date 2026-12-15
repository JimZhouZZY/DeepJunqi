"""Check referee privacy, canonical analysis, and browser request validation."""

import json
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import MagicMock, patch

import numpy as np

from junqi import (
  CELLS,
  FOUR_DARK_LENGTH_LIMIT,
  LAYOUT_SIZE,
  PASS_ACTION,
  PASS_LIMIT,
  QUIET_LIMIT,
  SEATS,
  Game,
  Outcome,
  board,
  judge,
  transform_action,
)
from junqi.agent import make_policy
from utils.web import Handler
from utils.web_session import (
  FourDarkSession,
  RequestError,
  Scenario,
  TwoDarkSession,
  Workbench,
  load_scenarios,
)


class RankedPolicy:
  history_length = 5

  def predict(self, view, actions, offsets):
    self.view = view
    self.actions = actions
    self.offsets = offsets
    logits = np.arange(len(actions)) / len(actions)
    return actions[None, :], logits[None, :], np.log([[0.2, 0.1, 0.7]])


class ScenarioTests(unittest.TestCase):
  def setUp(self):
    self.first = 3
    game = Game(73, first=self.first)
    record = judge.record(game)
    self.record = {**record, "layouts": record["layouts"].tolist(), "actions": []}
    # Deliberately record the checkpoint's lowest-ranked legal action.
    canonical = game.legal_actions(canonical=True)
    self.absolute = transform_action(int(canonical[0]), game.turn)
    self.expected = transform_action(int(canonical[1]), game.turn)
    game.step(self.absolute)
    self.record["actions"] = [self.absolute, int(game.legal_actions()[0])]
    self.record["metadata"] = {
      "id": "opening",
      "title": "开局走法",
      "target_ply": 0,
      "category": "开局",
      "review_question": "下一步怎么走？",
      "expected_actions": [self.expected],
    }
    self.policy = RankedPolicy()
    self.app = Workbench(
      [("model-1", "测试策略", self.policy)], scenarios=[Scenario.from_record(self.record)]
    )

  def test_scenario_preserves_recorded_elimination_timing(self):
    for immediate, last_flag_draw, direction in ((False, True, -1), (True, False, 1)):
      with self.subTest(immediate=immediate, last_flag_draw=last_flag_draw, direction=direction):
        record = {
          **self.record,
          "immediate_no_move_elimination": immediate,
          "last_flag_draw": last_flag_draw,
          "direction": direction,
          "actions": [self.absolute],
        }
        scenario = Scenario.from_record(record)
        self.assertIs(scenario.immediate_no_move_elimination, immediate)
        for ply in range(len(record["actions"]) + 1):
          game = scenario.game_at(ply)
          self.assertIs(judge.record(game)["immediate_no_move_elimination"], immediate)
          self.assertIs(judge.record(game)["last_flag_draw"], last_flag_draw)
          self.assertEqual(game.direction, direction)
        self.assertEqual(scenario.game_at(1).turn, (self.first + direction) % SEATS)
    legacy = {
      key: value
      for key, value in self.record.items()
      if key not in ("immediate_no_move_elimination", "last_flag_draw")
    }
    self.assertIs(Scenario.from_record(legacy).immediate_no_move_elimination, False)
    self.assertIs(Scenario.from_record(legacy).last_flag_draw, False)
    for field in ("immediate_no_move_elimination", "last_flag_draw"):
      for invalid in (None, 0, 1, "false"):
        with self.subTest(field=field, invalid=invalid):
          with self.assertRaisesRegex(ValueError, f"{field} must be a boolean"):
            Scenario.from_record({**self.record, field: invalid})

  def test_frames_and_analysis_use_replayed_information_state(self):
    self.assertEqual(self.app.config["scenarios"][0]["id"], "opening")
    catalog = self.app.scenario_frames("opening")
    self.assertEqual(catalog["metadata"]["target_ply"], 0)
    frames = catalog["frames"]
    self.assertEqual([frame["ply"] for frame in frames], [0, 1, 2])
    self.assertNotIn("layouts", catalog)
    for index, frame in enumerate(frames):
      game = judge.replay(
        layouts=self.record["layouts"],
        first=self.first,
        actions=self.record["actions"][:index],
        immediate_no_move_elimination=self.record["immediate_no_move_elimination"],
        last_flag_draw=self.record["last_flag_draw"],
      )
      self.assertEqual(frame["legal"], [])
      self.assertNotIn("max_plies", frame)
      self.assertEqual(frame["terminal_reason"], game.status()["terminal_reason"])
      self.assertEqual(frame["elimination_reasons"], game.status()["elimination_reasons"])
      self.assertEqual(
        frame["history"], game.observe(history_limit=min(index, 1))["history"].tolist()
      )
      self.assertTrue(np.all(np.asarray(frame["cells"])[:, 2] == -1))
      result = self.app.scenario_analysis("opening", {"ply": index, "model": "model-1"})
      self.assertEqual(result["seat"], game.turn)
      np.testing.assert_array_equal(
        self.policy.view["cells"], game.observe(canonical=True)["cells"]
      )
      np.testing.assert_array_equal(
        self.policy.view["history"],
        game.observe(history_limit=self.policy.history_length, canonical=True)["history"],
      )
      self.assertTrue(all(move["action"] in game.legal_actions() for move in result["moves"]))
      if index == 0:
        self.assertEqual(result["recorded_move"]["action"], self.absolute)
        self.assertEqual(result["recorded_move"]["rank"], len(game.legal_actions()))
        self.assertGreater(result["recorded_move"]["probability"], 0)
        expected = result["expected_moves"][0]
        self.assertEqual(expected["action"], self.expected)
        self.assertEqual(expected["rank"], len(game.legal_actions()) - 1)
        self.assertGreater(expected["probability"], result["recorded_move"]["probability"])
        self.assertTrue(all(move["action"] != self.expected for move in result["moves"]))
      elif index == 2:
        self.assertNotIn("recorded_move", result)
      if index != 0:
        self.assertNotIn("expected_moves", result)
    self.assertFalse(self.app.sessions)

  def test_catalog_loads_one_or_many_and_rejects_illegal_moves(self):
    with TemporaryDirectory() as directory:
      one = Path(directory) / "one.json"
      many = Path(directory) / "many.json"
      one.write_text(json.dumps(self.record), encoding="utf-8")
      another = {**self.record, "metadata": {**self.record["metadata"], "id": "another"}}
      many.write_text(json.dumps([another]), encoding="utf-8")
      self.assertEqual(
        [scenario.metadata["id"] for scenario in load_scenarios([one, many])],
        ["opening", "another"],
      )
    for invalid in (
      {**self.record, "actions": [0]},
      {**self.record, "metadata": {**self.record["metadata"], "expected_actions": [0]}},
    ):
      with self.assertRaises(ValueError):
        Scenario.from_record(invalid)
    for options in ({"ply": 3, "model": "model-1"}, {"ply": 0, "model": "unknown"}):
      with self.assertRaises(RequestError):
        self.app.scenario_analysis("opening", options)

  def test_recorded_pass_requires_rule_flag_and_has_analysis(self):
    record = {
      **self.record,
      "actions": [PASS_ACTION],
      "metadata": {**self.record["metadata"], "expected_actions": [PASS_ACTION]},
    }
    with self.assertRaises(ValueError):
      Scenario.from_record({**record, "allow_pass": False})
    scenario = Scenario.from_record({**record, "allow_pass": True})
    app = Workbench([("model-1", "测试策略", self.policy)], scenarios=[scenario])
    before, after = app.scenario_frames("opening")["frames"]
    self.assertEqual(after["history"][0][:4], [self.first, -1, -1, 0])
    self.assertEqual(after["pass_remaining"][self.first], before["pass_remaining"][self.first] - 1)
    result = app.scenario_analysis("opening", {"ply": 0, "model": "model-1"})
    self.assertEqual(result["recorded_move"], result["expected_moves"][0])
    self.assertEqual(result["recorded_move"]["action"], PASS_ACTION)


class TwoDarkWorkbenchTests(unittest.TestCase):
  def test_manual_restart_restores_the_opening_and_discards_previous_moves(self):
    with TemporaryDirectory() as directory:
      game = TwoDarkSession(session_dir=Path(directory))
      opening = game.state()
      board = game.board.copy()
      source, target = next(
        divmod(action, 60)
        for action in opening["legal_actions"]
        if opening["cells"][action % 60]["owner"] is None
      )
      game.commit(source, target, 0)
      self.assertEqual(game.request("restart", {}), opening)
      self.assertEqual(game.board, board)
      self.assertEqual(game.request("restart", {}), opening)
      with self.assertRaises(ValueError):
        game.undo()

  def test_rejected_setup_swap_keeps_the_previous_setup(self):
    with TemporaryDirectory() as directory:
      game = TwoDarkSession(session_dir=Path(directory))
      opening = game.state()
      own = [cell for cell in opening["cells"] if cell["owner"] == 0]
      flag = next(cell["position"] for cell in own if cell["type"] == 3)
      front = {}
      for cell in own:
        if cell["type"] not in (1, 3) and cell["position"] // 5 >= 2:
          front.setdefault(cell["type"], cell["position"])
      first, second = list(front.values())[:2]

      # The flag may only stand in a headquarters; the referee refuses this setup.
      with self.assertRaises(ValueError):
        game.request("swap", {"from": flag, "to": first})
      self.assertEqual(game.state(), opening)
      swapped = game.request("swap", {"from": first, "to": second})
      self.assertNotEqual(swapped["my_setup"], opening["my_setup"])

  def test_live_reuses_both_setups_after_changing_seats(self):
    app = Workbench([])
    seats = [{"human": True}] * 2
    preview = app.two_dark_request("live", {"players": seats})
    active = app.two_dark_request(
      "live",
      {"players": [seats[0], {"human": False, "model": "random"}], "opening_id": preview["id"]},
    )
    before, after = (app.two_games[state["id"]] for state in (preview, active))
    self.assertEqual((before.red_setup, before.black_setup), (after.red_setup, after.black_setup))
    with self.assertRaises(RequestError):
      app.two_dark_request("live", {"players": seats, "opening_id": "missing"})

    with patch("utils.web_session.default_setups", side_effect=AssertionError("意外重新抽阵")):
      for _ in range(3):
        game = app.two_games[active["id"]]
        game.play(game._legal_actions()[0])
        self.assertEqual(game.at_ply(0).board, before.board)
        active = app.two_dark_request(active["id"] + "/restart", {"players": seats})
        self.assertEqual(active["ply"], 0)
        self.assertEqual(app.two_games[active["id"]].board, before.board)

  def test_strong_seats_play_the_teachers_best_move_in_both_orientations(self):
    app = Workbench([])
    start = app.two_dark_request("live", {"players": [{"model": "strong", "human": False}] * 2})
    game = app.two_games[start["id"]]
    for ply in range(2):
      legal = game._legal_actions()
      analysis = game.live_request("suggest", {"count": len(legal)})
      moves = analysis["suggestions"]
      self.assertIsNone(analysis["value"])
      self.assertAlmostEqual(sum(m["probability"] for m in moves), 1, places=5)
      self.assertGreater(moves[0]["probability"], moves[-1]["probability"])
      state = game.live_request("advance", {"ply": ply})
      self.assertEqual(
        [state["history"][-1][k] for k in ("from", "to")], [moves[0][k] for k in ("from", "to")]
      )

  def test_two_dark_sampling_uses_the_full_policy_distribution(self):
    app = Workbench([])
    players = [{"model": "strong", "human": False}] * 2
    opening = app.two_dark_request("live", {"players": players})
    for temperature in (1, 0.5):
      with self.subTest(temperature=temperature):
        state = app.two_dark_request(
          "live", {"opening_id": opening["id"], "players": players, "temperature": temperature}
        )
        game = app.two_games[state["id"]]
        moves = game.suggest(len(state["legal_actions"]))["suggestions"]
        weights = np.array([move["probability"] for move in moves]) ** (1 / temperature)
        with patch("utils.web_session.np.random.default_rng") as rng:
          choose = rng.return_value.choice
          choose.return_value = len(moves) - 1
          after = game.live_request("advance", {"ply": 0})
          np.testing.assert_allclose(choose.call_args.kwargs["p"], weights / weights.sum())
        self.assertEqual(
          [after["history"][0][k] for k in ("from", "to")], [moves[-1][k] for k in ("from", "to")]
        )

  def test_live_game_replays_native_battles_and_rejects_out_of_turn_moves(self):
    app = Workbench([])
    players = [{"human": True, "model": "random"}, {"human": False, "model": "random"}]
    start = app.two_dark_request("live", {"players": players})
    self.assertEqual(start["players"][0], {"human": True, "model": None})
    self.assertFalse(app.two_dark_request(start["id"] + "/suggest", {})["available"])
    game = app.two_games[start["id"]]
    referee = judge.two_dark.Environment()
    referee.reset(game.red_setup, game.black_setup)
    opening = game.state()
    for ply in range(16):
      frame = game.state()
      if frame["done"]:
        break
      own = frame["current_player"] == judge.two_dark.RED
      action = frame["legal_actions"][0]
      with self.assertRaises(RequestError):
        wrong = "advance" if own else "move"
        app.two_dark_request(start["id"] + "/" + wrong, {"action": action, "ply": ply})
      op = "move" if own else "advance"
      after = app.two_dark_request(start["id"] + "/" + op, {"action": action, "ply": ply})
      event = after["history"][-1]
      self.assertEqual(event["piece"], frame["cells"][event["from"]]["face"])
      self.assertEqual(event["revealed"], frame["cells"][event["from"]]["revealed"])
      self.assertEqual(referee.step(event["from"], event["to"]), event["result"])
      self.assertEqual(game.board, referee.perfect_state())
      self.assertEqual(game.quiet_plies, referee.no_capture_ply)
      self.assertEqual(after["done"], referee.game_over)

    self.assertEqual(game.at_ply(0).state(), opening)
    self.assertEqual(game.at_ply(1).history, game.history[:1])
    self.assertIsNone(app.manual_game)

  def test_model_import_preserves_board_and_keeps_rulesets_separate(self):
    import torch

    from junqi.networks import AtaraxosTwoMoveNet, PolicyValueNet

    app = Workbench([])
    four_config = {"width": 16, "history_length": 4}
    two_config = {"width": 16, "depth": 2, "heads": 4}
    four = BytesIO()
    two = BytesIO()
    torch.save(
      {"model_config": four_config, "model": PolicyValueNet(**four_config).state_dict()}, four
    )
    torch.save(
      {
        "config": {**two_config, "history_limit": 4},
        "model": AtaraxosTwoMoveNet(**two_config, history_length=4).state_dict(),
      },
      two,
    )
    with TemporaryDirectory() as folder:
      app.manual_game = TwoDarkSession(session_dir=Path(folder))
      self.assertFalse(app.two_dark_request("suggest", {})["available"])
      opening = app.two_dark_request("position", {})
      source, target = next(
        divmod(action, 60)
        for action in opening["legal_actions"]
        if opening["cells"][action % 60]["owner"] is None
      )
      live = app.two_dark_request("commit", {"from": source, "to": target, "result": 0})

      four.seek(0)
      first = app.add_model("four-dark-v1", "开局.pt", four)
      self.assertEqual(app.config["two_models"], [])
      two.seek(0)
      second = app.add_model("two-dark-v1", "开局.pt", two)
      self.assertTrue(app.two_dark_request("suggest", {"ply": 0})["available"])
      self.assertEqual(app.two_dark_request("position", {})["history"], live["history"])
      self.assertEqual(app.config["models"], [first])

      game = app.two_dark_request("live", {"players": [{"human": True}] * 2})
      route = game["id"] + "/"
      prediction = app.two_dark_request(route + "suggest", {"model": second["id"], "ply": 0})
      self.assertIsNotNone(prediction["value"])
      self.assertIsNone(app.two_games[game["id"]].policy)
      move = {"action": game["legal_actions"][0], "ply": 0}
      app.two_dark_request(route + "move", move)
      self.assertEqual(
        app.two_dark_request(route + "suggest", {"model": second["id"], "ply": 0}), prediction
      )
      with self.assertRaises(RequestError):
        app.two_dark_request(route + "move", move)
      with self.assertRaises(RequestError):
        app.two_dark_request("commit", {"from": source, "to": target, "result": 0, "ply": 0})

      for ruleset, wrong in (("two-dark-v1", four), ("four-dark-v1", two)):
        wrong.seek(0)
        with self.assertRaises(RequestError):
          app.add_model(ruleset, "选错.pt", wrong)
      self.assertEqual(app.config["two_model"], second["id"])
      self.assertEqual(app.config["two_models"], [second])
      self.assertEqual(app.config["models"], [first])

      two.seek(0)
      third = app.add_model("two-dark-v1", "开局.pt", two)
      self.assertNotEqual(third["label"], second["label"])
      app.two_dark_request("select-model", {"model": second["id"]})
      self.assertIs(app.manual_game.policy, app.two_policies[second["id"]])

  def test_recorded_history_names_follow_the_observers_information(self):
    with TemporaryDirectory() as directory:
      game = TwoDarkSession(session_dir=Path(directory))
      opening = game.state()
      src, dst = next(
        divmod(action, 60)
        for action in opening["legal_actions"]
        if opening["cells"][action % 60]["owner"] is None
      )
      moved = game.commit(src, dst, 0)
      self.assertEqual(moved["history"][0]["piece"], opening["cells"][src]["label"])
      self.assertIsNone(game.set_side(-opening["my_side"])["history"][0]["piece"])
      self.assertNotIn("piece", game.export()["history"][0])

  def test_revisit_then_undo_uses_the_original_private_position(self):

    with TemporaryDirectory() as directory:
      game = TwoDarkSession(session_dir=Path(directory))
      opening = game.state()
      source, target = next(
        divmod(action, 60)
        for action in opening["legal_actions"]
        if opening["cells"][action % 60]["owner"] is None
      )
      live = game.commit(source, target, 0)
      self.assertEqual(live["ply"], 1)
      self.assertEqual(live["legal_actions"], [])
      self.assertTrue(all(c["type"] is None for c in live["cells"] if c["owner"] == 1))

      historical = game.request("position", {"ply": 0})
      self.assertEqual(historical, opening)
      self.assertIsNot(game.at_ply(0).environment, game.environment)
      self.assertEqual(game.state(), live)
      with self.assertRaises(ValueError):
        game.request("position", {"ply": 2})
      self.assertEqual(game.undo(), opening)


class WebTests(unittest.TestCase):
  def test_live_seats_use_configured_models_and_views_at_each_ply(self):
    players = [
      {"human": seat in (0, 2), "model": None if seat in (0, 2) else "model-1"}
      for seat in range(SEATS)
    ]
    state = self.app.create({"mode": "live", "players": players, "seat": 0})
    session = self.app.get(state["id"])
    for ply in range(4):
      turn = state["turn"]
      self.assertEqual(state["players"], players)
      for seat, perspective in enumerate(state["perspectives"]):
        view = judge.observe_for(session.game, seat, history_limit=0)
        self.assertEqual(perspective["kinds"], view["cells"][:, 2].tolist())
      self.assertEqual(bool(state["legal"]), players[turn]["human"])
      result = self.app.update(session.id, "analysis", {"ply": ply})
      self.assertEqual(result["seat"], turn)
      self.assertEqual(result["value"] is None, players[turn]["human"])
      if players[turn]["human"]:
        state = self.app.update(session.id, "move", {"ply": ply, "action": state["legal"][0]})
      else:
        state = self.app.update(session.id, "advance", {"ply": ply})

  def test_observer_analysis_leaves_the_session_free_for_the_human_move(self):
    entered, release = Event(), Event()

    class SlowPolicy(RankedPolicy):
      def predict(self, view, actions, offsets):
        entered.set()
        release.wait(10)
        return super().predict(view, actions, offsets)

    app = Workbench([("slow", "慢策略", SlowPolicy()), ("model-1", "测试策略", self.policy)])
    players = [{"human": True, "model": None}] + [{"human": False, "model": "model-1"}] * 3
    opening = app.create({"mode": "live", "players": players, "seat": 0, "first": 0})
    results = []
    worker = Thread(
      target=lambda: results.append(app.analysis(opening["id"], {"ply": 0, "model": "slow"}))
    )
    worker.start()
    try:
      self.assertTrue(entered.wait(10))
      # The observer is still thinking; the human and the next model move regardless.
      self.assertTrue(app.lock.acquire(timeout=1))
      try:
        state = app.update(opening["id"], "move", {"ply": 0, "action": opening["legal"][0]})
        state = app.update(opening["id"], "advance", {"ply": 1})
      finally:
        app.lock.release()
    finally:
      release.set()
      worker.join(10)
    self.assertEqual(state["ply"], 2)
    # The late answer still describes the position it was asked about.
    self.assertEqual((results[0]["ply"], results[0]["seat"]), (0, 0))
    self.assertTrue(all(move["action"] in opening["legal"] for move in results[0]["moves"]))
    self.assertEqual(app.get(opening["id"]).state(), state)

  def test_busy_games_outlive_a_run_of_new_openings(self):
    options = {"mode": "live", "seat": 0, "players": [{"human": True}] * SEATS}
    active = self.app.create(options)
    for _ in range(80):
      self.app.create(options)
      self.assertEqual(self.app.get(active["id"]).id, active["id"])

  def test_start_uses_the_preview_layout_with_new_turn_order_and_players(self):
    options = {"mode": "live", "seat": 0, "players": [{"human": True}] * SEATS}
    preview = self.app.create(options)
    changed = {
      **options,
      "first": 2,
      "direction": 1,
      "players": [{"model": "model-1", "human": False}] * SEATS,
      "opening_id": preview["id"],
    }
    active = self.app.create(changed)
    self.assertEqual((active["turn"], active["direction"]), (2, 1))
    self.assertEqual(active["players"], changed["players"])
    for seat in range(SEATS):
      self.assertEqual(
        preview["perspectives"][seat]["kinds"], active["perspectives"][seat]["kinds"]
      )
    with self.assertRaises(RequestError):
      self.app.create({**changed, "opening_id": "missing"})

    layouts = judge.record(self.app.get(preview["id"]).game)["layouts"]
    with patch.object(self.app, "opening_layouts", side_effect=AssertionError("意外重新抽阵")):
      for first in range(SEATS):
        self.app.update(active["id"], "advance", {"ply": 0})
        active = self.app.update(active["id"], "restart", {**changed, "first": first})
        self.assertEqual((active["ply"], active["turn"]), (0, first))
        np.testing.assert_array_equal(
          judge.record(self.app.get(active["id"]).game)["layouts"], layouts
        )

  def test_human_analysis_can_revisit_final_move_without_changing_the_board(self):
    players = [{"human": True}] * SEATS
    opening = self.app.create({"mode": "live", "players": players, "seat": 0})
    session = self.app.get(opening["id"])
    session.max_plies = 1
    query = {"ply": 0, "model": "model-1"}
    before = self.app.update(session.id, "analysis", query)
    move = {"ply": 0, "action": opening["legal"][0]}
    final = self.app.update(session.id, "move", move)
    self.assertTrue(final["done"])
    self.assertIsNotNone(before["value"])
    self.assertEqual(self.app.update(session.id, "analysis", query), before)
    for ply in (0, 1):
      with self.assertRaises(RequestError):
        self.app.update(session.id, "move", {**move, "ply": ply})
    self.assertEqual(session.state(), final)

  def test_strong_policy_supports_analysis_and_play_without_network_values(self):
    app = Workbench([("strong", "强启发式", make_policy("strong")), ("random", "随机策略", None)])
    state = app.create({"mode": "watch", "seat": 0, "north_south": "strong", "east_west": "strong"})
    for ply in range(4):
      analysis = app.update(state["id"], "analysis", {"ply": ply})
      self.assertIsNone(analysis["value"])
      decision = app.get(state["id"]).decision
      best = {
        transform_action(int(action), analysis["seat"])
        for action, probability in zip(decision.actions, decision.probabilities)
        if probability > 0
      }
      state = app.update(state["id"], "advance", {"ply": ply})
      self.assertEqual(state["ply"], ply + 1)
      event = state["history"][-1]
      action = PASS_ACTION if event[1] < 0 else event[1] * CELLS + event[2]
      self.assertIn(action, best)

  def setUp(self):
    self.policy = RankedPolicy()
    self.app = Workbench([("model-1", "测试策略", self.policy), ("random", "随机策略", None)])

  def create(self, mode, *, seat=3, first=3, temperature=0, **options):
    state = self.app.create(
      {
        "mode": mode,
        "seat": seat,
        "north_south": "random",
        "east_west": "model-1",
        "temperature": temperature,
        **options,
      }
    )
    session = self.app.get(state["id"])
    session.game = Game(73, first=first)
    return session, session.state()

  def test_pass_is_playable_in_human_games_and_scored_in_model_games(self):
    class PassPolicy:
      def predict(self, view, actions, offsets):
        logits = np.where(actions == PASS_ACTION, self.score, 0.0)
        return actions[None, :], logits[None, :], None

    policy = self.app.policies["model-1"] = PassPolicy()
    options = {
      "seat": 0,
      "north_south": "model-1",
      "east_west": "model-1",
      "temperature": 0,
    }
    human = self.app.create({**options, "mode": "human"})
    self.assertIn(PASS_ACTION, human["legal"])
    played = self.app.update(human["id"], "move", {"ply": 0, "action": PASS_ACTION})
    self.assertEqual(played["history"][0][:4], [0, -1, -1, 0])
    self.assertEqual(played["pass_remaining"], [PASS_LIMIT - 1] + [PASS_LIMIT] * (SEATS - 1))
    with self.assertRaises(RequestError):
      self.app.update(human["id"], "pass", {"ply": 1})

    policy.score = -5.0
    watch = self.app.create({**options, "mode": "watch"})
    analysis = self.app.update(watch["id"], "analysis", {"ply": 0})
    self.assertEqual(analysis["moves"][-1]["action"], PASS_ACTION)
    self.assertGreater(analysis["moves"][-1]["probability"], 0)
    policy.score = 5.0
    watch = self.app.create({**options, "mode": "watch"})
    next_state = self.app.update(watch["id"], "advance", {"ply": 0})
    self.assertEqual(next_state["history"][0][:4], [0, -1, -1, 0])

  def test_training_cutoff_overrides_the_winner_on_the_last_step(self):
    options = {
      "seat": 0,
      "north_south": "model-1",
      "east_west": "model-1",
      "temperature": 0,
    }
    watch = self.app.create({**options, "mode": "watch"})
    session = self.app.get(watch["id"])
    self.assertEqual(watch["max_plies"], FOUR_DARK_LENGTH_LIMIT)
    # RankedPolicy always chooses pass, and the 19th pass eliminates the second orange/green seat.
    session.max_plies = (PASS_LIMIT - 1) * SEATS + 3
    for ply in range(session.max_plies):
      self.assertFalse(watch["done"])
      watch = self.app.update(session.id, "advance", {"ply": ply})
    self.assertEqual(session.game.winner, 1)
    self.assertTrue(watch["done"])
    self.assertEqual(watch["terminal_reason"], "LENGTH_LIMIT")
    self.assertEqual(watch["winner"], -1)
    self.assertEqual(watch["history"][0][9], -1)
    self.assertEqual(watch["elimination_reasons"][2], "PASS_LIMIT")
    self.assertEqual(watch["legal"], [])
    for operation in ("advance", "analysis"):
      with self.assertRaises(RequestError) as stopped:
        self.app.update(session.id, operation, {"ply": watch["ply"]})
      self.assertEqual(stopped.exception.status, 409)
    self.assertEqual(session.state(), watch)

    human = self.app.create({**options, "mode": "human"})
    self.assertEqual(human["max_plies"], FOUR_DARK_LENGTH_LIMIT)
    session = self.app.get(human["id"])
    session.max_plies = 1
    finished = self.app.update(session.id, "pass", {"ply": 0})
    self.assertFalse(session.game.done)
    self.assertTrue(finished["done"])
    self.assertEqual(finished["terminal_reason"], "LENGTH_LIMIT")
    self.assertEqual(finished["legal"], [])

  def test_human_only_receives_own_view_and_legal_actions_on_turn(self):
    session, state = self.create("human")
    cells = np.array(state["cells"])
    view = judge.observe_for(session.game, 3, history_limit=0)
    np.testing.assert_array_equal(cells, view["cells"])
    np.testing.assert_array_equal(state["support"], view.get("piece_support", [0] * len(cells)))
    np.testing.assert_array_equal(state["legal"], session.game.legal_actions())
    self.assertTrue((cells[cells[:, 1] != 3, 2] == -1).all())
    self.assertNotIn("perspectives", state)

    with self.assertRaises(RequestError) as wrong_turn:
      self.app.update(session.id, "advance", {"ply": 0})
    self.assertEqual(wrong_turn.exception.status, 409)
    with self.assertRaises(RequestError):
      self.app.update(session.id, "move", {"ply": 0, "action": 0})
    self.assertEqual(session.game.ply, 0)

    action = state["legal"][0]
    next_state = self.app.update(session.id, "move", {"ply": 0, "action": action})
    self.assertEqual(next_state["ply"], 1)
    self.assertEqual(next_state["history"][0][:3], [3, action // len(cells), action % len(cells)])
    self.assertEqual(next_state["legal"], [])
    self.assertNotIn("perspectives", next_state)
    with self.assertRaises(RequestError) as stale:
      self.app.update(session.id, "advance", {"ply": 0})
    self.assertEqual(stale.exception.status, 409)
    with self.assertRaises(RequestError) as private:
      self.app.update(session.id, "analysis", {"ply": 1})
    self.assertEqual(private.exception.status, 403)

  def test_watch_state_is_public_and_analysis_uses_actor_coordinates(self):
    session, state = self.create("watch")
    self.assertEqual(state["legal"], [])
    self.assertTrue(np.all(np.asarray(state["cells"])[:, 2] == -1))
    self.assertFalse(any(state["support"]))
    result = self.app.update(session.id, "analysis", {"ply": 0})
    self.assertEqual(result["seat"], 3)
    self.assertEqual(len(result["moves"]), 10)
    self.assertLess(sum(move["probability"] for move in result["moves"]), 1.0)
    np.testing.assert_allclose(result["value"], [0.7, 0.1, 0.2])
    expected = transform_action(int(self.policy.actions[-1]), 3)
    self.assertEqual(result["moves"][0]["action"], expected)
    self.assertIn(expected, session.game.legal_actions())
    self.assertEqual(self.policy.view["global"][0], 0)
    self.assertEqual(self.policy.view["history"].shape, (5, 10))
    next_state = self.app.update(session.id, "advance", {"ply": 0})
    self.assertEqual(next_state["history"][0][1:3], list(divmod(expected, len(state["cells"]))))

  def test_sampling_temperature_only_changes_play_distribution(self):
    session, _ = self.create("watch", temperature=0.5)
    result = self.app.update(session.id, "analysis", {"ply": 0})
    decision = session.decision
    logits = np.arange(len(decision.actions)) / len(decision.actions)
    raw = np.exp(logits)
    sampled = np.exp(logits / session.temperature)
    self.assertAlmostEqual(result["moves"][0]["probability"], raw[-1] / raw.sum())
    np.testing.assert_allclose(decision.sampling_probabilities, sampled / sampled.sum())

  def test_watch_perspectives_match_each_seat_at_each_ply(self):
    session, state = self.create("watch")
    initial_kinds = state["perspectives"][3]["kinds"].copy()
    for ply in range(2):
      self.assertEqual(state["ply"], ply)
      self.assertEqual(len(state["history"]), min(ply, 1))
      self.assertEqual(len(state["perspectives"]), SEATS)
      cells = np.asarray(state["cells"])
      self.assertTrue((cells[:, 2] == -1).all())
      self.assertFalse(any(state["support"]))
      for seat, perspective in enumerate(state["perspectives"]):
        view = judge.observe_for(session.game, seat, history_limit=0)
        kinds = np.asarray(perspective["kinds"])
        np.testing.assert_array_equal(kinds, view["cells"][:, 2])
        np.testing.assert_array_equal(
          perspective["support"], view.get("piece_support", [0] * len(cells))
        )
        self.assertTrue((kinds[cells[:, 1] != seat] == -1).all())
      if ply == 0:
        state = self.app.update(session.id, "advance", {"ply": ply})
    self.assertNotEqual(state["perspectives"][3]["kinds"], initial_kinds)

  def test_quiet_urgency_changes_only_checkpoint_input_for_analysis_and_play(self):
    class QuietPolicy:
      history_length = 5

      def predict(self, view, actions, offsets):
        self.view = view
        quiet = view["global"][3]
        logits = np.full(len(actions), -8.0)
        logits[:2] = [1.5, quiet]
        return actions[None, :], logits[None, :], np.array([[0.0, 0.0, quiet]])

    policy = self.app.policies["model-1"] = QuietPolicy()

    def after_quiet_move(**options):
      session, opening = self.create("watch", first=0, **options)
      action = next(
        a
        for a in session.game.legal_actions()
        if opening["cells"][a % len(opening["cells"])][1] == -1
      )
      session.step(int(action))
      self.assertEqual(session.state()["quiet"], 1)
      self.assertEqual(session.game.turn, 1)
      return session

    baseline = after_quiet_move()
    adjusted = after_quiet_move(quiet_urgency=True)
    self.assertIs(baseline.state()["quiet_urgency"], False)
    self.assertIs(adjusted.state()["quiet_urgency"], True)
    self.assertEqual(baseline.state()["quiet_urgency_alpha"], 1)
    self.assertEqual(adjusted.state()["quiet_urgency_alpha"], 2)
    plain = self.app.update(baseline.id, "analysis", {"ply": 1})
    view = adjusted.game.observe(history_limit=policy.history_length, canonical=True)
    result = self.app.update(adjusted.id, "analysis", {"ply": 1})
    expected_global = view["global"].astype(np.float32)
    expected_global[3] = 2 - 1 / QUIET_LIMIT
    np.testing.assert_array_equal(policy.view["global"], expected_global)
    self.assertEqual(policy.view["global"].dtype, np.float32)
    for key in view.keys() - {"global"}:
      np.testing.assert_array_equal(policy.view[key], view[key])
    self.assertEqual(adjusted.state()["quiet"], 1)
    self.assertNotEqual(result["moves"][0]["action"], plain["moves"][0]["action"])
    self.assertGreater(result["value"][0], plain["value"][0])

    # A matching game should choose the same top move without requesting analysis first.
    live = after_quiet_move(quiet_urgency_alpha=2)
    next_state = self.app.update(live.id, "advance", {"ply": 1})
    src, dst = next_state["history"][0][1:3]
    self.assertEqual(src * len(next_state["cells"]) + dst, result["moves"][0]["action"])
    self.assertEqual(next_state["quiet"], int(live.game.observe(history_limit=0)["global"][3]))

    for invalid in (1, 0, None, "true"):
      with self.subTest(invalid=invalid), self.assertRaises(RequestError):
        self.create("watch", quiet_urgency=invalid)

    for invalid in (False, None, "2", 0.9, 5.1, float("inf"), float("nan")):
      with self.subTest(invalid=invalid), self.assertRaises(RequestError):
        self.create("watch", quiet_urgency_alpha=invalid)

    # Apply a new exponent after analysis has already cached this position.
    state = self.app.update(baseline.id, "quiet-urgency", {"ply": 1, "quiet_urgency_alpha": 3.5})
    self.assertEqual(state["ply"], 1)
    self.assertEqual(state["quiet"], 1)
    self.assertAlmostEqual(
      state["quiet_observed"], QUIET_LIMIT * (1 - (1 - 1 / QUIET_LIMIT) ** 3.5)
    )
    updated = self.app.update(baseline.id, "analysis", {"ply": 1})
    self.assertEqual(updated["quiet_urgency_alpha"], 3.5)
    self.assertAlmostEqual(float(policy.view["global"][3]), state["quiet_observed"], places=6)
    self.assertGreater(updated["value"][0], result["value"][0])
    fallback = self.app.update(baseline.id, "quiet-urgency", {"ply": 1, "quiet_urgency_alpha": 1})
    self.assertEqual(fallback["quiet_observed"], 1)
    self.assertEqual(self.app.update(baseline.id, "analysis", {"ply": 1}), plain)
    with self.assertRaises(RequestError) as stale:
      self.app.update(baseline.id, "quiet-urgency", {"ply": 0, "quiet_urgency_alpha": 2})
    self.assertEqual(stale.exception.status, 409)
    self.assertEqual(baseline.state()["quiet_urgency_alpha"], 1)

  def test_http_requires_local_origin_and_json(self):
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
      server.app = self.app
      serving = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
      serving.start()
      try:
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        try:
          connection.request("GET", "/api/config")
          response = connection.getresponse()
          self.assertEqual(response.status, 200)
          self.assertEqual(json.loads(response.read())["models"][0]["id"], "model-1")
          connection.request("GET", "/api/config", headers={"Host": "other.test"})
          response = connection.getresponse()
          self.assertEqual(response.status, 403)
          response.read()
          connection.request(
            "POST", "/api/games", body="{}", headers={"Content-Type": "text/plain"}
          )
          response = connection.getresponse()
          self.assertEqual(response.status, 415)
          response.read()
          connection.request(
            "POST", "/api/layouts", body="{}", headers={"Content-Type": "application/json"}
          )
          response = connection.getresponse()
          self.assertEqual(response.status, 200)
          layouts = json.loads(response.read())["layouts"]
          self.assertEqual(len(layouts), SEATS)
          self.assertEqual(judge.game_from_layouts(layouts).ply, 0)
          connection.request(
            "POST", "/api/layouts", body='{"seat": 2}', headers={"Content-Type": "application/json"}
          )
          response = connection.getresponse()
          self.assertEqual(response.status, 200)
          own_layout = json.loads(response.read())
          self.assertEqual(set(own_layout), {"layout"})
          self.assertEqual(len(own_layout["layout"]), LAYOUT_SIZE)
          options = {
            "mode": "external",
            "seat": 2,
            "first": 1,
            "direction": -1,
            "north_south": "model-1",
            "east_west": "model-1",
            **own_layout,
          }
          connection.request(
            "POST",
            "/api/games",
            body=json.dumps(options),
            headers={"Content-Type": "application/json"},
          )
          response = connection.getresponse()
          self.assertEqual(response.status, 200)
          opening = json.loads(response.read())
          self.assertEqual(
            (opening["mode"], opening["turn"], opening["direction"]), ("external", 1, -1)
          )
          connection.request("GET", f"/api/games/{opening['id']}")
          response = connection.getresponse()
          self.assertEqual(response.status, 200)
          self.assertEqual(json.loads(response.read()), opening)
          connection.request(
            "POST",
            f"/api/games/{opening['id']}/analysis",
            body='{"ply": 0}',
            headers={"Content-Type": "application/json"},
          )
          response = connection.getresponse()
          self.assertEqual(response.status, 403)
          response.read()
        finally:
          connection.close()
      finally:
        server.shutdown()
        serving.join()


class ExternalTests(unittest.TestCase):
  def setUp(self):
    self.policy = RankedPolicy()
    self.app = Workbench([("model-1", "测试策略", self.policy)])
    self.seat = 2

  def create(self, layout, first, direction=1):
    return self.app.create(
      {
        "mode": "external",
        "seat": self.seat,
        "north_south": "model-1",
        "east_west": "model-1",
        "layout": layout,
        "first": first,
        "direction": direction,
      }
    )

  def quiet_report(self, state):
    action = next(
      a for a in state["legal"] if a != PASS_ACTION and state["cells"][a % CELLS][1] == -1
    )
    return {
      "ply": state["ply"],
      "action": action,
      "outcome": int(Outcome.QUIET),
      "flag_cells": [-1] * SEATS,
      "flag_captured": False,
      "no_move_eliminated": 0,
    }

  def test_layout_and_analysis_keep_the_same_private_viewer(self):
    layouts = judge.random_layouts(73).tolist()
    opening = self.create(layouts[self.seat], self.seat, direction=-1)
    game_id = opening["id"]
    self.assertEqual((opening["mode"], opening["seat"], opening["first"]), ("external", 2, 2))
    self.assertEqual((opening["direction"], opening["turn"]), (-1, 2))
    cells = np.asarray(opening["cells"])
    own_cells = self.app.config["deployment_cells"][self.seat]
    self.assertEqual(cells[own_cells, 2].tolist(), layouts[self.seat])
    self.assertTrue(np.all(cells[cells[:, 1] != self.seat, 2] == -1))
    self.assertNotIn("perspectives", opening)
    self.assertNotIn("layouts", opening)
    reference = judge.game_from_layouts(layouts, first=self.seat, direction=-1, allow_pass=True)
    self.assertEqual(set(opening["legal"]), set(reference.legal_actions()))

    analysis = self.app.update(game_id, "analysis", {"ply": 0})
    self.assertEqual(analysis["seat"], self.seat)
    self.assertTrue(analysis["moves"])
    self.assertTrue(all(move["action"] in opening["legal"] for move in analysis["moves"]))
    own_turn = self.policy.view["cells"][:, 1] == 0
    self.assertTrue(np.all(self.policy.view["cells"][~own_turn, 2] == -1))
    with self.assertRaises(RequestError):
      self.app.update(game_id, "advance", {"ply": 0})

    report = self.quiet_report(opening)
    state = self.app.update(game_id, "move", report)
    self.assertEqual((state["ply"], state["turn"], state["quiet"]), (1, 1, 1))
    self.assertTrue(state["legal"])
    self.assertNotIn("perspectives", state)
    self.assertEqual(state["history"][0][:4], [self.seat, *divmod(report["action"], CELLS), 0])
    with self.assertRaises(RequestError) as forbidden:
      self.app.update(game_id, "analysis", {"ply": 1})
    self.assertEqual(forbidden.exception.status, 403)
    with self.assertRaises(RequestError) as stale:
      self.app.update(game_id, "undo", {"ply": 0})
    self.assertEqual(stale.exception.status, 409)
    self.assertEqual(self.app.update(game_id, "undo", {"ply": 1}), opening)

  def test_revisited_analysis_only_knows_the_reports_up_to_that_ply(self):
    layouts = judge.random_layouts(73).tolist()
    state = self.create(layouts[self.seat], self.seat)
    game_id = state["id"]
    for _ in range(SEATS):
      state = self.app.update(game_id, "move", self.quiet_report(state))
    self.assertEqual(state["turn"], self.seat)

    # Search rebuilds what this seat knew from the reports, so they must stop at the ply.
    with patch.object(FourDarkSession, "analysis", autospec=True, return_value={}) as analysis:
      for ply in (0, SEATS):
        self.app.update(game_id, "analysis", {"ply": ply})
        session = analysis.call_args.args[0]
        self.assertEqual((session.game.ply, len(session.reports)), (ply, ply))
        self.assertIsNot(session.game, self.app.get(game_id).game)
    self.assertEqual(self.app.get(game_id).state(), state)

  def test_recorder_can_switch_the_analysis_model_mid_game(self):
    other = RankedPolicy()
    self.app.policies["model-2"] = other
    opening = self.create(judge.random_layouts(73).tolist()[self.seat], self.seat)
    result = self.app.update(opening["id"], "analysis", {"ply": 0, "model": "model-2"})
    self.assertTrue(result["moves"])
    self.assertTrue(hasattr(other, "view"))
    self.assertFalse(hasattr(self.policy, "view"))
    with self.assertRaises(RequestError):
      self.app.update(opening["id"], "analysis", {"ply": 0, "model": "missing"})

  def test_new_workbench_games_default_to_orange_first_and_counterclockwise(self):
    for mode in ("external", "human", "watch"):
      options = {"mode": mode, "seat": self.seat, "north_south": "model-1", "east_west": "model-1"}
      opening = self.app.create(options)
      self.assertEqual((opening["first"], opening["turn"], opening["direction"]), (0, 0, -1))
      if mode == "external":
        self.assertNotIn("max_plies", opening)
      else:
        self.assertEqual(opening["max_plies"], FOUR_DARK_LENGTH_LIMIT)
      configured = self.app.create({**options, "first": 3, "direction": 1})
      self.assertEqual(
        (configured["first"], configured["turn"], configured["direction"]), (3, 3, 1)
      )
      self.assertEqual(self.app.create({**options, "direction": 1})["direction"], 1)

  def test_external_pass_limit_is_per_color_and_undo_restores_it(self):
    opening = self.create(judge.random_layouts(73)[self.seat].tolist(), self.seat, direction=-1)
    game_id = opening["id"]
    self.assertEqual(self.app.config["pass_limit"], PASS_LIMIT)
    self.assertEqual(self.app.config["pass_action"], PASS_ACTION)
    self.assertEqual(
      self.app.update(game_id, "move-options", {"ply": 0, "action": PASS_ACTION}), {"options": []}
    )
    self.app.update(game_id, "pass", {"ply": 0})
    ended = self.app.update(game_id, "amend", {"ply": 1, "winner": -1})
    self.assertEqual((ended["ply"], ended["winner"]), (1, -1))
    self.assertTrue(ended["done"])
    self.assertEqual(self.app.update(game_id, "undo", {"ply": 1}), opening)
    remaining = [PASS_LIMIT] * SEATS
    alive = [True] * SEATS
    states = [opening]
    for ply in range((PASS_LIMIT - 1) * SEATS + 3):
      actor = (self.seat - ply) % SEATS
      remaining[actor] -= 1
      state = self.app.update(game_id, "pass", {"ply": ply})
      self.assertEqual(state["history"][0][:4], [actor, -1, -1, 0])
      if remaining[actor] == 0:
        alive[actor] = False
        self.assertEqual(state["elimination_reasons"][actor], "PASS_LIMIT")
        self.assertEqual(state["history"][0][8], 1 << actor)
      self.assertEqual(state["alive"], alive)
      self.assertEqual(
        [cell[1] for cell in state["cells"]],
        [cell[1] if cell[1] >= 0 and alive[cell[1]] else -1 for cell in opening["cells"]],
      )
      # 跳过不是走子，不计入连续无碰撞步数。
      self.assertEqual((state["ply"], state["quiet"]), (ply + 1, 0))
      if not state["done"]:
        self.assertEqual(state["turn"], (actor - 1) % SEATS)
      self.assertEqual(state["pass_remaining"], remaining)
      states.append(state)
    exhausted = states[-1]
    self.assertTrue(exhausted["done"])
    self.assertEqual(exhausted["winner"], 1)
    with self.assertRaises(RequestError) as refused:
      self.app.update(game_id, "pass", {"ply": exhausted["ply"]})
    self.assertEqual(refused.exception.status, 409)
    self.assertEqual(self.app.get(game_id).state(), exhausted)
    previous = self.app.update(game_id, "undo", {"ply": exhausted["ply"]})
    self.assertEqual(previous, states[-2])
    self.assertEqual(self.app.update(game_id, "pass", {"ply": previous["ply"]}), exhausted)

  def test_external_resignation_records_exit_and_preserves_other_turns(self):
    opening = self.create(judge.random_layouts(73)[self.seat].tolist(), first=0, direction=-1)
    game_id = opening["id"]
    self.assertTrue(self.app.config["resign_supported"])
    passed = self.app.update(game_id, "pass", {"ply": 0})
    state = self.app.update(game_id, "resign", {"ply": 1, "seat": 1})
    self.assertEqual((state["ply"], state["turn"], state["quiet"]), (2, 3, 0))
    self.assertEqual(state["pass_remaining"], passed["pass_remaining"])
    self.assertEqual(state["elimination_reasons"][1], "RESIGNED")
    self.assertEqual(state["history"][0][:4], [1, -1, -1, 0])
    self.assertEqual(state["history"][0][8], 1 << 1)
    self.assertEqual(state["alive"], [True, False, True, True])
    for before, after in zip(passed["cells"], state["cells"]):
      if before[1] == 1:
        self.assertEqual(after[1], -1)
      else:
        self.assertEqual(after, before)
    with self.assertRaises(RequestError) as refused:
      self.app.update(game_id, "resign", {"ply": 2, "seat": 1})
    self.assertEqual(refused.exception.status, 409)
    self.assertEqual(self.app.get(game_id).state(), state)

    terminal = self.app.update(game_id, "resign", {"ply": 2, "seat": 3})
    self.assertTrue(terminal["done"])
    self.assertEqual(terminal["winner"], 0)
    self.assertEqual(self.app.update(game_id, "undo", {"ply": 3}), state)
    self.assertEqual(self.app.update(game_id, "undo", {"ply": 2}), passed)

    next_turn = self.app.update(game_id, "resign", {"ply": 1, "seat": 3})
    self.assertFalse(next_turn["done"])
    self.assertEqual(next_turn["turn"], self.seat)
    self.assertTrue(self.app.update(game_id, "analysis", {"ply": 2})["moves"])

  def test_ccw_analysis_matches_a_mirrored_clockwise_game(self):
    fixture = Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json"
    record = json.loads(fixture.read_text(encoding="utf-8"))
    reference = judge.game_from_layouts(record["layouts"], first=record["first"])
    # 复用真实碰撞记录，在西席行动前保留东席亮旗和退场两条事件。
    ply = 218
    viewer = 3
    self.policy.history_length = 16

    topology = board()
    points = topology["coordinates"].tolist()
    by_point = {tuple(point): cell for cell, point in enumerate(points)}
    mirror = [by_point[16 - x, y] for x, y in points]
    seats = [mirror[30 * seat] // 30 for seat in range(SEATS)]

    def mirror_action(action):
      if action == PASS_ACTION:
        return action
      src, dst = divmod(action, CELLS)
      return mirror[src] * CELLS + mirror[dst]

    source_layout = dict(zip(topology["deployment_cells"][viewer], record["layouts"][viewer]))
    mirrored_viewer = seats[viewer]
    mirrored_layout = [
      source_layout[mirror[cell]] for cell in topology["deployment_cells"][mirrored_viewer]
    ]
    self.seat = viewer
    clockwise = self.create(record["layouts"][viewer], record["first"])
    self.seat = mirrored_viewer
    counterclockwise = self.create(mirrored_layout, seats[record["first"]], direction=-1)

    for index, action in enumerate(record["actions"][:ply]):
      reference.step(action)
      event = judge.observe_for(reference, viewer, history_limit=1)["history"][0].tolist()
      reasons = reference.status()["elimination_reasons"]
      retired = [seat for seat in range(SEATS) if event[8] & (1 << seat)]
      flags = event[4:8]
      no_move = [seat for seat in retired if reasons[seat] == "NO_LEGAL_MOVE"]
      report = {
        "ply": index,
        "action": action,
        "outcome": event[3],
        "flag_cells": flags,
        "flag_captured": any(reasons[seat] == "FLAG_CAPTURED" for seat in retired),
        "no_move_eliminated": sum(1 << seat for seat in no_move),
      }
      clockwise = self.app.update(clockwise["id"], "move", report)
      counterclockwise = self.app.update(
        counterclockwise["id"],
        "move",
        {
          **report,
          "action": mirror_action(action),
          "flag_cells": [mirror[flags[seat]] if flags[seat] >= 0 else -1 for seat in seats],
          "no_move_eliminated": sum(1 << seats[seat] for seat in no_move),
        },
      )

    self.assertEqual((clockwise["turn"], counterclockwise["turn"]), (viewer, mirrored_viewer))
    for state, seat in ((clockwise, viewer), (counterclockwise, mirrored_viewer)):
      self.assertNotIn("layouts", state)
      self.assertNotIn("perspectives", state)
      cells = np.asarray(state["cells"])
      self.assertTrue(np.all(cells[cells[:, 1] != seat, 2] == -1))

    expected = self.app.update(clockwise["id"], "analysis", {"ply": ply})
    expected_view, expected_actions = self.policy.view, self.policy.actions
    cw_game = self.app.get(clockwise["id"]).game
    ccw_game = self.app.get(counterclockwise["id"]).game
    native_cw = cw_game.observe(history_limit=16, canonical=True)
    native_ccw = ccw_game.observe(history_limit=16, canonical=True)
    self.assertTrue(np.any(native_cw["history"][:, 4:8] >= 0))
    self.assertTrue(np.any(native_cw["history"][:, 8] > 0))
    self.assertTrue(np.any(native_cw["capture_counts"]))
    self.assertNotEqual(native_cw["global"][11], native_ccw["global"][11])
    self.assertEqual(expected_view.keys(), native_cw.keys())
    for key in native_cw:
      np.testing.assert_array_equal(expected_view[key], native_cw[key], err_msg=key, strict=True)

    actual = self.app.update(counterclockwise["id"], "analysis", {"ply": ply})
    self.assertEqual(self.policy.view.keys(), expected_view.keys())
    for key in expected_view:
      np.testing.assert_array_equal(
        self.policy.view[key], expected_view[key], err_msg=key, strict=True
      )
    np.testing.assert_array_equal(self.policy.actions, expected_actions, strict=True)
    self.assertEqual(actual["value"], expected["value"])
    self.assertEqual(
      actual["moves"],
      [{**move, "action": mirror_action(move["action"])} for move in expected["moves"]],
    )
    self.assertTrue(all(move["action"] in counterclockwise["legal"] for move in actual["moves"]))
    self.assertEqual(self.app.get(counterclockwise["id"]).state(), counterclockwise)

  def test_invalid_report_is_atomic_and_terminal_report_can_be_undone(self):
    opening = self.create(judge.random_layouts(73)[self.seat].tolist(), self.seat)
    game_id = opening["id"]
    report = self.quiet_report(opening)
    for invalid in (
      {"action": 0},
      {"outcome": True},
      {"outcome": 4},
      {"outcome": int(Outcome.ATTACKER_WINS)},
      {"flag_cells": [-1] * (SEATS - 1)},
      {"flag_cells": [0, -1, -1, -1]},
      {"flag_captured": True},
      {"no_move_eliminated": 1 << SEATS},
      {"winner": 2},
    ):
      with self.subTest(invalid=invalid):
        with self.assertRaises(RequestError):
          self.app.update(game_id, "move", {**report, **invalid})
        self.assertEqual(self.app.get(game_id).state(), opening)

    for winner in (-1, 1):
      with self.subTest(winner=winner):
        terminal = self.app.update(game_id, "move", {**report, "winner": winner})
        self.assertTrue(terminal["done"])
        self.assertEqual(terminal["winner"], winner)
        self.assertEqual(terminal["legal"], [])
        self.assertEqual(self.app.update(game_id, "undo", {"ply": 1}), opening)
    self.assertFalse(self.app.update(game_id, "move", report)["done"])

  def test_external_opening_rejects_full_layouts_and_invalid_fields(self):
    layouts = judge.random_layouts(73).tolist()
    options = {
      "mode": "external",
      "seat": self.seat,
      "first": 0,
      "direction": 1,
      "north_south": "model-1",
      "east_west": "model-1",
    }
    for invalid in (
      {"mode": "manual"},
      {"layouts": layouts},
      {"layout": [0] * LAYOUT_SIZE},
      {"layout": layouts[self.seat][:-1]},
      {"layout": [float(layouts[self.seat][0]), *layouts[self.seat][1:]]},
      {"first": True},
      {"first": SEATS},
      {"direction": False},
      {"direction": 0},
    ):
      with self.subTest(invalid=list(invalid)), self.assertRaises(RequestError):
        self.app.create({**options, **invalid})
    self.assertFalse(self.app.sessions)
    automatic = self.app.create(options)
    kinds = np.asarray(automatic["cells"])[:, 2]
    self.assertEqual(np.count_nonzero(kinds >= 0), LAYOUT_SIZE)

  def test_quiet_limit_waits_for_official_result(self):
    layouts = judge.random_layouts(73).tolist()
    reference = judge.game_from_layouts(layouts, first=0)
    state = self.create(layouts[self.seat], first=0)
    game_id = state["id"]
    for _ in range(QUIET_LIMIT):
      previous = state
      action = next(a for a in reference.legal_actions() if state["cells"][a % CELLS][1] == -1)
      report = {**self.quiet_report(state), "action": int(action)}
      reference.step(int(action))
      state = self.app.update(game_id, "move", report)
    self.assertTrue(reference.done)
    self.assertEqual(state["quiet"], QUIET_LIMIT)
    self.assertFalse(state["done"])
    terminal = self.app.update(game_id, "amend", {"ply": QUIET_LIMIT, "winner": -1})
    self.assertEqual(terminal["ply"], QUIET_LIMIT)
    self.assertTrue(terminal["done"])
    self.assertEqual(terminal["winner"], -1)
    self.assertEqual(self.app.update(game_id, "undo", {"ply": QUIET_LIMIT}), previous)

  def test_only_compatible_flags_are_offered_and_can_be_added_to_the_last_move(self):
    self.seat = 3
    layout = judge.random_layouts(30)[self.seat].tolist()
    opening = self.create(layout, 2, direction=-1)
    game_id = opening["id"]
    # South captures East's front-rank piece, then the East and South marshals collide.
    first_battle = 60 * CELLS + 34
    self.app.update(
      game_id, "move", {"ply": 0, "action": first_battle, "outcome": int(Outcome.ATTACKER_WINS)}
    )
    before = self.app.get(game_id).state()
    action = 39 * CELLS + 34
    options = self.app.update(game_id, "move-options", {"ply": 1, "action": action})["options"]
    self.assertEqual(self.app.get(game_id).state(), before)
    self.assertEqual({option["outcome"] for option in options}, {1, 2, 3})
    self.assertFalse(any(option["flag_captured"] for option in options))
    no_reveal = [-1] * SEATS
    initial = {
      "outcome": int(Outcome.BOTH_REMOVED),
      "flag_cells": no_reveal,
      "flag_captured": False,
    }
    self.assertIn(initial, options)
    state = self.app.update(game_id, "move", {"ply": 1, "action": action, **initial})
    flags = [-1, 58, 86, -1]
    self.assertIn(flags, state["report_flags"])
    with self.assertRaises(RequestError):
      self.app.update(game_id, "amend", {"ply": 2, "flag_cells": [0, -1, -1, -1]})
    self.assertEqual(self.app.get(game_id).state(), state)
    amended = self.app.update(game_id, "amend", {"ply": 2, "flag_cells": flags})
    self.assertEqual(amended["ply"], 2)
    self.assertEqual(amended["history"][0][4:8], flags)
    self.assertEqual(amended["report_flags"], [])
    self.assertEqual(self.app.update(game_id, "undo", {"ply": 2}), before)

  def test_public_referee_reports_reproduce_fixed_viewer_and_legal_moves(self):
    fixture = Path(__file__).with_name("fixtures") / "titan-railguard-repeat-attack.json"
    record = json.loads(fixture.read_text(encoding="utf-8"))
    reference = judge.game_from_layouts(record["layouts"], first=record["first"], allow_pass=True)
    state = self.create(record["layouts"][self.seat], record["first"])
    game_id = state["id"]
    outcomes = set()
    flag_events = 0
    for ply, action in enumerate(record["actions"]):
      previous = state
      if reference.turn == self.seat:
        self.assertEqual(set(state["legal"]), set(reference.legal_actions()))
      if ply == len(record["actions"]) - 1:
        self.assertEqual(reference.turn, self.seat)
        self.app.update(game_id, "analysis", {"ply": ply})
        expected = reference.observe(history_limit=self.policy.history_length, canonical=True)
        np.testing.assert_array_equal(self.policy.view["history"], expected["history"])
      self.assertIn(action, state["legal"], f"public move missing at ply {ply}")
      reference.step(action)
      view = judge.observe_for(reference, self.seat, history_limit=1)
      event = view["history"][0].tolist()
      outcomes.add(event[3])
      reasons = reference.status()["elimination_reasons"]
      removed_seats = [seat for seat in range(SEATS) if event[8] >> seat & 1]
      report = {
        "ply": ply,
        "action": action,
        "outcome": event[3],
        "flag_cells": event[4:8],
        "flag_captured": any(reasons[seat] == "FLAG_CAPTURED" for seat in removed_seats),
        "no_move_eliminated": sum(
          1 << seat for seat in removed_seats if reasons[seat] == "NO_LEGAL_MOVE"
        ),
      }
      if reference.done:
        report["winner"] = reference.winner
      state = self.app.update(game_id, "move", report)
      with self.subTest(ply=ply + 1):
        self.assertEqual((state["turn"], state["quiet"]), (reference.turn, int(view["global"][3])))
        self.assertEqual(state["history"], [event])
        self.assertEqual(state["cells"], view["cells"].tolist())
        self.assertNotIn("perspectives", state)
        # Unknown ranks never cross the API boundary. Compare them only as a test
        # oracle so a recorded move cannot silently rule out a real identity.
        pieces = judge.snapshot(reference)["board"]
        for mask, (owner, kind) in zip(state["support"], pieces):
          if owner >= 0:
            self.assertTrue(mask & (1 << int(kind)))
        if report["flag_captured"] or max(event[4:8]) >= 0:
          flag_events += 1
          self.assertEqual(self.app.update(game_id, "undo", {"ply": ply + 1}), previous)
          self.assertEqual(self.app.update(game_id, "move", report), state)
    self.assertEqual(outcomes, set(Outcome))
    self.assertGreaterEqual(flag_events, 2)


class BeliefSearchTests(unittest.TestCase):
  """--belief 只改搜索采样隐藏阵型的方式，行棋权重与其余入口都不变。"""

  def run_main(self, argv):
    import utils.web as web

    added = []
    workbench = MagicMock()
    workbench.config = {"models": []}
    workbench.add_model.side_effect = lambda *a, **kw: added.append((a, kw))
    with (
      patch.object(web, "Workbench", return_value=workbench),
      patch.object(web, "ThreadingHTTPServer") as server,
      patch("sys.argv", ["utils.web", *argv]),
    ):
      server.return_value.__enter__.return_value.serve_forever.side_effect = KeyboardInterrupt
      web.main()
    return added

  def test_belief_without_search_is_rejected(self):
    with self.assertRaises(SystemExit):
      self.run_main(["--belief", "belief.pt"])

  def test_belief_reaches_every_search_model_and_shows_in_the_label(self):
    from junqi.search import BeliefSampler

    sampler = object()
    with patch.object(BeliefSampler, "load", return_value=sampler) as load:
      added = self.run_main(
        ["--search-model", "a.pt", "--search-model", "b.pt", "--belief", "belief.pt"]
      )
    load.assert_called_once()
    self.assertEqual(load.call_args.args[0], Path("belief.pt"))
    self.assertEqual([args[2] for args, _ in added], [Path("a.pt"), Path("b.pt")])
    for (_, label, checkpoint), options in added:
      self.assertTrue(label.startswith(f"{checkpoint.name} · 搜索 "), label)
      self.assertIn("信念", label)
      self.assertIs(options["search"]["belief"], sampler)

  def test_search_without_belief_samples_by_rule(self):
    added = self.run_main(["--search-model", "a.pt"])
    (_, label, _), options = added[0]
    self.assertNotIn("信念", label)
    self.assertIsNone(options["search"]["belief"])


if __name__ == "__main__":
  unittest.main()
