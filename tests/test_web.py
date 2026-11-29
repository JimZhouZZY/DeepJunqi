"""Check referee privacy, canonical analysis, and browser request validation."""

import json
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import numpy as np

from junqi import SEATS, Game, judge, transform_action
from junqi.agent import make_policy
from utils.web import Handler, RequestError, Scenario, Workbench, load_scenarios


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
    for immediate in (False, True):
      with self.subTest(immediate=immediate):
        record = {**self.record, "immediate_no_move_elimination": immediate}
        scenario = Scenario.from_record(record)
        self.assertIs(scenario.immediate_no_move_elimination, immediate)
        for ply in range(len(record["actions"]) + 1):
          game = scenario.game_at(ply)
          self.assertIs(judge.record(game)["immediate_no_move_elimination"], immediate)
    legacy = {
      key: value for key, value in self.record.items() if key != "immediate_no_move_elimination"
    }
    self.assertIs(Scenario.from_record(legacy).immediate_no_move_elimination, False)
    for invalid in (None, 0, 1, "false"):
      with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "must be a boolean"):
        Scenario.from_record({**self.record, "immediate_no_move_elimination": invalid})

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
      )
      self.assertEqual(frame["legal"], [])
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


class WebTests(unittest.TestCase):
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
      self.assertIn(event[1] * len(state["cells"]) + event[2], best)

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
    expected_global[3] = 2 - 1 / 70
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
    self.assertAlmostEqual(state["quiet_observed"], 70 * (1 - (69 / 70) ** 3.5))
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
        finally:
          connection.close()
      finally:
        server.shutdown()
        serving.join()


if __name__ == "__main__":
  unittest.main()
