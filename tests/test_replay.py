"""Check the replay exporter against the referee's public observations."""

import json
import unittest
from pathlib import Path

import numpy as np

from junqi import CELLS, NO_ACTION, PASS_ACTION, Game, Kind, Outcome, judge
from utils.replay import build_replay, render_html


def json_record(game):
  record = judge.record(game)
  return {
    key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in record.items()
  }


class ReplayTests(unittest.TestCase):
  def test_pass_replays_as_a_ply_and_fifth_pass_eliminates_the_actor(self):
    game = Game(27, allow_pass=True)
    for _ in range(17):
      game.step(PASS_ACTION)
    record = json_record(game)
    self.assertTrue(record["allow_pass"])
    self.assertEqual(record["actions"], [PASS_ACTION] * 17)
    restored = judge.replay(**record)
    self.assertEqual(restored.pass_remaining, game.pass_remaining)
    frames = build_replay(record)["frames"]
    self.assertEqual(frames[1]["pieces"], frames[0]["pieces"])
    self.assertTrue(frames[17]["event"]["pass"])
    self.assertEqual(frames[17]["event"]["eliminated"], [0])
    self.assertFalse(frames[17]["alive"][0])

  def test_legacy_fixture_keeps_its_original_elimination_frame(self):
    path = Path(__file__).with_name("fixtures") / "flag-capture-inventory.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    legacy = build_replay(record)
    immediate = build_replay({**record, "immediate_no_move_elimination": True})
    # 第 427 步后东席已经无步；旧棋谱须保留其轮到之前仍在盘面的历史。
    before_turn = legacy["frames"][427]
    after_move = immediate["frames"][427]
    self.assertTrue(before_turn["alive"][1])
    self.assertEqual(before_turn["elimination_reasons"][1], "NONE")
    self.assertFalse(after_move["alive"][1])
    self.assertEqual(after_move["elimination_reasons"][1], "NO_LEGAL_MOVE")

  def test_record_and_replay_preserve_elimination_timing(self):
    layouts = judge.record(Game(27))["layouts"]
    for immediate, last_flag_draw, direction in ((False, True, -1), (True, False, 1)):
      with self.subTest(immediate=immediate, last_flag_draw=last_flag_draw, direction=direction):
        game = judge.game_from_layouts(
          layouts,
          first=2,
          immediate_no_move_elimination=immediate,
          last_flag_draw=last_flag_draw,
          direction=direction,
        )
        game.step(int(game.legal_actions()[0]))
        record = json_record(game)
        self.assertIs(record["immediate_no_move_elimination"], immediate)
        self.assertIs(record["last_flag_draw"], last_flag_draw)
        restored = judge.replay(**record)
        self.assertIs(judge.record(restored)["immediate_no_move_elimination"], immediate)
        self.assertIs(judge.record(restored)["last_flag_draw"], last_flag_draw)
        self.assertEqual(restored.direction, direction)
        np.testing.assert_array_equal(restored.observe()["cells"], game.observe()["cells"])
        exported = build_replay(record)
        self.assertIs(exported["immediate_no_move_elimination"], immediate)
        self.assertIs(exported["last_flag_draw"], last_flag_draw)
        self.assertEqual(exported["direction"], direction)
        self.assertEqual(exported["frames"][-1]["turn"], game.turn)

    legacy = json_record(judge.game_from_layouts(layouts, immediate_no_move_elimination=False))
    del legacy["immediate_no_move_elimination"]
    del legacy["last_flag_draw"]
    self.assertIs(judge.record(judge.replay(**legacy))["immediate_no_move_elimination"], False)
    self.assertIs(build_replay(legacy)["immediate_no_move_elimination"], False)
    self.assertIs(judge.record(judge.replay(**legacy))["last_flag_draw"], False)
    self.assertIs(build_replay(legacy)["last_flag_draw"], False)
    self.assertIs(
      judge.record(judge.game_from_layouts(layouts))["immediate_no_move_elimination"], True
    )
    for field in ("immediate_no_move_elimination", "last_flag_draw"):
      for invalid in (None, 0, 1, "false"):
        with self.subTest(field=field, invalid=invalid):
          bad_record = {**legacy, field: invalid}
          with self.assertRaisesRegex(TypeError, f"{field} must be a boolean"):
            judge.replay(**bad_record)
          with self.assertRaisesRegex(TypeError, f"{field} must be a boolean"):
            judge.game_from_layouts(layouts, **{field: invalid})
          with self.assertRaisesRegex(ValueError, f"{field} must be a boolean"):
            build_replay(bad_record)

  def test_frames_match_referee_and_all_seat_views(self):
    game = Game(27, first=3)
    live = [judge.snapshot(game)]
    views = [self.views(game)]
    rng = np.random.default_rng(63)
    for _ in range(30):
      action = rng.choice(game.legal_actions())
      game.step(int(action))
      live.append(judge.snapshot(game))
      views.append(self.views(game))
    record = json_record(game)
    self.assertIs(record["immediate_no_move_elimination"], True)
    data = build_replay(record)
    self.assertEqual(len(data["frames"]), len(record["actions"]) + 1)
    self.assertIsNone(data["frames"][0]["event"])
    for index, (frame, state, all_views) in enumerate(zip(data["frames"], live, views)):
      contents = [tuple(piece[:2]) if piece is not None else (-1, -1) for piece in frame["pieces"]]
      np.testing.assert_array_equal(contents, state["board"])
      self.assertEqual(frame["turn"], state["turn"])
      self.assertEqual(frame["flags"], state["revealed_flags"])
      self.assertEqual(frame["terminal_reason"], state["terminal_reason"])
      self.assertEqual(frame["elimination_reasons"], state["elimination_reasons"])
      for seat, obs in enumerate(all_views):
        for cell, piece in enumerate(frame["pieces"]):
          self.assertEqual(obs["cells"][cell, 1], -1 if piece is None else piece[0])
          if piece is not None:
            owner, kind, moved, known = piece
            self.assertEqual(obs["cells"][cell, 2], kind if owner == seat else -1)
            self.assertEqual(
              obs["cells"][cell, 3],
              11 if frame["flags"][owner] == cell else 0 if known else -1,
            )
            self.assertEqual(obs["cells"][cell, 4], moved)
        if index:
          actual = frame["event"]
          expected = obs["history"][-1].tolist()
          self.assertEqual([actual[k] for k in ("actor", "src", "dst", "outcome")], expected[:4])
          self.assertEqual(actual["flags"], expected[4:8])
          self.assertEqual(sum(1 << x for x in actual["eliminated"]), expected[8])

  @staticmethod
  def views(game):
    return [judge.observe_for(game, seat, history_limit=1) for seat in range(4)]

  def test_reject_invalid_record_and_escape_annotations(self):
    record = json_record(Game(12))
    with self.assertRaisesRegex(ValueError, "ply 1"):
      build_replay({**record, "actions": [NO_ACTION]})
    with self.assertRaisesRegex(ValueError, "unsupported ruleset"):
      build_replay({**record, "ruleset": "unknown"})
    with self.assertRaisesRegex(ValueError, "highlight ply"):
      build_replay({**record, "metadata": {"highlights": [{"ply": 1}]}})

    hostile = '</script><script>alert("injected")</script>'
    data = build_replay({**record, "metadata": {"title": hostile}})
    html = render_html(data)
    self.assertNotIn(hostile, html)
    self.assertNotIn("__REPLAY_DATA__", html)
    payload = html.split('<script id="replay-data" type="application/json">', 1)[1]
    self.assertEqual(json.loads(payload.split("</script>", 1)[0])["title"], hostile)

  def test_example_record_finishes(self):
    record_file = Path(__file__).resolve().parents[1] / "utils/assets/replays/ai-vs-random.json"
    data = build_replay(json.loads(record_file.read_text(encoding="utf-8")))
    self.assertTrue(data["frames"][-1]["done"])
    self.assertEqual(data["frames"][-1]["terminal_reason"], "TEAM_ELIMINATED")
    winner = data["frames"][-1]["winner"]
    self.assertGreaterEqual(winner, 0)
    self.assertIn("AI", data["teams"][winner])
    self.assertEqual(len(data["frames"][0]["pieces"]), CELLS)
    self.assertEqual([entry["ply"] for entry in data["highlights"]], [194, 224, 245, 275])
    for ply, actor, defender in ((194, 2, 3), (245, 0, 1)):
      frame = data["frames"][ply]
      event = frame["event"]
      self.assertEqual(event["outcome"], Outcome.BOTH_REMOVED)
      self.assertEqual(event["actor"], actor)
      self.assertGreaterEqual(event["flags"][actor], 0)
      self.assertGreaterEqual(event["flags"][defender], 0)
    for ply, defender in ((224, 3), (275, 1)):
      frame = data["frames"][ply]
      event = frame["event"]
      previous = data["frames"][ply - 1]
      self.assertEqual(previous["pieces"][event["dst"]][:2], [defender, Kind.FLAG])
      self.assertEqual(event["outcome"], Outcome.ATTACKER_WINS)
      self.assertEqual(event["eliminated"], [defender])
      self.assertEqual(frame["elimination_reasons"][defender], "FLAG_CAPTURED")


if __name__ == "__main__":
  unittest.main()
