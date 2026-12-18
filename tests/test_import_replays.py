"""QQ JGS 复盘的解析、裁判核对与分析棋盘导入。测试棋局由裁判生成，不含真实复盘。"""

import json
import unittest
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from junqi import CELLS, PASS_ACTION, QUIET_LIMIT, RESIGN_ACTION, SEATS, board, judge
from junqi.agent import make_policy
from utils import import_replays
from utils.import_layouts import QQ_KINDS
from utils.import_replays import decode_jgs, scenario_record, verify_replay
from utils.web_session import RequestError, Scenario, Workbench, load_scenarios

_RULES = {
  "direction": -1,
  "allow_pass": True,
  "immediate_no_move_elimination": True,
  "last_flag_draw": False,
}
_EXITS = {"FLAG_CAPTURED": 1, "NO_LEGAL_MOVE": 2, "PASS_LIMIT": 3, "RESIGNED": 4}


def new_game(seed):
  return judge.game_from_layouts(judge.random_layouts(seed).tolist(), first=seed % SEATS, **_RULES)


def encode_jgs(game, *, recorder=2, players=("甲", "乙", "丙", "丁"), end=None):
  """把裁判棋谱写成 JGS，席位号与裁判一致。"""
  record = judge.record(game)
  screen = {cell: point for point, cell in import_replays._cells().items()}
  codes = {int(kind): code for code, kind in enumerate(QQ_KINDS, 2)}
  blocks = bytearray()
  for seat in range(SEATS):
    kinds = dict(zip(board()["deployment_cells"][seat].tolist(), record["layouts"][seat]))
    cells = (import_replays._cells()[import_replays._deployment_cell(seat, i)] for i in range(30))
    layout = bytes(codes[int(kinds[cell])] if cell in kinds else 0 for cell in cells)
    name = players[seat].encode("gbk")
    blocks += bytes([seat]) + bytes(7) + name.ljust(20, b"\0") + layout + bytes(30)

  records = []
  replayed = judge.replay(**{**record, "actions": []})
  for action in record["actions"].tolist():
    actor = replayed.turn
    before = replayed.status()["elimination_reasons"]
    replayed.step(int(action))
    after = replayed.status()["elimination_reasons"]
    exits = [(seat, _EXITS[after[seat]]) for seat in range(SEATS) if after[seat] != before[seat]]
    if action >= RESIGN_ACTION:
      exits = [(action - RESIGN_ACTION, _EXITS["RESIGNED"])]
    elif action != PASS_ACTION:
      outcome = int(replayed.observe(history_limit=1)["history"][-1][3])
      src, dst = divmod(int(action), CELLS)
      records.append(bytes([0x5F, outcome, *screen[src], *screen[dst], 0, 0, 0, 0]))
    elif not exits:
      records.append(bytes([0xF5, 2, actor, 1, 0, 0, 0, 0, 0, 0]))
    records += [bytes([0xF5, 3, seat, reason, 0, 0, 0, 0, 0, 0]) for seat, reason in exits]
  if end is None:
    end = 6 if not replayed.done else 2 if replayed.winner < 0 else 4
  records.append(bytes([0xF5, 5, 0, end, 0xFF, 0, 0, 0, 0, 0]))

  header = bytearray(0x20)
  header[:11] = b"QQGame JQS\0"
  header[0x0F], header[0x19] = recorder, SEATS
  header[0x1A:0x1C] = len(records).to_bytes(2, "little")
  body = bytes(header) + bytes(blocks)
  return body.ljust(0x19C, b"\0") + b"".join(records) + bytes(8)


def scripted_game(seed=41, plies=60):
  """一局含走子、碰子、超时跳过和投降的逆时针对局。"""
  game = new_game(seed)
  rng = np.random.default_rng(seed)
  while game.ply < plies and not game.done:
    if game.ply in (5, 11):
      game.step(PASS_ACTION)
    elif game.ply == 20:
      # QQ 只允许在自己的回合投降。
      game.step(RESIGN_ACTION + game.turn)
    else:
      moves = game.legal_actions()
      game.step(int(rng.choice(moves[moves != PASS_ACTION])))
  return game


class JgsTests(unittest.TestCase):
  def test_decoded_replay_matches_the_judge_record(self):
    game = scripted_game()
    replay = decode_jgs(encode_jgs(game))
    record = judge.record(game)
    self.assertEqual(replay.record["actions"], record["actions"].tolist())
    self.assertEqual(replay.record["layouts"], np.asarray(record["layouts"]).tolist())
    self.assertEqual(replay.record["first"], record["first"])
    self.assertEqual({key: replay.record[key] for key in _RULES}, _RULES)
    self.assertEqual((replay.players, replay.recorder), (("甲", "乙", "丙", "丁"), 2))
    self.assertIn(PASS_ACTION, replay.record["actions"])
    self.assertEqual(sum(action >= RESIGN_ACTION for action in replay.record["actions"]), 1)
    final = verify_replay(replay)
    self.assertEqual(final.status(), game.status())
    np.testing.assert_array_equal(final.observe()["cells"], game.observe()["cells"])

  def test_verification_rejects_results_the_judge_does_not_reproduce(self):
    game = scripted_game()
    data = bytearray(encode_jgs(game))
    first_move = next(offset for offset in range(0x19C, len(data) - 8, 10) if data[offset] == 0x5F)
    data[first_move + 1] ^= 1
    with self.assertRaisesRegex(ValueError, "QQ outcome"):
      verify_replay(decode_jgs(bytes(data)))
    # QQ 宣布分出胜负而裁判认为棋局仍在进行。
    with self.assertRaisesRegex(ValueError, "no winner"):
      verify_replay(decode_jgs(encode_jgs(game, end=4)))

  def test_malformed_files_are_rejected(self):
    data = encode_jgs(scripted_game(plies=8))
    two_players = bytearray(data)
    two_players[0x20 + 88] = 255
    for broken in (b"", data[:-1], b"QQGame JQL" + data[10:], bytes(two_players)):
      with self.assertRaises(ValueError):
        decode_jgs(broken)

  def test_directory_import_keeps_only_verified_games_of_the_named_recorder(self):
    with TemporaryDirectory() as tmp:
      source = Path(tmp)
      (source / "kept.jgs").write_bytes(encode_jgs(scripted_game(41)))
      (source / "other.JGS").write_bytes(encode_jgs(scripted_game(43), recorder=1))
      (source / "broken.jgs").write_bytes(encode_jgs(scripted_game(47), end=4))
      (source / "junk.jgs").write_bytes(b"junk")
      (source / "notes.txt").write_text("ignored", encoding="utf-8")
      records, stats = import_replays.import_replays(source, players=("丙",))
      self.assertEqual([record["metadata"]["title"] for record in records], ["kept"])
      self.assertEqual(
        {key: stats[key] for key in ("jgs_files", "imported", "undecoded", "other_recorder")},
        {"jgs_files": 4, "imported": 1, "undecoded": 1, "other_recorder": 1},
      )
      self.assertEqual(stats["rejected"], 1)
      json.dumps(records)
      # 导出的记录与直接读取 JGS 得到同一份棋谱。
      output = source / "records.json"
      output.write_text(json.dumps(records), encoding="utf-8")
      loaded = load_scenarios([output, source / "kept.jgs"])
      self.assertEqual(loaded[0].actions, loaded[1].actions)
      self.assertEqual(loaded[0].metadata["id"], loaded[1].metadata["id"])


class RuleTests(unittest.TestCase):
  def test_resignation_is_recorded_and_replayed(self):
    game = new_game(7)
    game.step(int(game.legal_actions()[0]))
    turn, quiet = game.turn, int(game.observe()["global"][3])
    resigning = (turn + 1) % SEATS
    self.assertNotIn(RESIGN_ACTION + resigning, game.legal_actions().tolist())
    game.step(RESIGN_ACTION + resigning)
    status = game.status()
    self.assertEqual(status["elimination_reasons"][resigning], "RESIGNED")
    # 不在自己回合的投降不改变轮转，也不计入无碰撞步数。
    self.assertEqual((game.ply, game.turn, int(game.observe()["global"][3])), (2, turn, quiet))
    with self.assertRaises(ValueError):
      game.step(RESIGN_ACTION + resigning)
    record = judge.record(game)
    self.assertEqual(int(record["actions"][-1]), RESIGN_ACTION + resigning)
    self.assertEqual(judge.replay(**record).status(), status)
    game.step(RESIGN_ACTION + (resigning + 2) % SEATS)
    self.assertTrue(game.done)
    self.assertEqual(game.winner, (resigning + 1) % 2)

  def test_quiet_draw_counts_only_moves(self):
    game = new_game(73)
    rng = np.random.default_rng(3)
    moves = 0
    while not game.done:
      if game.ply == 9:
        game.step(PASS_ACTION)
        continue
      cells = game.observe(history_limit=0)["cells"]
      quiet = [
        a for a in game.legal_actions().tolist() if a != PASS_ACTION and cells[a % CELLS, 1] < 0
      ]
      game.step(int(rng.choice(quiet)))
      moves += 1
      self.assertEqual(int(game.observe(history_limit=0)["global"][3]), moves)
    self.assertEqual((moves, game.winner), (QUIET_LIMIT, -1))
    self.assertEqual(game.status()["terminal_reason"], "NO_COLLISION_LIMIT")
    self.assertEqual(game.ply, QUIET_LIMIT + 1)


class WorkbenchImportTests(unittest.TestCase):
  def setUp(self):
    self.app = Workbench([("strong", "强启发式", make_policy("strong"))], None, "随机合法布阵", [])
    self.game = scripted_game()
    self.upload = {"name": "对局 2026.jgs", "jgs": b64encode(encode_jgs(self.game)).decode()}

  def test_uploaded_replay_joins_the_scenario_list_once(self):
    self.assertEqual(self.app.config["scenarios"], [])
    summary = self.app.import_replay(self.upload)
    self.assertEqual((summary["title"], summary["category"]), ("对局 2026", "QQ 复盘"))
    self.assertRegex(summary["id"], r"^2026-[0-9a-f]{8}$")
    self.assertEqual(self.app.import_replay(self.upload), summary)
    self.assertEqual(self.app.config["scenarios"], [summary])

    replay = self.app.scenario_frames(summary["id"])
    frames = replay["frames"]
    self.assertEqual(len(frames), self.game.ply + 1)
    self.assertIn("甲", replay["metadata"]["description"])
    self.assertEqual(frames[-1]["elimination_reasons"], self.game.status()["elimination_reasons"])
    resigned = frames[21]
    self.assertEqual(resigned["history"][0][1:3], [-1, -1])
    self.assertIn("RESIGNED", resigned["elimination_reasons"])

    for ply in (0, 5, 20, 30):
      analysis = self.app.scenario_analysis(summary["id"], {"ply": ply, "model": "strong"})
      # 投降不在候选走法中，其余实走着法都给出名次。
      self.assertEqual("recorded_move" in analysis, ply != 20)

  def test_invalid_uploads_are_refused(self):
    wrong_result = b64encode(encode_jgs(self.game, end=4)).decode()
    for data in (
      {"jgs": self.upload["jgs"]},
      {"name": "x.jgs"},
      {"name": "x.jgs", "jgs": "!"},
      {"name": "x.jgs", "jgs": b64encode(b"junk").decode()},
      {"name": "x.jgs", "jgs": wrong_result},
    ):
      with self.assertRaises(RequestError):
        self.app.import_replay(data)
    self.assertEqual(self.app.config["scenarios"], [])

  def test_scenarios_accept_resignations_but_not_as_expected_moves(self):
    record = scenario_record(decode_jgs(encode_jgs(self.game)), "game")
    self.assertIsInstance(Scenario.from_record(record), Scenario)
    record["metadata"]["expected_actions"] = [RESIGN_ACTION]
    with self.assertRaises(ValueError):
      Scenario.from_record(record)


if __name__ == "__main__":
  unittest.main()
