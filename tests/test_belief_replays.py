"""复盘转信念帧：标签取真实阵型，帧要能和自对弈帧混在一起训练。测试棋局由裁判生成。"""

import numpy as np
import pytest
import torch
from test_belief_train import UniformPolicy, small_model
from test_import_replays import encode_jgs, new_game, scripted_game

from junqi import SEATS, judge
from junqi.belief_train import _merge_frames, collect_four_dark, score_four_dark
from junqi.search import belief_frame
from utils import belief_replays
from utils.belief_replays import FRAME_KEYS, ReplaySource, collect_frames, game_frames


def write_replays(directory, seeds, plies=72):
  """把裁判下出来的对局写成 JGS，返回路径和每局的棋谱。"""
  paths, records = [], []
  for seed in seeds:
    game = scripted_game(seed, plies) if seed % 2 else new_game(seed)
    if seed % 2 == 0:
      rng = np.random.default_rng(seed)
      while game.ply < plies and not game.done:
        game.step(int(rng.choice(game.legal_actions())))
    path = directory / f"junqi-{seed}.jgs"
    path.write_bytes(encode_jgs(game))
    paths.append(path)
    records.append(judge.record(game))
  return paths, records


def test_labels_are_the_other_seats_true_layouts_in_decode_order(tmp_path):
  paths, records = write_replays(tmp_path, [4])
  seat = int(np.random.default_rng(3).integers(SEATS))
  order, _ = belief_frame(seat, records[0].get("direction", 1))
  expected = np.asarray(records[0]["layouts"], dtype=np.uint8).reshape(-1)[order]

  frames = game_frames(paths[0], 8, sample_every=1, rng=np.random.default_rng(3))

  assert frames
  for frame in frames:
    assert np.array_equal(frame["labels"], expected)


def test_frames_satisfy_the_candidate_and_inventory_checks(tmp_path):
  paths, _ = write_replays(tmp_path, [4, 5, 6])
  data = collect_frames(paths, 8, sample_every=2, seed=[1, 2])

  assert sorted(data) == sorted(FRAME_KEYS)
  assert len({len(data[key]) for key in FRAME_KEYS}) == 1

  # score_four_dark 会在真值与候选集或剩余库存冲突时抛错，跑通就等于逐枚核对过。
  stats = score_four_dark(small_model(), data, np.arange(len(data["labels"])), torch.device("cpu"))
  assert stats is not None
  assert np.isfinite(float(stats[0].detach())) and 0 <= float(stats[2]) <= 1


def test_replay_frames_merge_with_self_play_frames(tmp_path):
  paths, _ = write_replays(tmp_path, [7, 8])
  replay = collect_frames(paths, 8, sample_every=2, seed=[3, 4])
  selfplay = collect_four_dark(
    UniformPolicy(), None, 8, games=2, sample_every=4, seed=[5], allow_pass=False
  )

  merged = _merge_frames(selfplay, replay)

  assert len(merged["labels"]) == len(selfplay["labels"]) + len(replay["labels"])
  assert "game" not in merged
  stats = score_four_dark(
    small_model(), merged, np.arange(len(merged["labels"])), torch.device("cpu")
  )
  assert stats is not None


def test_merge_refuses_frames_that_lack_the_observation(tmp_path):
  paths, _ = write_replays(tmp_path, [9])
  replay = collect_frames(paths, 8, sample_every=2, seed=[6])
  with pytest.raises(ValueError, match="replay frames lack"):
    _merge_frames(replay, {"labels": replay["labels"]})


def test_training_takes_what_was_asked_and_redraws_with_a_new_seed(tmp_path):
  paths, _ = write_replays(tmp_path, [10, 11, 12, 13])
  source = ReplaySource(paths, sample_every=2)

  first = source.training(9, [1], history_length=8)
  again = source.training(9, [1], history_length=8)
  other = source.training(9, [2], history_length=8)

  assert len(first["labels"]) == 9
  assert np.array_equal(first["labels"], again["labels"])
  assert not np.array_equal(first["labels"], other["labels"])


def test_validation_is_split_across_ranks_and_held_fixed(tmp_path):
  paths, _ = write_replays(tmp_path, [14, 15, 16, 17])
  shards = [
    ReplaySource(paths, sample_every=2, validation_paths=paths, rank=rank, world_size=2)
    for rank in range(2)
  ]

  assert [len(shard.validation_paths) for shard in shards] == [2, 2]
  assert not set(shards[0].validation_paths) & set(shards[1].validation_paths)
  held = shards[0].validation(history_length=8)
  assert held is not None
  assert held["labels"] is shards[0].validation(history_length=8)["labels"]
  assert ReplaySource(paths, sample_every=2).validation(history_length=8) is None


def test_names_come_from_the_split_when_an_index_is_given(tmp_path):
  paths, _ = write_replays(tmp_path, [18, 19])
  index = tmp_path / "index.json"
  index.write_text('{"splits": {"train": ["junqi-18"], "holdout": ["junqi-19.jgs"]}}', "utf-8")

  assert belief_replays.replay_names(tmp_path, index, "train") == [paths[0]]
  assert belief_replays.replay_names(tmp_path, index, "holdout") == [paths[1]]
  assert sorted(belief_replays.replay_names(tmp_path)) == sorted(paths)
