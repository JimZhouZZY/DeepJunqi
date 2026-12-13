"""用真人复盘的局面补充四暗信念网络的训练。

信念网络的标签就是对家三席的真实开局阵型，而复盘里这份阵型是现成的，
所以一局复盘能和一局自对弈产出完全同样的样本：输入取某一席看得见的部分，
标签取其余三席按解码顺序排好的真实兵种。核心训练器不认识 JGS，
这里把取帧包成一个来源对象注入进去，网络的历史长度由训练器回传。
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

from junqi import LAYOUT_SIZE, SEATS, belief_train
from junqi.belief_train import OBSERVATION_KEYS, PIECE_KEYS
from junqi.search import belief_frame, belief_inputs, build_constraints, information_states
from utils.import_replays import decode_jgs

FRAME_KEYS = ("labels", *OBSERVATION_KEYS, *(f"piece_{key}" for key in PIECE_KEYS))


def replay_names(source, index=None, split="train"):
  """复盘档案的路径清单：给了索引就按划分取名字，否则扫整个目录。"""
  source = Path(source)
  if index is None:
    return sorted(source.glob("*.jgs"))
  names = json.loads(Path(index).read_text(encoding="utf-8"))["splits"][split]
  return [source / (name if name.endswith(".jgs") else f"{name}.jgs") for name in names]


def game_frames(path, history_length, *, sample_every, rng):
  """一局复盘里随机一席的信念帧，输入只含该席可见的信息。"""
  record = decode_jgs(Path(path).read_bytes()).record
  layouts = np.asarray(record["layouts"], dtype=np.uint8)
  if layouts.shape != (SEATS, LAYOUT_SIZE):
    raise ValueError("replay layouts do not cover four seats")
  seat = int(rng.integers(SEATS))
  order, _ = belief_frame(seat, record.get("direction", 1))
  labels = layouts.reshape(-1)[order]
  phase = int(rng.integers(sample_every))
  frames = []
  for turn, state in enumerate(information_states(record, seat, history_length)):
    if turn % sample_every != phase:
      continue
    pieces = belief_inputs(state, build_constraints(state))
    frames.append(
      {
        **{key: state.observation[key] for key in OBSERVATION_KEYS},
        **{f"piece_{key}": pieces[key] for key in PIECE_KEYS},
        "labels": labels,
      }
    )
  return frames


def stack_frames(frames):
  if not frames:
    raise ValueError("replays yielded no belief frames")
  return {key: np.stack([frame[key] for frame in frames]) for key in FRAME_KEYS}


def collect_frames(paths, history_length, *, sample_every, seed, wanted=None):
  """沿着打乱后的档案逐局取帧；给了 `wanted` 就攒够即停，否则全取。"""
  rng = np.random.default_rng(seed)
  frames = []
  for position in rng.permutation(len(paths)):
    try:
      frames.extend(
        game_frames(paths[position], history_length, sample_every=sample_every, rng=rng)
      )
    except (ValueError, OSError, KeyError, IndexError):
      continue
    if wanted is not None and len(frames) >= wanted:
      break
  return stack_frames(frames if wanted is None else frames[:wanted])


class ReplaySource:
  """注入给 `train_four_dark` 的复盘来源。

  训练帧每轮重抽：档案顺序、取样席位和相位都跟着种子变，同一批棋谱不会
  每轮都给出同一批帧。验证帧只算一次就存住，按 rank 切开，合起来是完整那份。
  """

  def __init__(self, paths, *, sample_every, validation_paths=(), seed=0, rank=0, world_size=1):
    if not paths:
      raise ValueError("no replay files to learn from")
    self.paths = list(paths)
    self.sample_every = sample_every
    self.validation_paths = [
      path for position, path in enumerate(validation_paths) if position % world_size == rank
    ]
    self.seed = seed
    self._validation = None

  def training(self, frames, seed, *, history_length):
    return collect_frames(
      self.paths,
      history_length,
      sample_every=self.sample_every,
      seed=seed,
      wanted=frames,
    )

  def validation(self, *, history_length):
    if not self.validation_paths:
      return None
    if self._validation is None:
      self._validation = collect_frames(
        self.validation_paths,
        history_length,
        sample_every=self.sample_every,
        seed=[self.seed, 0, 0, 4],
      )
    return self._validation


def main(argv=None):
  parser = belief_train.four_dark_parser()
  parser.add_argument("--replays", type=Path, required=True, help="训练用复盘所在目录")
  parser.add_argument("--replay-index", type=Path, help="dataset/index.json，按划分取名字")
  parser.add_argument("--replay-split", default="train")
  parser.add_argument("--validation-replays", type=Path, help="真人验证用的复盘目录")
  parser.add_argument("--validation-replay-games", type=int, default=400)
  parser.add_argument("--replay-sample-every", type=int, help="复盘取帧的间隔，默认跟自对弈一致")
  args = belief_train.validate_four_dark(parser, parser.parse_args(argv))
  if args.replay_share <= 0 and args.validation_replays is None:
    parser.error("nothing to do: give --replay-share or --validation-replays")

  rank = int(os.environ.get("RANK", "0"))
  world_size = int(os.environ.get("WORLD_SIZE", "1"))
  try:
    validation_paths = (
      [] if args.validation_replays is None else replay_names(args.validation_replays)
    )
    source = ReplaySource(
      replay_names(args.replays, args.replay_index, args.replay_split),
      sample_every=args.replay_sample_every or args.sample_every,
      validation_paths=validation_paths[: args.validation_replay_games],
      seed=args.seed,
      rank=rank,
      world_size=world_size,
    )
    print(
      json.dumps(
        {
          "rank": rank,
          "phase": "replay_source",
          "training_games": len(source.paths),
          "validation_games": len(source.validation_paths),
          "replay_share": args.replay_share,
        }
      ),
      file=sys.stderr,
      flush=True,
    )
    belief_train.train_four_dark(args, source)
  except (ValueError, OSError) as error:
    parser.error(str(error))


if __name__ == "__main__":
  main()
