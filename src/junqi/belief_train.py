"""Train a two-dark model to predict the identities of surviving enemy pieces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import judge
from .agent import load_move_model, select_actions
from .arena import checkpoint_setups
from .checkpoint import atomic_save
from .setup_train import canonical_to_engine_layouts
from .two_dark_coordinates import BOARD_XY, LEGACY_ZERO

TWO = judge.two_dark
CELLS, PIECE_KINDS = TWO.CELLS, TWO.PIECE_KINDS
PIECES = len(TWO.DEPLOYMENT_CELLS)


class TwoDarkBeliefNet(nn.Module):
  """Score each enemy origin token using the current public board and history."""

  def __init__(self, history=32, width=96, depth=2, heads=4):
    super().__init__()
    self.history = history
    self.register_buffer("kind_bits", 1 << torch.arange(PIECE_KINDS), persistent=False)
    self.register_buffer("cell_ids", torch.arange(CELLS), persistent=False)
    self.cell_input = nn.Linear(8 + PIECE_KINDS + 2 * history, width)
    self.candidate_input = nn.Linear(PIECE_KINDS, width)
    self.board_position = nn.Embedding(CELLS, width)
    self.token_position = nn.Parameter(torch.randn(PIECES, width) * 0.05)
    self.dead = nn.Parameter(torch.zeros(1, 1, width))
    self.layers = nn.Sequential(
      *(
        nn.TransformerEncoderLayer(
          width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True
        )
        for _ in range(depth)
      ),
      nn.LayerNorm(width),
    )
    self.head = nn.Linear(width, PIECE_KINDS)

  def forward(self, observation, positions, masks):
    cells, events = observation["cells"], observation["history"]
    squares = self.cell_ids[None, :, None]
    history = (squares == events[:, None, :, 2]).float()
    origins = (squares == events[:, None, :, 1]).float()
    support = (observation["piece_support"][..., None].long() & self.kind_bits) != 0
    scaled = cells.float() / 12
    board = self.cell_input(
      torch.cat(
        (
          scaled,
          support.float(),
          history - origins,
          history * events[:, None, :, 3].clamp_min(0) / 3,
        ),
        dim=-1,
      )
    )
    board = board + self.board_position(self.cell_ids)
    seen = board.gather(1, positions.clamp_min(0)[..., None].expand(-1, -1, board.shape[-1]))
    seen = torch.where(positions[..., None] >= 0, seen, self.dead)
    allowed = (masks[..., None].long() & self.kind_bits) != 0
    tokens = seen + self.token_position + self.candidate_input(allowed.float())
    return self.head(self.layers(torch.cat((board, tokens), dim=1))[:, -PIECES:])


@torch.no_grad()
def collect(model, checkpoint, args, device):
  """Labels come from the sampled layout; network inputs use only the active seat's view."""
  setups = checkpoint_setups(checkpoint, 2 * args.envs, device, args.seed, args.layout_library)
  layouts = canonical_to_engine_layouts(setups.reshape(args.envs, 2, PIECES))
  first = np.arange(args.envs) % 2
  saved = checkpoint["config"]
  batch = judge.CudaBatch(
    layouts,
    first=first,
    ruleset=TWO.RULESET,
    device=device,
    history_limit=model.history_length,
    repetition_rule=saved.get("repetition_rule", "threefold"),
    no_combat_limit=saved.get("no_combat_limit", 200),
    ply_limit=saved.get("max_plies", TWO.MAX_PLY),
  )
  # A public token is an army/slot pair, independent of the corresponding kind.
  red = np.asarray(TWO.DEPLOYMENT_CELLS)
  black = np.sort(CELLS - 1 - red)
  tokens = np.full((args.envs, CELLS), -1, dtype=np.int32)
  tokens[:, np.r_[red, black]] = np.arange(2 * PIECES)
  offsets = np.arange(PIECES)
  frames = []
  for ply in range(args.plies):
    obs, legal, counts = batch.read()
    active = obs["global"][:, 4] == 0
    ids = torch.where(active)[0].cpu().numpy()
    if not len(ids):
      break
    if ply % args.sample_every == 0:
      seat = (first[ids] + ply) % 2
      enemy = 1 - seat
      board_tokens = tokens[ids]
      matches = board_tokens[:, None, :] == (enemy[:, None] * PIECES + offsets)[:, :, None]
      present = matches.any(axis=-1)
      squares = matches.argmax(axis=-1)
      relative = np.where(seat[:, None] == 0, squares, CELLS - 1 - squares)
      masks = obs["piece_support"][ids].cpu().numpy()
      masks = np.where(present, np.take_along_axis(masks, relative, axis=1), 0)
      frames.append(
        {
          **{key: value[ids].cpu() for key, value in obs.items()},
          "positions": torch.from_numpy(np.where(present, relative, -1)),
          "masks": torch.from_numpy(masks),
          "labels": torch.from_numpy(layouts[ids, enemy].astype(np.int64)),
          "game": torch.from_numpy(ids),
        }
      )
    choices = select_actions(model, obs, legal, counts, active, False, device)
    actions = legal.gather(1, choices[:, None]).squeeze(1)
    batch.step(actions.masked_fill(~active, -1))
    red_view, _, _ = batch.read(viewer=0)
    events = red_view["history"][ids, -1].cpu().numpy()
    source, destination, result = events[:, 1:4].T
    attacker = tokens[ids, source]
    tokens[ids, source] = -1
    survived = result <= 1
    tokens[ids[survived], destination[survived]] = attacker[survived]
    both_died = result == 3
    tokens[ids[both_died], destination[both_died]] = -1
  batch.check()
  if not frames:
    raise ValueError("self-play yielded no belief samples")
  return {key: torch.cat([frame[key] for frame in frames]) for key in frames[0]}


def score(model, data, rows, device):
  def take(key):
    return data[key][rows].to(device)

  observation = {key: take(key) for key in ("cells", "history", "piece_support")}
  masks = take("masks")
  labels = take("labels")
  bits = 1 << torch.arange(PIECE_KINDS, device=device)
  allowed = (masks.long()[..., None] & bits) != 0
  present = take("positions") >= 0
  if not bool(allowed.gather(-1, labels[..., None]).squeeze(-1)[present].all()):
    raise ValueError("a live enemy's label conflicts with the judge's public candidate mask")
  choices = allowed.sum(dim=-1)
  ambiguous = choices > 1
  if not bool(ambiguous.any()):
    return None
  logits = model(observation, take("positions"), masks)[ambiguous]
  filtered = logits.masked_fill(~allowed[ambiguous], -torch.inf)
  target = labels[ambiguous]
  return (
    F.cross_entropy(filtered, target),
    choices[ambiguous].float().log().mean(),
    (filtered.argmax(-1) == target).float().mean(),
    len(target),
  )


def train(args):
  device = torch.device(args.device)
  torch.manual_seed(args.seed)
  move, checkpoint, weights = load_move_model(
    args.checkpoint,
    device,
    ruleset=TWO.RULESET,
    use_ema=True,
    coordinate_format=args.coordinate_format,
  )
  data = collect(move, checkpoint, args, device)
  config = dict(history=move.history_length, width=args.width)
  del move
  model = TwoDarkBeliefNet(**config).to(device)
  optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
  validation = data["game"] % 5 == 0
  train_rows = torch.where(~validation)[0]
  valid_rows = torch.where(validation)[0]
  if not len(train_rows) or not len(valid_rows):
    raise ValueError("belief training requires separate training and validation games")
  for epoch in range(1, args.epochs + 1):
    model.train()
    for rows in train_rows[torch.randperm(len(train_rows))].split(args.batch_size):
      stats = score(model, data, rows, device)
      if stats is not None:
        optimizer.zero_grad(set_to_none=True)
        stats[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
    model.eval()
    with torch.no_grad():
      values = []
      for rows in valid_rows.split(args.batch_size):
        stats = score(model, data, rows, device)
        if stats is not None:
          values.append([float(value) for value in stats])
    if not values:
      raise ValueError("validation games contained no ambiguous surviving pieces")
    metrics = np.asarray(values)
    nll, uniform, accuracy = np.average(metrics[:, :3], weights=metrics[:, 3], axis=0)
    print(
      json.dumps(
        {
          "epoch": epoch,
          "nll": nll,
          "mask_uniform_nll": uniform,
          "accuracy": accuracy,
          "ambiguous_labels": int(metrics[:, 3].sum()),
        }
      ),
      flush=True,
    )
  atomic_save(
    {
      "format": "two-dark-belief-v1",
      "config": config,
      "model": model.state_dict(),
      "move_update": int(checkpoint["update"]),
      "move_weights": weights,
    },
    args.output,
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--layout-library", type=Path)
  parser.add_argument("--coordinate-format", choices=(BOARD_XY, LEGACY_ZERO))
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--envs", type=int, default=128)
  parser.add_argument("--plies", type=int, default=128)
  parser.add_argument("--sample-every", type=int, default=4)
  parser.add_argument("--epochs", type=int, default=3)
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--width", type=int, default=96)
  parser.add_argument("--seed", type=int, default=1729)
  args = parser.parse_args()
  if min(args.plies, args.sample_every, args.epochs, args.batch_size) < 1 or args.envs < 2:
    parser.error("require at least two environments and positive training dimensions")
  if args.output.exists():
    parser.error("--output would overwrite an existing file")
  train(args)


if __name__ == "__main__":
  main()
