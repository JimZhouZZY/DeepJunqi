"""Train a two-dark setup policy against a frozen GPU move policy."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from junqi import LAYOUT_SIZE
from junqi.networks import AtaraxosSetupNet
from junqi.two_dark_networks import AtaraxosTwoMoveNet
from junqi.two_dark_setup import canonical_to_engine_layouts, sample_setup_pool
from utils.cuda_two_rollout import CudaTwoBatch


def sample_layouts(model, count, rng, device, temperature):
  samples = sample_setup_pool(model, count, rng, device, temperature)
  return (
    samples.layouts,
    samples.selected_log_probs.sum(dim=1),
    samples.selected_log_probs,
  )


def load_move(path, device):
  checkpoint = torch.load(path, map_location=device, weights_only=False)
  config = checkpoint["config"]
  model = AtaraxosTwoMoveNet(
    width=int(config["width"]),
    history_length=int(config["history_limit"]),
    depth=int(config["depth"]),
    heads=int(config["heads"]),
  ).to(device)
  model.load_state_dict(checkpoint.get("ema_model", checkpoint["model"]))
  model.eval()
  return model, int(config["history_limit"])


def play_selfplay(move_model, layouts, first, history_limit, device, max_plies, seed):
  from tools.evaluate_two_dark import select_actions

  batch = CudaTwoBatch(
    canonical_to_engine_layouts(layouts),
    first=first,
    history_limit=history_limit,
    legal_width=512,
    device=device,
  )
  size = len(layouts)
  with torch.inference_mode():
    for _ in range(max_plies):
      observation, legal, counts = batch.read()
      active = observation["global"][:, 4] == 0
      if not bool(active.any()):
        break
      first_tensor = torch.as_tensor(first, device=device, dtype=torch.int32)
      acting = (first_tensor + observation["global"][:, 2]) % 2
      selected = torch.zeros(size, dtype=torch.long, device=device)
      selected += select_actions(move_model, observation, legal, counts, active & (acting == 0), False, device)
      selected += select_actions(move_model, observation, legal, counts, active & (acting == 1), False, device)
      actions = legal.gather(1, selected[:, None]).squeeze(1).to(torch.int32)
      actions = torch.where(active, actions, torch.full_like(actions, -1))
      batch.step(actions)
  final, _, _ = batch.read(viewer=0)
  batch.check()
  done = final["global"][:, 4] != 0
  winner = final["global"][:, 5]
  return torch.where(done & (winner == 0), 1.0, torch.where(done & (winner == 1), -1.0, 0.0))


def save_bank(setup_model, path, count, seed, device, temperature):
  setup_model.eval()
  rng = np.random.default_rng(seed)
  with torch.inference_mode():
    layouts, _, _ = sample_layouts(setup_model, count * 2, rng, device, temperature)
  np.savez_compressed(
    path,
    layouts=canonical_to_engine_layouts(layouts.reshape(count, 2, LAYOUT_SIZE)),
  )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--move-checkpoint", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--layout-bank", required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--updates", type=int, default=18)
  parser.add_argument("--games", type=int, default=256)
  parser.add_argument("--minibatch", type=int, default=64)
  parser.add_argument("--lr", type=float, default=5e-5)
  parser.add_argument("--temperature", type=float, default=1.0)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--seed", type=int, default=20261123)
  parser.add_argument("--bank-size", type=int, default=8192)
  args = parser.parse_args()
  device = torch.device(args.device)
  torch.cuda.set_device(device)
  move_model, history_limit = load_move(args.move_checkpoint, device)
  setup_model = AtaraxosSetupNet(width=512, depth=4, heads=8).to(device)
  optimizer = torch.optim.Adam(setup_model.parameters(), lr=args.lr)
  rng = np.random.default_rng(args.seed)
  setup_model.train()
  for update in range(1, args.updates + 1):
    layouts_flat, log_prob_flat, _ = sample_layouts(
      setup_model, args.games * 2, rng, device, args.temperature
    )
    layouts = layouts_flat.reshape(args.games, 2, LAYOUT_SIZE)
    first = (np.arange(args.games, dtype=np.uint8) + np.uint8(update % 2)) % 2
    outcomes = play_selfplay(
      move_model, layouts, first, history_limit, device, args.max_plies, args.seed + update
    )
    rewards = torch.stack((outcomes, -outcomes), dim=1).reshape(-1)
    centered = rewards - rewards.mean()
    loss = -(centered.detach() * log_prob_flat).mean()
    entropy = -(log_prob_flat / LAYOUT_SIZE).mean()
    total = loss - 0.01 * entropy
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(setup_model.parameters(), 0.5)
    optimizer.step()
    print(json.dumps({
      "update": update,
      "score": float((outcomes + 1).mean().item() / 2),
      "decisive": int((outcomes != 0).sum().item()),
      "loss": float(total.detach().cpu()),
      "entropy": float(entropy.detach().cpu()),
    }), flush=True)
  torch.save({
    "format": "two-dark-setup-v1",
    "model_config": setup_model.config,
    "model": setup_model.state_dict(),
    "update": args.updates,
    "seed": args.seed,
  }, args.output)
  save_bank(setup_model, args.layout_bank, args.bank_size, args.seed + 100000, device, args.temperature)


if __name__ == "__main__":
  main()
