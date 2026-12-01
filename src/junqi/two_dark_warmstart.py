"""GPU warm-start from the adapted HiddenMac v7 heuristic."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from utils.cuda_two_rollout import CudaTwoBatch

from .two_dark import random_layouts
from .two_dark_networks import AtaraxosTwoMoveNet
from .two_dark_teacher import HiddenMacV7Teacher


@dataclass(frozen=True)
class Config:
  envs: int = 128
  max_plies: int = 1000
  history_limit: int = 32
  width: int = 384
  depth: int = 8
  heads: int = 8
  minibatch: int = 384
  epochs: int = 3
  lr: float = 2e-4
  entropy: float = 0.002
  value_weight: float = 0.25
  seed: int = 20261121


def _layouts(config, device):
  values = [random_layouts(config.seed + index) for index in range(config.envs)]
  return np.asarray(values, dtype=np.uint8)


def _collect(model, config, device, teacher):
  layouts = _layouts(config, device)
  batch = CudaTwoBatch(
    layouts,
    first=np.arange(config.envs, dtype=np.uint8) % 2,
    history_limit=config.history_limit,
    legal_width=512,
    device=device,
  )
  model.eval()
  observations, legal_rows, teacher_rows = [], [], []
  game_rows, first_relative = [], []
  total_steps = 0
  with torch.inference_mode():
    for _ in range(config.max_plies):
      observation, legal, counts = batch.read()
      active = observation["global"][:, 4] == 0
      if not bool(active.any()):
        break
      selected, _ = teacher.choose(observation, legal, counts, sample=True)
      observations.append({key: value[active].clone() for key, value in observation.items()})
      legal_rows.append(legal[active].clone())
      teacher_rows.append(selected[active].clone())
      game_rows.append(torch.arange(batch.size, device=device)[active])
      first_relative.append(observation["global"][active, 11].clone())
      actions = legal.gather(1, selected[:, None]).squeeze(1)
      actions = torch.where(active, actions, torch.full_like(actions, -1))
      batch.step(actions)
      total_steps += int(active.sum())
  batch.check()
  if not observations:
    return None, total_steps, 0
  final_observation, _, _ = batch.read()
  batch.check()
  observations = {key: torch.cat([row[key] for row in observations]) for key in observations[0]}
  legal_rows = torch.cat(legal_rows)
  teacher_rows = torch.cat(teacher_rows)
  game_rows = torch.cat(game_rows)
  first_relative = torch.cat(first_relative)
  final_global = final_observation["global"]
  winner = final_global[:, 5]
  done = final_global[:, 4] != 0
  winner = winner[game_rows]
  done = done[game_rows]
  relative_winner = torch.remainder(winner + first_relative, 2)
  rewards = torch.where(
    ~done | (winner < 0),
    torch.zeros_like(winner, dtype=torch.float32),
    torch.where(relative_winner == 0, torch.ones_like(winner, dtype=torch.float32), -torch.ones_like(winner, dtype=torch.float32)),
  )
  return {
    "observation": observations,
    "legal": legal_rows,
    "teacher": teacher_rows,
    "rewards": rewards,
  }, total_steps, int((done & (winner >= 0)).sum())


def _optimize(model, optimizer, rollout, config, device):
  if rollout is None:
    return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "samples": 0}
  observation, legal = rollout["observation"], rollout["legal"]
  teacher, rewards = rollout["teacher"], rollout["rewards"]
  order = torch.randperm(len(teacher), device=device)
  policy_values, value_values, entropies = [], [], []
  model.train()
  for _ in range(config.epochs):
    for begin in range(0, len(order), config.minibatch):
      rows = order[begin : begin + config.minibatch]
      logits, outcome = model({key: value[rows] for key, value in observation.items()}, legal[rows], return_outcome_logits=True)
      safe = logits.masked_fill(~torch.isfinite(logits), -1e9)
      policy_loss = F.cross_entropy(safe, teacher[rows])
      value_loss = F.cross_entropy(outcome, (rewards[rows] + 1).long())
      probability = safe.softmax(-1)
      entropy = -(probability * safe.log_softmax(-1)).sum(-1).mean()
      loss = policy_loss + config.value_weight * value_loss - config.entropy * entropy
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
      policy_values.append(policy_loss.detach())
      value_values.append(value_loss.detach())
      entropies.append(entropy.detach())
  return {
    "loss": float((torch.stack(policy_values).mean() + config.value_weight * torch.stack(value_values).mean() - config.entropy * torch.stack(entropies).mean()).cpu()),
    "policy_loss": float(torch.stack(policy_values).mean().cpu()),
    "value_loss": float(torch.stack(value_values).mean().cpu()),
    "entropy": float(torch.stack(entropies).mean().cpu()),
    "samples": int(len(teacher)),
  }


def _save(model, optimizer, config, update, output):
  temporary = output / ".latest.pt.tmp"
  torch.save(
    {
      "format": "two-dark-ataraxos-v1",
      "phase": "warmstart",
      "teacher": HiddenMacV7Teacher.name,
      "config": asdict(config),
      "update": update,
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
    },
    temporary,
  )
  temporary.replace(output / "latest.pt")


def run(args):
  if not torch.cuda.is_available():
    raise RuntimeError("warm-start requires CUDA")
  device = torch.device(args.device)
  if device.index is None:
    device = torch.device("cuda", torch.cuda.current_device())
  torch.cuda.set_device(device)
  config = Config(
    envs=args.envs,
    max_plies=args.max_plies,
    history_limit=args.history_limit,
    width=args.width,
    depth=args.depth,
    heads=args.heads,
    minibatch=args.minibatch,
    epochs=args.epochs,
    lr=args.lr,
    seed=args.seed,
  )
  torch.manual_seed(config.seed)
  model = AtaraxosTwoMoveNet(width=config.width, history_length=config.history_limit, depth=config.depth, heads=config.heads).to(device)
  optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
  teacher = HiddenMacV7Teacher()
  output = Path(args.output_dir)
  output.mkdir(parents=True, exist_ok=True)
  (output / "config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
  with (output / "metrics.jsonl").open("a", encoding="utf-8") as metrics:
    for update in range(1, args.updates + 1):
      began = time.perf_counter()
      rollout, steps, decisive = _collect(model, config, device, teacher)
      stats = _optimize(model, optimizer, rollout, config, device)
      row = {"update": update, "steps": steps, "decisive": decisive, "seconds": time.perf_counter() - began, **stats}
      metrics.write(json.dumps(row) + "\n")
      metrics.flush()
      _save(model, optimizer, config, update, output)
      print(json.dumps(row), flush=True)


if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument("--output-dir", required=True)
  parser.add_argument("--device", default="cuda")
  parser.add_argument("--updates", type=int, default=8)
  parser.add_argument("--envs", type=int, default=128)
  parser.add_argument("--max-plies", type=int, default=1000)
  parser.add_argument("--history-limit", type=int, default=32)
  parser.add_argument("--width", type=int, default=384)
  parser.add_argument("--depth", type=int, default=8)
  parser.add_argument("--heads", type=int, default=8)
  parser.add_argument("--minibatch", type=int, default=256)
  parser.add_argument("--epochs", type=int, default=3)
  parser.add_argument("--lr", type=float, default=2e-4)
  parser.add_argument("--seed", type=int, default=20261121)
  run(parser.parse_args())
