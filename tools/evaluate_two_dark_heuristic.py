"""Evaluate a two-dark checkpoint against the local HiddenMac heuristic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.two_dark import random_layouts
from junqi.two_dark_networks import AtaraxosTwoMoveNet
from junqi.two_dark_teacher import HiddenMacV7Teacher
from utils.cuda_two_rollout import CudaTwoBatch


def load_model(path, device, use_ema):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = AtaraxosTwoMoveNet(
        width=int(config["width"]),
        history_length=int(config["history_limit"]),
        depth=int(config["depth"]),
        heads=int(config["heads"]),
    ).to(device)
    key = "ema_model" if use_ema and "ema_model" in checkpoint else "model"
    model.load_state_dict(checkpoint[key])
    model.eval()
    return model, checkpoint, key


def layouts(path, games, seed):
    if path:
        source = np.asarray(np.load(path, allow_pickle=False)["layouts"], dtype=np.uint8)
    else:
        source = np.stack([random_layouts(seed + i) for i in range(games)]).astype(np.uint8)
    rng = np.random.default_rng(seed)
    return source[rng.choice(len(source), size=games, replace=False)].copy()


def select(policy, observation, legal, counts, mask, device, stochastic):
    selected = torch.zeros(mask.shape[0], dtype=torch.long, device=device)
    if not bool(mask.any()):
        return selected
    if policy == "heuristic":
        teacher = select.teacher
        chosen, _ = teacher.choose(
            {key: value[mask] for key, value in observation.items()},
            legal[mask],
            counts[mask],
            sample=stochastic,
        )
        selected[mask] = chosen
        return selected
    model = select.model
    logits, _ = model(
        {key: value[mask] for key, value in observation.items()},
        legal[mask],
        return_outcome_logits=True,
    )
    valid = torch.arange(legal.shape[1], device=device)[None, :] < counts[mask, None]
    logits = logits.masked_fill(~valid, -torch.inf)
    logits[:, 0] = torch.where(counts[mask] > 0, logits[:, 0], torch.zeros_like(logits[:, 0]))
    if stochastic:
        chosen = torch.distributions.Categorical(logits=logits).sample()
    else:
        chosen = logits.argmax(dim=1)
    selected[mask] = chosen
    return selected


def play(left, right, layouts_data, first, history_limit, device, max_plies, stochastic, seed):
    torch.manual_seed(seed)
    batch = CudaTwoBatch(layouts_data, first=first, history_limit=history_limit, legal_width=512, device=device)
    size = len(layouts_data)
    for _ in range(max_plies):
        observation, legal, counts = batch.read()
        active = observation["global"][:, 4] == 0
        if not bool(active.any()):
            break
        first_tensor = torch.as_tensor(first, device=device, dtype=torch.int32)
        acting = (first_tensor + observation["global"][:, 2]) % 2
        selected = torch.zeros(size, dtype=torch.long, device=device)
        selected += select(left, observation, legal, counts, active & (acting == 0), device, stochastic)
        selected += select(right, observation, legal, counts, active & (acting == 1), device, stochastic)
        actions = legal.gather(1, selected[:, None]).squeeze(1).to(torch.int32)
        actions = torch.where(active, actions, torch.full_like(actions, -1))
        batch.step(actions)
    final, _, _ = batch.read(viewer=0)
    batch.check()
    done = final["global"][:, 4] != 0
    winner = final["global"][:, 5].long()
    decisive = done & (winner >= 0)
    left_wins = decisive & (winner == 0)
    right_wins = decisive & (winner == 1)
    draws = ~decisive
    return {
        "games": size,
        "decisive": int(decisive.sum()),
        "draws_or_limit": int(draws.sum()),
        "left_wins": int(left_wins.sum()),
        "right_wins": int(right_wins.sum()),
        "left_score": float((left_wins.float() + 0.5 * draws.float()).mean()),
        "right_score": float((right_wins.float() + 0.5 * draws.float()).mean()),
        "mean_plies": float(final["global"][:, 2].float().mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layout-library", required=True)
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20271100)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model, checkpoint, model_key = load_model(args.checkpoint, device, args.use_ema)
    select.model = model
    select.teacher = HiddenMacV7Teacher()
    data = layouts(args.layout_library, args.games, args.seed)
    first = (np.arange(args.games, dtype=np.uint8) + np.uint8(args.seed % 2)) % 2
    history_limit = int(checkpoint["config"]["history_limit"])
    cases = []
    for name, left, right, seed in (
        ("model_vs_heuristic", "model", "heuristic", 1),
        ("heuristic_vs_model", "heuristic", "model", 2),
    ):
        result = play(left, right, data, first, history_limit, device, args.max_plies, args.stochastic, args.seed + seed)
        current_score = result["left_score"] if left == "model" else result["right_score"]
        cases.append({"name": name, "current_score": current_score, **result})
    output = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_update": int(checkpoint["update"]),
        "model_key": model_key,
        "games_per_case": args.games,
        "layout_library": str(args.layout_library),
        "seed": args.seed,
        "policy_mode": "stochastic" if args.stochastic else "greedy",
        "cases": cases,
    }
    text = json.dumps(output, ensure_ascii=False, indent=2)
    print(text)
    Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
