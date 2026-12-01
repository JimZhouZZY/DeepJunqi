"""Independent GPU evaluation for the two-player dark Junqi policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from junqi.two_dark import random_layouts
from junqi.two_dark_networks import AtaraxosTwoMoveNet
from utils.cuda_two_rollout import CudaTwoBatch


def load_model(path: str, device: torch.device, *, use_ema: bool = False):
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
    return model, checkpoint


def select_actions(model, observation, legal, counts, mask, deterministic, device):
    selected = torch.zeros(mask.shape[0], dtype=torch.long, device=device)
    if not bool(mask.any()):
        return selected
    if model is None:
        count = counts[mask].long()
        selected[mask] = (torch.rand(int(mask.sum()), device=device) * count.float()).long()
        return selected
    logits, _ = model(
        {key: value[mask] for key, value in observation.items()},
        legal[mask],
        return_outcome_logits=True,
    )
    valid = torch.arange(legal.shape[1], device=device)[None, :] < counts[mask, None]
    safe_logits = logits.masked_fill(~valid, -torch.inf)
    safe_logits[:, 0] = torch.where(
        counts[mask] > 0, safe_logits[:, 0], torch.zeros_like(safe_logits[:, 0])
    )
    if deterministic:
        selected[mask] = safe_logits.argmax(dim=1)
    else:
        selected[mask] = torch.distributions.Categorical(logits=safe_logits).sample()
    return selected


def play_pair(left, right, layouts, first, history_limit, device, max_plies, deterministic, seed):
    torch.manual_seed(seed)
    batch = CudaTwoBatch(
        layouts,
        first=first,
        history_limit=history_limit,
        legal_width=512,
        device=device,
    )
    size = len(layouts)
    for _ in range(max_plies):
        observation, legal, counts = batch.read()
        active = observation["global"][:, 4] == 0
        if not bool(active.any()):
            break
        first_tensor = torch.as_tensor(first, device=device, dtype=torch.int32)
        acting_seat = (first_tensor + observation["global"][:, 2]) % 2
        selected = torch.zeros(size, dtype=torch.long, device=device)
        selected += select_actions(
            left, observation, legal, counts, active & (acting_seat == 0), deterministic, device
        )
        selected += select_actions(
            right, observation, legal, counts, active & (acting_seat == 1), deterministic, device
        )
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
    plies = final["global"][:, 2].float()
    return {
        "games": size,
        "decisive": int(decisive.sum().item()),
        "undecided_or_limit": int((~decisive).sum().item()),
        "left_wins": int(left_wins.sum().item()),
        "right_wins": int(right_wins.sum().item()),
        "left_win_rate_all": float(left_wins.float().mean().item()),
        "right_win_rate_all": float(right_wins.float().mean().item()),
        "left_win_rate_decisive": float(left_wins.float().sum().item() / max(1, int(decisive.sum().item()))),
        "right_win_rate_decisive": float(right_wins.float().sum().item() / max(1, int(decisive.sum().item()))),
        "mean_plies": float(plies.mean().item()),
        "mean_plies_decisive": float(plies[decisive].mean().item()) if bool(decisive.any()) else 0.0,
    }


def prepare_layouts(path: str | None, games: int, seed: int):
    if path:
        data = np.load(path, allow_pickle=False)
        source = np.asarray(data["layouts"], dtype=np.uint8)
    else:
        source = np.stack([random_layouts(seed + i) for i in range(games)]).astype(np.uint8)
    if len(source) < games:
        raise ValueError(f"evaluation layout bank has {len(source)} layouts, need {games}")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(source), size=games, replace=False)
    return source[indices].copy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reference-checkpoint")
    parser.add_argument("--layout-library")
    parser.add_argument("--games", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--max-plies", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--no-random", action="store_true", help="omit random-opponent cases")
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="evaluate the EMA checkpoint by default, or pass --no-use-ema for raw weights",
    )
    parser.add_argument("--output")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("GPU evaluation is required for CudaTwoBatch")
    torch.cuda.set_device(device)
    model, checkpoint = load_model(args.checkpoint, device, use_ema=args.use_ema)
    reference = None
    reference_checkpoint = None
    if args.reference_checkpoint:
        reference, reference_checkpoint = load_model(args.reference_checkpoint, device, use_ema=args.use_ema)
    layouts = prepare_layouts(args.layout_library, args.games, args.seed)
    first = (np.arange(args.games, dtype=np.uint8) + np.uint8(args.seed % 2)) % 2
    history_limit = int(checkpoint["config"]["history_limit"])
    deterministic = not args.stochastic

    results = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_update": int(checkpoint["update"]),
        "reference_checkpoint": str(args.reference_checkpoint) if args.reference_checkpoint else None,
        "reference_update": int(reference_checkpoint["update"]) if reference_checkpoint else None,
        "games_per_case": args.games,
        "layout_library": str(args.layout_library) if args.layout_library else None,
        "seed": args.seed,
        "policy_mode": "stochastic" if args.stochastic else "greedy",
        "checkpoint_model_key": "ema_model" if args.use_ema and "ema_model" in checkpoint else "model",
        "cases": [],
    }

    def run_case(name, left, right, current_side, seed_offset):
        result = play_pair(
            left,
            right,
            layouts,
            first,
            history_limit,
            device,
            args.max_plies,
            deterministic,
            args.seed + seed_offset,
        )
        current_wins = result["left_wins"] if current_side == 0 else result["right_wins"]
        current_rate_all = result["left_win_rate_all"] if current_side == 0 else result["right_win_rate_all"]
        current_rate_decisive = result["left_win_rate_decisive"] if current_side == 0 else result["right_win_rate_decisive"]
        current_draws = result["games"] - result["decisive"]
        current_score_all = (current_wins + 0.5 * current_draws) / result["games"]
        results["cases"].append({
            "name": name,
            "current_side": current_side,
            "current_wins": current_wins,
            "current_draws": current_draws,
            "current_win_rate_all": current_rate_all,
            "current_win_rate_decisive": current_rate_decisive,
            "current_score_all": current_score_all,
            **result,
        })

    if not args.no_random:
        run_case("current_vs_random_seat0", model, None, 0, 1)
        run_case("current_vs_random_seat1", None, model, 1, 2)
    if reference is not None:
        run_case("current_vs_reference_seat0", model, reference, 0, 3)
        run_case("current_vs_reference_seat1", reference, model, 1, 4)

    text = json.dumps(results, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        output = Path(args.output)
        temporary = output.with_name(f".{output.name}.tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, output)


if __name__ == "__main__":
    main()
