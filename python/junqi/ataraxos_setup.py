"""Causal Transformer deployment and terminal-outcome PPO for four-dark Junqi."""

import argparse
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KINDS, LAYOUT_SIZE, RULESET, SEATS, Kind, deployment_mask, judge
from .setup_policy import _choices, _geometry


FORMAT = "junqi-ataraxos-setup-v1"


class _CausalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.ReLU(), nn.Linear(4 * width, width))

    def forward(self, inputs, cache=None):
        batch, length, width = inputs.shape
        qkv = self.qkv(self.attention_norm(inputs))
        query, key, value = qkv.reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        if cache is not None:
            key = torch.cat((cache[0], key), dim=2)
            value = torch.cat((cache[1], value), dim=2)
        attended = F.scaled_dot_product_attention(query, key, value, is_causal=cache is None)
        inputs = inputs + self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))
        return inputs + self.ffn(inputs), (key, value)


class AtaraxosSetupNet(nn.Module):
    """Predict next kind, loss/draw/win and remaining entropy at each prefix."""

    def __init__(self, width=512, depth=4, heads=8):
        super().__init__()
        if min(width, depth, heads) < 1 or width % heads:
            raise ValueError("require positive setup width, depth and heads with width divisible by heads")
        self.config = dict(width=width, depth=depth, heads=heads)
        self.embed = nn.Linear(KINDS, width)
        self.position = nn.Parameter(torch.empty(LAYOUT_SIZE, width))
        nn.init.trunc_normal_(self.position, std=0.1)
        self.blocks = nn.ModuleList(_CausalBlock(width, heads) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.policy = nn.Linear(width, KINDS)
        self.outcome = nn.Linear(width, 3)
        self.entropy = nn.Linear(width, 1)

    def _tokens(self, previous, offset):
        # The first token has zero kind features. Later tokens encode the
        # preceding placement, so each prediction excludes the current kind.
        one_hot = F.one_hot(previous, KINDS + 1)[..., :KINDS].to(self.position.dtype)
        return self.embed(one_hot) + self.position[offset:offset + previous.size(1)]

    def forward(self, layouts):
        previous = F.pad(layouts[:, :-1], (1, 0), value=KINDS)
        features = self._tokens(previous, 0)
        for block in self.blocks:
            features, _ = block(features)
        features = self.output_norm(features)
        return self.policy(features), self.outcome(features), self.entropy(features).squeeze(-1)

    def next_logits(self, previous, slot, caches):
        features = self._tokens(previous, slot)
        for i, block in enumerate(self.blocks):
            features, caches[i] = block(features, caches[i])
        return self.policy(self.output_norm(features[:, 0]))


class AtaraxosSetupPolicy:
    """Place seat-local pieces causally using the engine's deployment masks."""

    def __init__(self, model, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def _draw(self, rng, count):
        if count < 0:
            raise ValueError("layout count must be nonnegative")
        choices = _choices()
        _, columns, mirror = _geometry()
        draws = np.empty((count, LAYOUT_SIZE), dtype=np.uint8)
        masks = np.empty((count, LAYOUT_SIZE), dtype=np.uint16)
        noise = rng.gumbel(size=(count, LAYOUT_SIZE, KINDS)).astype(np.float32)
        for start in range(0, count, 256):
            end = min(start + 256, count)
            prefixes = [[] for _ in range(end - start)]
            previous = torch.full((len(prefixes), 1), KINDS, device=self.device)
            caches = [None] * len(self.model.blocks)
            for slot in range(LAYOUT_SIZE):
                legal = np.array([deployment_mask(0, prefix) for prefix in prefixes], dtype=np.uint16)
                # Canonicalize the flag to the right headquarters. The engine
                # already enforces that the remaining slots admit completion.
                if columns[slot] < 2:
                    legal &= np.uint16((1 << KINDS) - 1 - (1 << Kind.FLAG))
                masks[start:end, slot] = legal
                if not legal.all():
                    raise RuntimeError("setup prefix cannot be completed")
                logits = self.model.next_logits(previous, slot, caches).float().cpu().numpy()
                placed = np.where(choices[legal], logits + noise[start:end, slot], -np.inf).argmax(1)
                draws[start:end, slot] = placed
                for prefix, kind in zip(prefixes, placed):
                    prefix.append(int(kind))
                previous = torch.as_tensor(placed, device=self.device)[:, None]
        reflected = rng.integers(2, size=count, dtype=np.uint8).astype(bool)
        layouts = draws.copy()
        layouts[reflected] = draws[reflected][:, mirror]
        return layouts, draws, masks

    def sample(self, rng, count=None):
        layouts, _, _ = self._draw(rng, 1 if count is None else count)
        return layouts[0] if count is None else layouts

    def sample_layouts(self, rng, count):
        return self.sample(rng, count * SEATS).reshape(count, SEATS, LAYOUT_SIZE)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = _read_checkpoint(path)
        model = AtaraxosSetupNet(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"])
        return cls(model, device)


def _read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT or
            checkpoint.get("ruleset") != RULESET):
        raise ValueError("incompatible Ataraxos setup format or ruleset")
    return checkpoint


def _save_checkpoint(path, policy, optimizer, rng, iteration, config, initial=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save({
        "format": FORMAT,
        "ruleset": RULESET,
        "model_config": policy.model.config,
        "model": policy.model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "rng": rng.bit_generator.state,
        "config": config,
        "initial": str(initial) if initial is not None else None,
    }, temporary)
    temporary.replace(path)


def _sample_games(candidate, opponent, policy, opponent_setup, pairs, batch_size, rng):
    from .evaluation import _play_leg

    layouts, draws, masks = policy._draw(rng, pairs * 2)
    layouts = layouts.reshape(pairs, 2, LAYOUT_SIZE)
    seeds = rng.integers(np.iinfo(np.int64).max, size=pairs)
    opponents = None if opponent_setup is None else opponent_setup.sample(
        rng, pairs * 2
    ).reshape(pairs, 2, LAYOUT_SIZE)
    outcomes = np.empty((pairs, 2), dtype=np.int8)
    plies = 0
    for begin in range(0, pairs, batch_size):
        end = min(begin + batch_size, pairs)
        leg = np.asarray([judge.random_layouts(int(seed)) for seed in seeds[begin:end]])
        leg[:, ::2] = layouts[begin:end]
        if opponents is not None:
            leg[:, 1::2] = opponents[begin:end]
        for side in range(2):
            outcomes[begin:end, side], lengths = _play_leg(
                candidate, opponent, np.roll(leg, side, axis=1), side, rng
            )
            plies += int(lengths.sum())
    return draws, masks, outcomes, plies


def _masked_log_probs(logits, allowed):
    return F.log_softmax(logits.float().masked_fill(~allowed, -torch.inf), dim=-1)


def _imitate(policy, optimizer, teacher, rng, count, minibatch):
    layouts = teacher.sample(rng, count).copy()
    _, columns, mirror = _geometry()
    left_flag = (layouts[:, columns < 2] == Kind.FLAG).any(axis=1)
    layouts[left_flag] = layouts[left_flag][:, mirror]
    device, model = policy.device, policy.model
    model.train()
    losses = []
    for begin in range(0, count, minibatch):
        batch = layouts[begin:begin + minibatch]
        masks = np.array([[deployment_mask(0, row[:slot]) for slot in range(LAYOUT_SIZE)]
                          for row in batch], dtype=np.uint16)
        masks[:, columns < 2] &= np.uint16((1 << KINDS) - 1 - (1 << Kind.FLAG))
        legal = torch.as_tensor(_choices()[masks], device=device)
        targets = torch.as_tensor(batch, device=device, dtype=torch.long)
        logits, _, _ = model(targets)
        log_probs = _masked_log_probs(logits, legal)
        loss = -log_probs.gather(-1, targets[..., None]).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite Ataraxos setup imitation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        losses.append(loss.detach())
    return float(torch.stack(losses).mean())


def _optimize(policy, optimizer, rng, draws, masks, outcomes, batch_size, epochs, temperature):
    model, device = policy.model, policy.device
    # Each sampled setup played both legs. Expand at the loss so each game
    # outcome has its own clipped advantage while the Transformer runs once.
    target = torch.as_tensor(outcomes, device=device, dtype=torch.long).repeat_interleave(2, dim=0)
    layouts = torch.as_tensor(draws, device=device, dtype=torch.long)
    legal = torch.as_tensor(_choices()[masks], device=device)
    model.eval()
    old_log_probs, advantages, entropy_targets = [], [], []
    with torch.no_grad():
        for begin in range(0, len(layouts), batch_size):
            rows = slice(begin, begin + batch_size)
            logits, outcome_logits, entropy = model(layouts[rows])
            old = _masked_log_probs(logits, legal[rows])
            chosen = old.gather(-1, layouts[rows, :, None]).squeeze(-1)
            future_surprisal = -chosen.flip(1).cumsum(1).flip(1)
            outcome = outcome_logits.float().softmax(-1)
            value = outcome[..., 2] - outcome[..., 0]
            advantage = target[rows, None, :].float() - value[..., None]
            advantage += temperature * (future_surprisal - 10 * entropy.float())[..., None]
            old_log_probs.append(old)
            advantages.append(advantage)
            entropy_targets.append(future_surprisal / 10)
    old_log_probs = torch.cat(old_log_probs)
    advantages = torch.cat(advantages)
    entropy_targets = torch.cat(entropy_targets)
    model.train()
    metrics = []
    for _ in range(epochs):
        order = rng.permutation(len(layouts))
        for begin in range(0, len(layouts), batch_size):
            rows = torch.as_tensor(order[begin:begin + batch_size], device=device)
            allowed = legal[rows]
            placed = layouts[rows, :, None]
            logits, outcome_logits, entropy = model(layouts[rows])
            new_log_probs = _masked_log_probs(logits, allowed)
            old_log_probs_rows = old_log_probs[rows]
            selected = new_log_probs.gather(-1, placed).squeeze(-1)
            old_selected = old_log_probs_rows.gather(-1, placed).squeeze(-1)
            ratio = (selected - old_selected).exp()[..., None]
            advantage = advantages[rows]
            ppo = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
            log_ratio = (new_log_probs.masked_fill(~allowed, 0) -
                         old_log_probs_rows.masked_fill(~allowed, 0))
            kl = (new_log_probs.exp() * log_ratio).sum(-1).mean()
            log_outcomes = F.log_softmax(outcome_logits.float(), dim=-1)
            classes = (target[rows, None, :] + 1).expand(-1, LAYOUT_SIZE, -1)
            value_loss = -log_outcomes.gather(-1, classes).mean()
            entropy_loss = F.mse_loss(entropy.float(), entropy_targets[rows])
            loss = ppo + 0.1 * kl + 0.5 * value_loss + entropy_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite Ataraxos setup loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            metrics.append(torch.stack((loss, kl, value_loss, entropy_loss)).detach())
    return dict(zip(("loss", "behavior_kl", "value_loss", "entropy_loss"),
                    torch.stack(metrics).mean(dim=0).cpu().tolist()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", help="frozen move policy or named heuristic")
    parser.add_argument("--opponent", help="frozen opponent move policy or named heuristic")
    parser.add_argument("--opponent-setup", help="frozen opponent deployment policy")
    parser.add_argument("--teacher-setup", help="frozen deployment policy for initial imitation")
    parser.add_argument("--imitation-layouts", type=int, help="number of teacher layouts to fit once")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--initial", type=Path, help="start from existing setup weights")
    source.add_argument("--resume", type=Path, help="restore setup training state")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=4, help="additional setup updates")
    parser.add_argument("--max-seconds", type=float, help="soft wall-time cap between setup updates")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="frequency of immutable snapshots")
    parser.add_argument("--pairs", type=int)
    parser.add_argument("--batch-size", type=int, help="parallel game batch")
    parser.add_argument("--minibatch", type=int, help="setup optimization batch")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--width", type=int)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--heads", type=int)
    args = parser.parse_args()

    model_config = dict(width=512, depth=4, heads=8)
    config = dict(checkpoint=None, opponent="strategic", opponent_setup=None, pairs=128,
                  batch_size=128, minibatch=64, epochs=5, seed=20261115, lr=5e-5,
                  teacher_setup=None, imitation_layouts=0)
    try:
        saved = _read_checkpoint(args.resume or args.initial) if args.resume or args.initial else None
        if saved:
            model_config.update(saved["model_config"])
        if args.resume:
            config.update(saved["config"])
        for settings in (model_config, config):
            for key in settings:
                override = getattr(args, key)
                if override is not None:
                    if (args.resume or (args.initial and key in model_config)) and override != settings[key]:
                        raise ValueError(f"checkpoint would change {key}")
                    settings[key] = override
        if min(config[key] for key in ("pairs", "batch_size", "minibatch", "epochs")) < 1:
            raise ValueError("pairs, batch sizes and epochs must be positive")
        if (min(args.iterations, args.checkpoint_every, config["seed"], config["imitation_layouts"]) < 0
                or args.threads < 1 or
                not math.isfinite(config["lr"]) or config["lr"] <= 0):
            raise ValueError("require nonnegative iterations and seed, positive threads and learning rate")
        if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
            raise ValueError("max-seconds must be positive and finite")
        if bool(config["teacher_setup"]) != (config["imitation_layouts"] > 0):
            raise ValueError("teacher-setup and a positive imitation-layouts are required together")
        if args.iterations and not config["checkpoint"]:
            raise ValueError("--checkpoint is required when training")
        if args.output.exists() and (not args.resume or args.output.resolve() != args.resume.resolve()):
            raise ValueError("output exists; choose a new path or resume that checkpoint")

        torch.set_num_threads(args.threads)
        torch.manual_seed(config["seed"])
        rng = np.random.default_rng(config["seed"])
        model = AtaraxosSetupNet(**model_config)
        if saved:
            model.load_state_dict(saved["model"])
        policy = AtaraxosSetupPolicy(model, args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        start = 0
        initial = args.initial
        if args.resume:
            optimizer.load_state_dict(saved["optimizer"])
            rng.bit_generator.state = saved["rng"]
            start = saved["iteration"]
            initial = saved.get("initial")
        began = perf_counter()
        opponent_setup = None
        if config["opponent_setup"] or config["teacher_setup"]:
            from .setup_policy import load_setup_policy

        if config["opponent_setup"]:
            opponent_setup = load_setup_policy(config["opponent_setup"], device=args.device)
        if config["teacher_setup"] and not args.resume:
            teacher = load_setup_policy(config["teacher_setup"], device=args.device)
            loss = _imitate(policy, optimizer, teacher, rng, config["imitation_layouts"],
                            config["minibatch"])
            print(json.dumps({"stage": "imitation", "layouts": config["imitation_layouts"],
                              "loss": loss, "seconds": perf_counter() - began}), flush=True)
            del teacher

        if not args.iterations:
            _save_checkpoint(args.output, policy, optimizer, rng, start, config, initial)
            return

        from .evaluation import make_policy

        candidate = make_policy(config["checkpoint"], args.device)
        opponent = make_policy(config["opponent"], args.device)
        if not args.resume or not args.output.exists():
            _save_checkpoint(args.output, policy, optimizer, rng, start, config, initial)

        deadline = None if args.max_seconds is None else began + args.max_seconds
        for iteration in range(start + 1, start + args.iterations + 1):
            if deadline is not None and perf_counter() >= deadline:
                print(json.dumps({"status": "time_budget", "last_iteration": iteration - 1}), flush=True)
                break
            began = perf_counter()
            draws, masks, outcomes, plies = _sample_games(
                candidate, opponent, policy, opponent_setup, config["pairs"], config["batch_size"], rng
            )
            metrics = _optimize(policy, optimizer, rng, draws, masks, outcomes, config["minibatch"],
                                config["epochs"], 0.1 / iteration ** 0.3)
            _save_checkpoint(args.output, policy, optimizer, rng, iteration, config, initial)
            if args.checkpoint_every and iteration % args.checkpoint_every == 0:
                snapshot = args.output.with_name(f"{args.output.stem}_{iteration:04d}{args.output.suffix}")
                os.link(args.output, snapshot)
            print(json.dumps({
                "iteration": iteration, "games": outcomes.size, "plies": plies,
                "wins": int((outcomes > 0).sum()), "draws": int((outcomes == 0).sum()),
                "losses": int((outcomes < 0).sum()), "score": float((outcomes.mean() + 1) / 2),
                "seconds": perf_counter() - began, **metrics,
            }, allow_nan=False), flush=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
