"""冻结行棋策略，以完整换边对局训练神经网络或表格布阵策略。"""

import argparse
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import KINDS, LAYOUT_SIZE, Kind, deployment_mask, judge
from .agent import (
  AtaraxosSetupPolicy,
  SetupPolicy,
  kind_choices,
  load_move_model,
  load_setup_policy,
  make_policy,
  masked_probabilities,
  setup_geometry,
)
from .arena import play_batch, play_leg
from .checkpoint import read_setup_checkpoint, save_setup_checkpoint
from .judge import two_dark
from .networks import AtaraxosSetupNet


def _reinforce_step(policy, sampled, masks, scores, lr, initial):
  # Each pair outcome belongs to the team, so both sampled layouts receive
  # the same advantage. Compute the gradient under the exact sampled masks.
  advantages = (scores - scores.mean()) / max(scores.std(), 0.1)
  weights = np.repeat(advantages, 2)[:, None, None]
  probabilities = masked_probabilities(policy.logits, kind_choices()[masks])
  indicators = np.eye(KINDS)[sampled]
  gradient = ((indicators - probabilities) * weights).mean(axis=0)
  # Keep exploration when a small outcome sample moves a probability sharply.
  policy.logits += lr * (gradient - 0.015 * (policy.logits - initial))


# 神经和表格布阵共用换边采样；抽到的阵型随所属队伍一起换边。
def _sample_games(candidate, opponent, policy, opponent_setup, pairs, batch_size, rng):

  layouts, draws, masks = policy._draw(rng, pairs * 2)
  layouts = layouts.reshape(pairs, 2, LAYOUT_SIZE)
  seeds = rng.integers(np.iinfo(np.int64).max, size=pairs)
  opponents = (
    None
    if opponent_setup is None
    else opponent_setup.sample(rng, pairs * 2).reshape(pairs, 2, LAYOUT_SIZE)
  )
  outcomes = np.empty((pairs, 2), dtype=np.int8)
  plies = 0
  for begin in range(0, pairs, batch_size):
    end = min(begin + batch_size, pairs)
    leg = np.asarray([judge.random_layouts(int(seed)) for seed in seeds[begin:end]])
    leg[:, ::2] = layouts[begin:end]
    if opponents is not None:
      leg[:, 1::2] = opponents[begin:end]
    for side in range(2):
      outcomes[begin:end, side], lengths = play_leg(
        candidate, opponent, np.roll(leg, side, axis=1), side, rng
      )
      plies += int(lengths.sum())
  return draws, masks, outcomes, plies


def _masked_log_probs(logits, allowed):
  return F.log_softmax(logits.float().masked_fill(~allowed, -torch.inf), dim=-1)


def _imitate(policy, optimizer, teacher, rng, count, minibatch):
  layouts = teacher.sample(rng, count).copy()
  _, columns, mirror = setup_geometry()
  left_flag = (layouts[:, columns < 2] == Kind.FLAG).any(axis=1)
  layouts[left_flag] = layouts[left_flag][:, mirror]
  device, model = policy.device, policy.model
  model.train()
  losses = []
  for begin in range(0, count, minibatch):
    batch = layouts[begin : begin + minibatch]
    masks = np.array(
      [[deployment_mask(0, row[:slot]) for slot in range(LAYOUT_SIZE)] for row in batch],
      dtype=np.uint16,
    )
    masks[:, columns < 2] &= np.uint16((1 << KINDS) - 1 - (1 << Kind.FLAG))
    legal = torch.as_tensor(kind_choices()[masks], device=device)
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
  # 同一阵型的两盘结果各自计算优势，Transformer 只需编码一次。
  target = torch.as_tensor(outcomes, device=device, dtype=torch.long).repeat_interleave(2, dim=0)
  layouts = torch.as_tensor(draws, device=device, dtype=torch.long)
  legal = torch.as_tensor(kind_choices()[masks], device=device)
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
      rows = torch.as_tensor(order[begin : begin + batch_size], device=device)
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
      log_ratio = new_log_probs.masked_fill(~allowed, 0) - old_log_probs_rows.masked_fill(
        ~allowed, 0
      )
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
  return dict(
    zip(
      ("loss", "behavior_kl", "value_loss", "entropy_loss"),
      torch.stack(metrics).mean(dim=0).cpu().tolist(),
    )
  )


def train_tabular(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--checkpoint", help="frozen move policy checkpoint (or named heuristic)")
  parser.add_argument("--opponent", default="strategic")
  parser.add_argument("--initial", type=Path, help="existing setup policy to continue")
  parser.add_argument("--device", default="cpu")
  parser.add_argument("--iterations", type=int, default=4)
  parser.add_argument("--pairs", type=int, default=128)
  parser.add_argument("--batch-size", type=int, default=128)
  parser.add_argument("--seed", type=int, default=20261115)
  parser.add_argument("--lr", type=float, default=2.0)
  args = parser.parse_args(argv)
  if args.iterations < 0 or args.pairs < 1 or args.batch_size < 1 or not 0 < args.lr < np.inf:
    parser.error("require nonnegative iterations, positive batch and pairs, and finite positive lr")
  if args.iterations and not args.checkpoint:
    parser.error("--checkpoint is required when training")
  policy = SetupPolicy.load(args.initial) if args.initial else SetupPolicy.prior()
  initial = policy.logits.copy()
  policy.save(args.output)
  if not args.iterations:
    return

  candidate = make_policy(args.checkpoint, device=args.device)
  opponent = make_policy(args.opponent, device=args.device)
  rng = np.random.default_rng(args.seed)
  for iteration in range(1, args.iterations + 1):
    start = perf_counter()
    sampled, masks, outcomes, plies = _sample_games(
      candidate,
      opponent,
      policy,
      None,
      args.pairs,
      args.batch_size,
      rng,
    )
    score = (outcomes.mean(axis=1) + 1) / 2
    _reinforce_step(policy, sampled, masks, score, args.lr, initial)
    policy.save(args.output)
    print(
      json.dumps(
        {
          "iteration": iteration,
          "wins": int((outcomes > 0).sum()),
          "draws": int((outcomes == 0).sum()),
          "losses": int((outcomes < 0).sum()),
          "score": float(score.mean()),
          "plies": plies,
          "seconds": perf_counter() - start,
        }
      ),
      flush=True,
    )


def train_neural(argv=None):
  parser = judge.ruleset_parser(description=__doc__)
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
  parser.add_argument(
    "--checkpoint-every", type=int, default=0, help="frequency of immutable snapshots"
  )
  parser.add_argument("--pairs", type=int)
  parser.add_argument("--batch-size", type=int, help="parallel game batch")
  parser.add_argument("--minibatch", type=int, help="setup optimization batch")
  parser.add_argument("--epochs", type=int)
  parser.add_argument("--seed", type=int)
  parser.add_argument("--lr", type=float)
  parser.add_argument("--width", type=int)
  parser.add_argument("--depth", type=int)
  parser.add_argument("--heads", type=int)
  args = parser.parse_args(argv)

  # 热启动继承网络配置；完整恢复还继承优化器和采样 RNG。
  model_config = dict(width=512, depth=4, heads=8)
  config = dict(
    checkpoint=None,
    opponent="strategic",
    opponent_setup=None,
    pairs=128,
    batch_size=128,
    minibatch=64,
    epochs=5,
    seed=20261115,
    lr=5e-5,
    teacher_setup=None,
    imitation_layouts=0,
  )
  try:
    saved = (
      read_setup_checkpoint(args.resume or args.initial) if args.resume or args.initial else None
    )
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
    if (
      min(args.iterations, args.checkpoint_every, config["seed"], config["imitation_layouts"]) < 0
      or args.threads < 1
      or not math.isfinite(config["lr"])
      or config["lr"] <= 0
    ):
      raise ValueError(
        "require nonnegative iterations and seed, positive threads and learning rate"
      )
    if args.max_seconds is not None and (
      not math.isfinite(args.max_seconds) or args.max_seconds <= 0
    ):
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

    if config["opponent_setup"]:
      opponent_setup = load_setup_policy(config["opponent_setup"], device=args.device)
    if config["teacher_setup"] and not args.resume:
      teacher = load_setup_policy(config["teacher_setup"], device=args.device)
      loss = _imitate(
        policy, optimizer, teacher, rng, config["imitation_layouts"], config["minibatch"]
      )
      print(
        json.dumps(
          {
            "stage": "imitation",
            "layouts": config["imitation_layouts"],
            "loss": loss,
            "seconds": perf_counter() - began,
          }
        ),
        flush=True,
      )
      del teacher

    if not args.iterations:
      save_setup_checkpoint(args.output, policy, optimizer, rng, start, config, initial)
      return

    candidate = make_policy(config["checkpoint"], args.device)
    opponent = make_policy(config["opponent"], args.device)
    if not args.resume or not args.output.exists():
      save_setup_checkpoint(args.output, policy, optimizer, rng, start, config, initial)

    deadline = None if args.max_seconds is None else began + args.max_seconds
    for iteration in range(start + 1, start + args.iterations + 1):
      if deadline is not None and perf_counter() >= deadline:
        print(
          json.dumps({"status": "time_budget", "last_iteration": iteration - 1}),
          flush=True,
        )
        break
      began = perf_counter()
      draws, masks, outcomes, plies = _sample_games(
        candidate,
        opponent,
        policy,
        opponent_setup,
        config["pairs"],
        config["batch_size"],
        rng,
      )
      metrics = _optimize(
        policy,
        optimizer,
        rng,
        draws,
        masks,
        outcomes,
        config["minibatch"],
        config["epochs"],
        0.1 / iteration**0.3,
      )
      save_setup_checkpoint(args.output, policy, optimizer, rng, iteration, config, initial)
      if args.checkpoint_every and iteration % args.checkpoint_every == 0:
        snapshot = args.output.with_name(f"{args.output.stem}_{iteration:04d}{args.output.suffix}")
        os.link(args.output, snapshot)
      print(
        json.dumps(
          {
            "iteration": iteration,
            "games": outcomes.size,
            "plies": plies,
            "wins": int((outcomes > 0).sum()),
            "draws": int((outcomes == 0).sum()),
            "losses": int((outcomes < 0).sum()),
            "score": float((outcomes.mean() + 1) / 2),
            "seconds": perf_counter() - began,
            **metrics,
          },
          allow_nan=False,
        ),
        flush=True,
      )
  except (OSError, ValueError) as error:
    parser.error(str(error))


@dataclass
class SetupSamples:
  layouts: np.ndarray
  selected_log_probs: torch.Tensor
  behavior_log_probs: torch.Tensor
  legal_masks: torch.Tensor
  outcome_logits: torch.Tensor
  entropy: torch.Tensor
  policy_entropy: torch.Tensor | None = None

  def to(self, device):
    return SetupSamples(
      layouts=self.layouts,
      selected_log_probs=self.selected_log_probs.to(device),
      behavior_log_probs=self.behavior_log_probs.to(device),
      legal_masks=self.legal_masks.to(device),
      outcome_logits=self.outcome_logits.to(device),
      entropy=self.entropy.to(device),
      policy_entropy=None if self.policy_entropy is None else self.policy_entropy.to(device),
    )

  @property
  def pool_hash(self) -> str:
    return hashlib.sha256(self.layouts.tobytes()).hexdigest()


TWO_LAYOUT_SIZE = len(two_dark.DEPLOYMENT_CELLS)


def canonical_to_engine_layouts(layouts):
  """把统一视角的阵型换成 CUDA 格序。红方顺序相同，黑方按部署行翻转。"""
  layouts = np.asarray(layouts, dtype=np.uint8)
  if layouts.ndim != 3 or layouts.shape[1:] != (2, TWO_LAYOUT_SIZE):
    raise ValueError(f"expected [N, 2, {TWO_LAYOUT_SIZE}] canonical layouts")
  converted = layouts.copy()
  converted[:, 1] = layouts[:, 1, two_dark.BLACK_SETUP_SLOTS]
  return converted


def sample_setup_pool(
  model: AtaraxosSetupNet,
  count: int,
  rng: np.random.Generator,
  device: torch.device,
  temperature: float = 1.0,
  *,
  generator: torch.Generator | None = None,
) -> SetupSamples:
  """按原生布阵掩码逐格采样，保留当时的动作概率、胜负与熵预测供 PPO 更新。"""
  if count < 1:
    raise ValueError("setup pool count must be positive")
  choices = kind_choices(two_dark.PIECE_KINDS)
  layouts = np.empty((count, TWO_LAYOUT_SIZE), dtype=np.uint8)
  selected = []
  behavior = []
  legal_history = []
  policy_entropies = []
  previous = torch.full((count, 1), two_dark.PIECE_KINDS, dtype=torch.long, device=device)
  caches = [None] * len(model.blocks)
  prefixes = [[] for _ in range(count)]
  model.eval()
  with torch.inference_mode():
    for slot in range(TWO_LAYOUT_SIZE):
      masks = two_dark.deployment_masks(prefixes, slot)
      legal = torch.as_tensor(choices[masks], device=device, dtype=torch.bool)
      logits = model.next_logits(previous, slot, caches).float() / max(float(temperature), 1e-6)
      safe = logits.masked_fill(~legal, -torch.inf)
      distribution = torch.distributions.Categorical(logits=safe)
      piece = torch.multinomial(
        distribution.probs, 1, replacement=True, generator=generator
      ).squeeze(-1)
      selected.append(distribution.log_prob(piece))
      log_behavior = safe.log_softmax(-1)
      behavior.append(log_behavior)
      policy_entropies.append(-(log_behavior.exp() * log_behavior.masked_fill(~legal, 0.0)).sum(-1))
      legal_history.append(legal)
      piece_cpu = piece.cpu().numpy().astype(np.uint8)
      layouts[:, slot] = piece_cpu
      for prefix, kind in zip(prefixes, piece_cpu):
        prefix.append(int(kind))
      previous = piece[:, None]
    layout_tensor = torch.as_tensor(layouts, device=device, dtype=torch.long)
    _, outcome_logits, entropy = model(layout_tensor)
  return SetupSamples(
    layouts=layouts,
    selected_log_probs=torch.stack(selected, dim=1),
    behavior_log_probs=torch.stack(behavior, dim=1),
    legal_masks=torch.stack(legal_history, dim=1),
    outcome_logits=outcome_logits.detach(),
    entropy=entropy.detach(),
    policy_entropy=torch.stack(policy_entropies, dim=1).detach(),
  )


def setup_loss(
  model: AtaraxosSetupNet,
  samples: SetupSamples,
  outcomes: torch.Tensor,
  update: int,
  td_lambda: float = 1.0,
  gae_lambda: float = 1.0,
  temperature_coef: float = 0.1,
  kl_coef: float = 0.1,
  value_coef: float = 0.5,
  entropy_coef: float = 1.0,
  clip_range: float = 0.2,
  entropy_norm: float = 10.0,
  *,
  draw_penalty: float = 0.0,
  draw_material_beta: float = 0.0,
):
  """沿同一阵型的放置次序计算策略、胜负价值与熵预测的损失。"""
  if len(outcomes) != len(samples.layouts):
    raise ValueError("setup outcomes and layouts have different lengths")
  layouts = torch.as_tensor(samples.layouts, device=outcomes.device, dtype=torch.long)
  policy_logits, outcome_logits, entropy_pred = model(layouts)
  legal = samples.legal_masks.to(outcomes.device)
  behavior = samples.behavior_log_probs.to(outcomes.device)
  selected_old = samples.selected_log_probs.to(outcomes.device)
  current_log_probs = torch.log_softmax(policy_logits.masked_fill(~legal, -torch.inf), dim=-1)
  selected_new = current_log_probs.gather(-1, layouts.unsqueeze(-1)).squeeze(-1)
  ratio = torch.exp(selected_new - selected_old)
  remaining_pieces = None
  if outcomes.ndim == 2:
    outcomes, remaining_pieces = outcomes.unbind(dim=1)
  outcome_class = (outcomes + 1).long().clamp(0, 2)
  old_prob = torch.softmax(samples.outcome_logits.to(outcomes.device), dim=-1)
  old_scalar = old_prob[..., 2] - old_prob[..., 0]

  # 最后一格使用终局胜和负，之前的格位从下一步布阵前缀回推。
  terminal_target = F.one_hot(outcome_class, num_classes=3).to(old_prob.dtype)
  target = torch.empty_like(old_prob)
  target[:, -1] = terminal_target
  if target.size(1) > 1:
    target[:, :-1] = old_prob[:, 1:]
  target_scalar = target[..., 2] - target[..., 0]
  scalar_delta = target_scalar - old_scalar
  if draw_penalty or draw_material_beta:
    draw_cost = torch.full_like(outcomes, draw_penalty)
    if draw_material_beta:
      if remaining_pieces is None:
        raise ValueError("material draw penalty requires terminal piece counts")
      initial_pieces = 2 * len(two_dark.DEPLOYMENT_CELLS)
      draw_cost += draw_material_beta * remaining_pieces / initial_pieces
    scalar_delta[:, -1] -= draw_cost * (outcome_class == 1)
  returns = torch.zeros_like(old_prob)
  advantages = torch.zeros_like(scalar_delta)
  next_returns = torch.zeros_like(old_prob[:, 0])
  next_advantage = torch.zeros_like(scalar_delta[:, 0])
  td_lambda_value = old_prob.new_tensor(float(td_lambda))
  gae_lambda_value = old_prob.new_tensor(float(gae_lambda))
  for position in range(old_prob.size(1) - 1, -1, -1):
    if position == old_prob.size(1) - 1:
      continuation = torch.zeros_like(next_advantage)
    else:
      continuation = torch.ones_like(next_advantage)
    returns[:, position] = (
      target[:, position]
      + td_lambda_value
      * (next_returns - old_prob[:, position + 1] if position + 1 < old_prob.size(1) else 0.0)
      * continuation[:, None]
    )
    advantages[:, position] = (
      scalar_delta[:, position] + gae_lambda_value * next_advantage * continuation
    )
    next_returns = returns[:, position]
    next_advantage = advantages[:, position]

  # 网络预测归一化的后续累计熵。递推前先还原尺度，再将目标归一化。
  nll = -selected_old
  entropy_prediction_old = samples.entropy.to(outcomes.device)
  entropy_old = entropy_norm * entropy_prediction_old
  reg_returns = torch.zeros_like(nll)
  reg_gae = torch.zeros_like(nll)
  next_reg_trace = torch.zeros_like(nll[:, 0])
  next_reg_gae = torch.zeros_like(nll[:, 0])
  for position in range(nll.size(1) - 1, -1, -1):
    if position == nll.size(1) - 1:
      reg_delta = nll[:, position] - entropy_old[:, position]
    else:
      reg_delta = nll[:, position] + entropy_old[:, position + 1] - entropy_old[:, position]
    reg_trace = reg_delta + td_lambda_value * (
      next_reg_trace if position + 1 < nll.size(1) else 0.0
    )
    reg_returns[:, position] = reg_trace + entropy_old[:, position]
    reg_gae[:, position] = reg_delta + gae_lambda_value * (
      next_reg_gae if position + 1 < nll.size(1) else 0.0
    )
    next_reg_trace = reg_trace
    next_reg_gae = reg_gae[:, position]

  alpha = float(temperature_coef) / max(1, int(update)) ** 0.3
  advantage = advantages + alpha * reg_gae
  clipped = ratio.clamp(1.0 - clip_range, 1.0 + clip_range)
  policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
  finite_new = current_log_probs.masked_fill(~legal, 0.0)
  finite_old = behavior.masked_fill(~legal, 0.0)
  probs = current_log_probs.exp().masked_fill(~legal, 0.0)
  kl = (probs * (finite_new - finite_old)).sum(-1).mean()
  value = -(returns.detach() * F.log_softmax(outcome_logits, dim=-1)).sum(-1).mean()
  entropy_target = reg_returns.detach() / entropy_norm
  entropy_loss = F.mse_loss(entropy_pred, entropy_target)
  total = (
    policy + float(kl_coef) * kl + float(value_coef) * value + float(entropy_coef) * entropy_loss
  )
  return total, {
    "setup_loss": float(total.detach().cpu()),
    "setup_policy_loss": float(policy.detach().cpu()),
    "setup_kl": float(kl.detach().cpu()),
    "setup_value_loss": float(value.detach().cpu()),
    "setup_entropy_loss": float(entropy_loss.detach().cpu()),
    "setup_entropy": float(entropy_pred.detach().mean().cpu()),
    "setup_policy_entropy": float(
      (
        samples.policy_entropy
        if samples.policy_entropy is not None
        else -(behavior.exp() * finite_old).sum(-1)
      )
      .mean()
      .cpu()
    ),
    "setup_samples": int(len(outcomes)),
  }


__all__ = [
  "AtaraxosSetupNet",
  "SetupSamples",
  "canonical_to_engine_layouts",
  "sample_setup_pool",
  "setup_loss",
]


def sample_layouts(model, count, rng, device, temperature):
  # 独立布阵的采样由调用方的种子决定，导出阵型时也不依赖全局随机流。
  generator = torch.Generator(device=device)
  generator.manual_seed(int(rng.integers(np.iinfo(np.int64).max)))
  samples = sample_setup_pool(model, count, rng, device, temperature, generator=generator)
  selected = samples.selected_log_probs
  if torch.is_grad_enabled():
    # 布阵单训按整局回报更新策略，沿采样时的合法前缀重算可求导的对数概率。
    slots = torch.as_tensor(samples.layouts, dtype=torch.long, device=device)
    logits, _, _ = model(slots)
    policy = _masked_log_probs(logits / max(float(temperature), 1e-6), samples.legal_masks)
    selected = policy.gather(-1, slots.unsqueeze(-1)).squeeze(-1)
  return samples.layouts, selected.sum(dim=1), selected


def load_move(path, device):
  model, checkpoint, _ = load_move_model(path, device, ruleset=judge.two_dark.RULESET, use_ema=True)
  return model, int(checkpoint["config"]["history_limit"])


def play_selfplay(move_model, layouts, first, history_limit, device, max_plies, seed):
  with torch.inference_mode():
    state = play_batch(
      move_model,
      move_model,
      canonical_to_engine_layouts(layouts),
      first,
      history_limit,
      device,
      max_plies,
      False,
      seed,
    )
  done = state[:, 4] != 0
  winner = state[:, 5]
  return torch.where(done & (winner == 0), 1.0, torch.where(done & (winner == 1), -1.0, 0.0))


def save_bank(setup_model, path, count, seed, device, temperature):
  setup_model.eval()
  rng = np.random.default_rng(seed)
  with torch.inference_mode():
    layouts, _, _ = sample_layouts(setup_model, count * 2, rng, device, temperature)
  np.savez_compressed(
    path,
    layouts=canonical_to_engine_layouts(layouts.reshape(count, 2, TWO_LAYOUT_SIZE)),
  )


def train_two_setup(argv):
  parser = judge.ruleset_parser()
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
  args = parser.parse_args(argv)
  if args.seed < 0 or args.updates < 0 or min(args.games, args.bank_size) < 1:
    parser.error("require nonnegative seed and updates, and positive games and bank-size")
  device = torch.device(args.device)
  torch.cuda.set_device(device)
  move_model, history_limit = load_move(args.move_checkpoint, device)
  torch.manual_seed(args.seed)
  setup_model = AtaraxosSetupNet(width=512, depth=4, heads=8).to(device)
  optimizer = torch.optim.Adam(setup_model.parameters(), lr=args.lr)
  rng = np.random.default_rng(args.seed)
  setup_model.train()
  for update in range(1, args.updates + 1):
    layouts_flat, log_prob_flat, _ = sample_layouts(
      setup_model, args.games * 2, rng, device, args.temperature
    )
    layouts = layouts_flat.reshape(args.games, 2, TWO_LAYOUT_SIZE)
    first = (np.arange(args.games, dtype=np.uint8) + np.uint8(update % 2)) % 2
    outcomes = play_selfplay(
      move_model, layouts, first, history_limit, device, args.max_plies, args.seed + update
    )
    rewards = torch.stack((outcomes, -outcomes), dim=1).reshape(-1)
    centered = rewards - rewards.mean()
    loss = -(centered.detach() * log_prob_flat).mean()
    entropy = -(log_prob_flat / TWO_LAYOUT_SIZE).mean()
    total = loss - 0.01 * entropy
    optimizer.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(setup_model.parameters(), 0.5)
    optimizer.step()
    print(
      json.dumps(
        {
          "update": update,
          "score": float((outcomes + 1).mean().item() / 2),
          "decisive": int((outcomes != 0).sum().item()),
          "loss": float(total.detach().cpu()),
          "entropy": float(entropy.detach().cpu()),
        }
      ),
      flush=True,
    )
  torch.save(
    {
      "format": "two-dark-setup-v1",
      "model_config": setup_model.config,
      "model": setup_model.state_dict(),
      "update": args.updates,
      "seed": args.seed,
    },
    args.output,
  )
  save_bank(
    setup_model, args.layout_bank, args.bank_size, args.seed + 100000, device, args.temperature
  )


def main(argv=None):
  argv = list(sys.argv[1:] if argv is None else argv)
  ruleset, argv = judge.split_ruleset_args(argv)
  if ruleset == two_dark.RULESET:
    return train_two_setup(argv)
  parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
  parser.add_argument("--architecture", choices=("ataraxos", "tabular"), default="ataraxos")
  args, remaining = parser.parse_known_args(argv)
  trainer = train_neural if args.architecture == "ataraxos" else train_tabular
  trainer(remaining)


if __name__ == "__main__":
  main()
