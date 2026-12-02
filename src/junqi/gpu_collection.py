"""Complete-game CUDA collection for pure Ataraxos self-play."""

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from junqi import CELLS, NO_ACTION, SEATS
from junqi.cuda_rollout import CudaBatch

_TRANSFER_ROWS = 65536


@dataclass
class _Frame:
  observation: dict[str, torch.Tensor]
  legal: torch.Tensor
  lengths: np.ndarray
  environment: np.ndarray
  indices: torch.Tensor
  logprobs: torch.Tensor
  behavior: torch.Tensor | None
  outcomes: torch.Tensor


def _transfer_frames(frames, rollout, first):
  # Each frame owns its tensors, so the judge can reuse its observation buffers
  # next tick. Move several frames together instead of copying the full batch
  # and waiting for both observations and actions on every ply.
  observation = {
    key: torch.cat([frame.observation[key] for frame in frames]).cpu().numpy()
    for key in frames[0].observation
  }
  legal = torch.cat([frame.legal.flatten() for frame in frames]).cpu().numpy()
  valid = legal >= 0
  ids = legal[valid]
  lengths = np.concatenate([frame.lengths for frame in frames])
  offsets = np.concatenate(([0], np.cumsum(lengths)))
  environment = np.concatenate([frame.environment for frame in frames])
  seats = (first[environment] - observation["global"][:, 11]) % SEATS
  indices = torch.cat([frame.indices for frame in frames]).cpu().numpy()
  logprobs = torch.cat([frame.logprobs for frame in frames]).cpu().numpy()
  outcomes = torch.cat([frame.outcomes for frame in frames]).cpu().numpy()
  behavior = None
  if frames[0].behavior is not None:
    behavior = torch.cat([frame.behavior.flatten() for frame in frames]).cpu().numpy()[valid]
  rollout.add(observation, ids, offsets, environment, seats, indices, logprobs, behavior, outcomes)
  frames.clear()


def collect_gpu(model, config, rng, device, deadline, setup, trainer):
  if (
    setup is None
    or config.random_setup_fraction
    or config.greedy_fraction
    or config.imitation_updates
    or config.architecture != "ataraxos"
    or config.quiet_draw_penalty_basis != "remaining-pieces"
    or not config.quiet_draw_penalty
  ):
    raise ValueError("GPU collection requires human setups and pure Ataraxos self-play")
  # Consume the same setup RNG calls as the CPU collector.
  rng.integers(2**63, dtype=np.int64)
  layouts = setup.sample_layouts(rng, config.envs)
  trainer.assign_opponents(config, rng)
  first = np.arange(config.envs) % SEATS
  batch = CudaBatch(
    layouts,
    first,
    history_limit=config.history_limit,
    device=device,
    library=config.cuda_judge_library,
  )
  rollout = trainer.Rollout()
  collisions = torch.zeros(config.envs, dtype=torch.int32, device=device)
  moves = torch.empty_like(collisions)
  frames = []
  frame_lengths = []
  pending_rows = 0
  model.eval()

  with torch.inference_mode():
    while True:
      trainer.check_deadline(deadline)
      observed, legal, counts = batch.read()
      if config.use_capture_counts and "capture_counts" not in observed:
        raise RuntimeError("Ataraxos training requires the rebuilt CUDA judge with capture_counts")
      metadata = torch.stack((counts, observed["global"][:, 4])).cpu().numpy()
      active = np.flatnonzero(metadata[1] == 0)
      if not len(active):
        break
      lengths = metadata[0, active]
      width = max(1, int(lengths.max()))
      active_gpu = torch.as_tensor(active, device=device)
      inputs = {
        key: value.index_select(0, active_gpu)
        for key, value in observed.items()
        if config.use_capture_counts or key != "capture_counts"
      }
      cells = inputs["cells"]
      inputs["quiet_draw_cap"] = (cells[:, :, 1] >= 0).sum(1).float() / trainer.INITIAL_PIECES
      legal_gpu = legal[:, :width].index_select(0, active_gpu)
      logits, outcome_logits, quiet = trainer.training_forward(
        model, inputs, legal_gpu, config, return_quiet_draw_value=True
      )
      quiet = quiet.clamp_min(0).minimum(inputs["quiet_draw_cap"])
      selected, indices, logprobs = trainer.sample_actions(logits, legal_gpu)
      behavior = F.log_softmax(logits, dim=1) if config.target_kl > 0 else None
      outcomes = torch.cat((F.softmax(outcome_logits, dim=1), quiet[:, None]), dim=1)

      moves.fill_(NO_ACTION).index_copy_(0, active_gpu, selected)
      rows = torch.arange(len(active), device=device)
      collision = cells[rows, selected % CELLS, 1] >= 0
      collisions.index_add_(0, active_gpu, collision.to(torch.int32))
      batch.step(moves)
      frames.append(
        _Frame(inputs, legal_gpu, lengths, active, indices, logprobs, behavior, outcomes)
      )
      frame_lengths.append(len(active))
      pending_rows += len(active)
      if pending_rows >= _TRANSFER_ROWS:
        _transfer_frames(frames, rollout, first)
        pending_rows = 0

    batch.check()
    if frames:
      _transfer_frames(frames, rollout, first)
    state = observed["global"].cpu().numpy()
    pieces = (observed["cells"][:, :, 1] >= 0).sum(1).cpu().numpy()
    collisions = collisions.cpu().numpy()

  relative_winner = state[:, 5]
  winner = np.where(relative_winner >= 0, (relative_winner + first) % 2, -1)
  quiet_draw = (winner < 0) & (state[:, 3] == trainer.QUIET_LIMIT)
  quiet_fraction = (pieces.astype(np.float32) / trainer.INITIAL_PIECES) * quiet_draw
  rollout.finish(winner, quiet_fraction)
  rollout.frame_lengths = frame_lengths
  return rollout, {
    "games": config.envs,
    "plies": sum(frame_lengths),
    "samples": len(rollout),
    "draws": int(np.count_nonzero(winner < 0)),
    "collisions": int(collisions.sum()),
    "quiet_draws": int(np.count_nonzero(quiet_draw)),
    "zero_collision_quiet_draws": int(np.count_nonzero(quiet_draw & (collisions == 0))),
    "penalized_quiet_draws": int(np.count_nonzero(quiet_fraction > 0)),
    "quiet_draw_remaining_pieces": int(pieces[quiet_draw].sum()),
  }
