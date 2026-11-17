"""Measure canonical CPU and CUDA rollout on the same layouts and actions."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from junqi import Batch, NO_ACTION, judge
from junqi.cuda_rollout import CudaBatch
from junqi.policy import make_move_network, sample_actions, tensor_observation
from junqi.setup_policy import load_setup_policy
from junqi.training import _sample_rollout, read_checkpoint


def cpu_batch(layouts):
    batch = Batch(len(layouts), 0)
    judge.reset_layouts(batch, layouts)
    return batch


def make_tape(layouts, ticks, rng):
    batch = cpu_batch(layouts)
    tape = np.full((ticks, len(layouts)), NO_ACTION, np.int32)
    for actions in tape:
        ids, offsets = batch.legal_actions(canonical=True)
        counts = np.diff(offsets)
        active = np.flatnonzero(counts)
        actions[active] = ids[offsets[active] + rng.integers(counts[active])]
        batch.step(actions, canonical=True)
    return tape


def cpu_legal(batch, size, width):
    ids, offsets = batch.legal_actions(canonical=True)
    counts = np.diff(offsets)
    if counts.max() > width:
        raise ValueError("increase --legal-width for this trajectory")
    legal = np.full((size, width), NO_ACTION, np.int32)
    row = np.repeat(np.arange(size), counts)
    column = np.arange(len(ids)) - np.repeat(offsets[:-1], counts)
    legal[row, column] = ids
    return legal


def sample_cpu(model, obs, legal, device, behavior):
    inputs = {name: value.to(device, non_blocking=True)
              for name, value in tensor_observation(obs, "cpu").items()}
    ids = torch.from_numpy(legal).to(device, non_blocking=True)
    logits, outcomes = model(inputs, ids, return_outcome_logits=True)
    actions, *_ = _sample_rollout(logits, ids, legal, outcomes, behavior)
    return actions


def sample_gpu(model, obs, ids, behavior):
    logits, outcomes = model(obs, ids, return_outcome_logits=True)
    actions, _, _ = sample_actions(logits, ids)
    outcomes.softmax(dim=1)
    if behavior:
        logits.log_softmax(dim=1)
    return actions


@torch.inference_mode()
def run_once(args, layouts, backend, tape, history, model=None, ticks=None, behavior=True):
    size = len(layouts)
    device = args.device
    on_gpu = backend == "gpu"
    batch = (CudaBatch(layouts, history_limit=history, legal_width=args.legal_width,
                       device=device, library=args.library) if on_gpu else cpu_batch(layouts))
    torch.manual_seed(args.seed)
    actions_log = []
    steps = len(tape) if tape is not None else ticks
    torch.cuda.synchronize(device)
    started = perf_counter()
    for tick in range(steps):
        if on_gpu:
            obs, legal, _ = batch.read()
            action = tape[tick] if model is None else sample_gpu(model, obs, legal, behavior)
            batch.step(action)
        else:
            obs = batch.observe(history_limit=history, canonical=True)
            if model is None:
                batch.legal_actions(canonical=True)
                action = tape[tick]
            else:
                legal = cpu_legal(batch, size, args.legal_width)
                action = sample_cpu(model, obs, legal, device, behavior)
            batch.step(action, canonical=True)
        if model is not None:
            actions_log.append(action)

    if on_gpu or model is not None:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    if on_gpu:
        batch.check()
    if model is None:
        return elapsed
    return elapsed, (torch.stack(actions_log).cpu().numpy() if on_gpu else np.stack(actions_log))


def benchmark(args, layouts, history, model=None, behavior=True):
    rng = np.random.default_rng(args.seed)
    tape = None if model is not None else make_tape(layouts, args.ticks, rng)
    gpu_tape = torch.from_numpy(tape).to(args.device) if tape is not None else None
    reference = tape
    durations = {"cpu": [], "gpu": []}
    paired_speedups = []
    for backend in ("cpu", "gpu"):
        batch_tape = gpu_tape if backend == "gpu" else tape
        run_once(args, layouts, backend, None if batch_tape is None else batch_tape[:4],
                 history, model=model, ticks=4, behavior=behavior)
    for repeat in range(args.repeats):
        values = {}
        for backend in (("cpu", "gpu") if repeat % 2 == 0 else ("gpu", "cpu")):
            batch_tape = gpu_tape if backend == "gpu" else tape
            measured = run_once(args, layouts, backend, batch_tape, history,
                                model=model, ticks=args.ticks, behavior=behavior)
            elapsed = measured if model is None else measured[0]
            if model is not None:
                sampled = measured[1]
                if reference is None:
                    reference = sampled
                else:
                    np.testing.assert_array_equal(sampled, reference)
            durations[backend].append(elapsed)
            values[backend] = elapsed
        paired_speedups.append(values["cpu"] / values["gpu"])
    plies = int(np.count_nonzero(reference != NO_ACTION))
    return {"envs": len(layouts), "plies": plies, "ticks": args.ticks,
            "seconds": durations, "plies_per_second": {
                backend: plies / median(times) for backend, times in durations.items()},
            "paired_speedups": paired_speedups, "median_speedup": median(paired_speedups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--setup", help="human or learned deployment policy")
    parser.add_argument("--checkpoint", help="Ataraxos-style checkpoint for the model timing")
    parser.add_argument("--mode", choices=("engine", "model", "both"), default="both")
    parser.add_argument("--engine-envs", type=int, nargs="+", default=[96, 384, 1024])
    parser.add_argument("--model-envs", type=int, default=96)
    parser.add_argument("--ticks", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--legal-width", type=int, default=192)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.mode != "engine" and not args.checkpoint:
        parser.error("--checkpoint is required for model timing")
    if min(args.ticks, args.repeats, args.legal_width, args.model_envs, *args.engine_envs) < 1:
        parser.error("ticks, repeats, width and environment sizes must be positive")
    torch.set_num_threads(1)
    setup = load_setup_policy(args.setup, args.device) if args.setup else None

    def make_layouts(size):
        rng = np.random.default_rng(args.seed)
        if setup is not None:
            return setup.sample_layouts(rng, size)
        return [judge.random_layouts(int(seed)) for seed in rng.integers(2**63, size=size)]

    result = {"device": torch.cuda.get_device_name(args.device), "seed": args.seed,
              "legal_width": args.legal_width, "setup": args.setup}
    if args.mode != "model":
        result["engine"] = [benchmark(args, make_layouts(size), 32) for size in args.engine_envs]
    if args.mode != "engine":
        checkpoint = read_checkpoint(args.checkpoint)
        config = checkpoint["model_config"]
        if config["architecture"] != "ataraxos":
            parser.error("model benchmark requires an Ataraxos checkpoint")
        model = make_move_network(**config).to(args.device).eval()
        model.load_state_dict(checkpoint["model"])
        result["checkpoint_update"] = checkpoint["update"]
        result["model_config"] = config
        result["model"] = benchmark(args, make_layouts(args.model_envs), config["history_length"],
                                    model, checkpoint["config"]["target_kl"] > 0)
        result["model"]["same_sampled_actions"] = True
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
