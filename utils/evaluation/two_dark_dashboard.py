"""Render local two-dark JSON telemetry as a standalone HTML report."""

import argparse
import html
import json
import math
import time
from pathlib import Path

from junqi.checkpoint import atomic_write

COLORS = ("#235b8e", "#c0523a", "#087c68")


def rows(path, update_key):
  if not path.exists():
    return {}
  result = {}
  for line in path.read_text(encoding="utf-8").splitlines():
    try:
      row = json.loads(line)
    except json.JSONDecodeError:
      continue  # The trainer may be writing the last line.
    if isinstance(row, dict) and type(row.get(update_key)) is int:
      result[row[update_key]] = row
  return result


def finite(value):
  return type(value) in (int, float) and math.isfinite(value)


def metrics(row):
  ranks = row.get("ranks") or []
  seconds = max((r.get("seconds", 0) for r in ranks), default=0)
  result = {
    "steps/s": sum(rank.get("steps", 0) for rank in ranks) / seconds if seconds > 0 else None,
  }
  for key in ("decisive", "draws", "repetition_draws"):
    values = [rank[key] for rank in ranks if finite(rank.get(key))]
    result[key] = sum(values) if values else None
  weights = {
    "policy_loss": "used_samples",
    "value_loss": "used_samples",
    "entropy": "used_samples",
    "setup_policy_entropy": "setup_samples",
    "mean_draw_reward": "draws",
  }
  for key, weight in weights.items():
    values = [(rank[key], rank.get(weight, 0)) for rank in ranks if finite(rank.get(key))]
    total = sum(count for _, count in values)
    result[key] = sum(value * count for value, count in values) / total if total else None
  return result


def panel(title, data, fields, end, step, bounds=None):
  stamps = sorted(data)
  series = [
    [(update, data[update][key]) for update in stamps if finite(data[update].get(key))]
    for key, _ in fields
  ]
  values = [value for points in series for _, value in points]
  low, high = bounds if bounds else (min(values, default=0), max(values, default=1))
  if low == high:
    padding = abs(low) * 0.08 or 0.05
    low, high = low - padding, high + padding

  def x(update):
    return 64 + (update - 1) * 576 / max(end - 1, 1)

  def y(value):
    return 228 - (value - low) * 212 / (high - low)

  grid = "".join(
    f'<path d="M64 {y(value):.2f}H640" stroke="#dbe2e9"/>'
    f'<text x="56" y="{y(value) + 4:.2f}" text-anchor="end">{value:.3g}</text>'
    for value in (low, (low + high) / 2, high)
  )
  traces = []
  legend = []
  for points, (_, name), color in zip(series, fields, COLORS):
    segments = []
    for update, value in points:
      if not segments or update - segments[-1][-1][0] > step:
        segments.append([])
      segments[-1].append((update, value))
    for segment in segments:
      vertices = " ".join(f"{x(update):.2f},{y(value):.2f}" for update, value in segment)
      traces.append(
        f'<polyline points="{vertices}" fill="none" stroke="{color}" stroke-width="1.5"/>'
      )
      if step != 1 or len(segment) == 1:
        traces.extend(
          f'<circle cx="{x(update):.2f}" cy="{y(value):.2f}" r="2.6" fill="{color}">'
          f"<title>Update {update:,} | {value:.5g}</title></circle>"
          for update, value in segment
        )
    legend.append(f'<span style="color:{color}">{html.escape(name)}</span>')
  empty = (
    '<text x="352" y="115" text-anchor="middle">No recorded observations</text>'
    if not values
    else ""
  )
  ticks = f'<text x="64" y="251">1</text><text x="640" y="251" text-anchor="end">{end:,}</text>'
  return (
    f"<section><h2>{html.escape(title)}</h2><svg viewBox='0 0 658 262' role='img' "
    f"aria-label='{html.escape(title, quote=True)}'>"
    f"{grid}{''.join(traces)}{empty}{ticks}"
    f'<text x="352" y="251" text-anchor="middle">Update</text></svg>'
    f"<footer>{''.join(legend)}</footer></section>"
  )


def render(run, output, evaluation_every):
  train = {update: metrics(row) for update, row in rows(run / "metrics.jsonl", "update").items()}
  evaluations = rows(run / "evaluation-schedule" / "summary.jsonl", "target_update")
  probes = rows(run / "fixed-training-probes.jsonl", "target_update")
  end = max((*train, *evaluations, *probes), default=1)
  charts = (
    (
      "Evaluation score",
      evaluations,
      (("fixed_reference_score_all", "Fixed opponent"), ("random_score_all", "Random")),
      evaluation_every,
      (0, 1),
    ),
    ("Training throughput", train, (("steps/s", "Environment steps/s"),), 1, None),
    ("Move losses", train, (("value_loss", "Value"), ("policy_loss", "Policy")), 1, None),
    ("Entropy", train, (("entropy", "Move"), ("setup_policy_entropy", "Setup")), 1, None),
    (
      "Game outcomes per update",
      train,
      (("decisive", "Decisive"), ("draws", "Draws"), ("repetition_draws", "Repetition draws")),
      1,
      None,
    ),
    ("Draw reward", train, (("mean_draw_reward", "Mean terminal reward"),), 1, None),
    (
      "Policy on fixed states",
      probes,
      (("fixed_policy_kl", "KL divergence"), ("fixed_entropy", "Entropy")),
      evaluation_every,
      None,
    ),
    (
      "Gradients on fixed states",
      probes,
      (("actor_grad_norm", "Actor"), ("critic_grad_norm", "Critic")),
      evaluation_every,
      None,
    ),
  )
  panels = "".join(
    panel(title, data, fields, end, step, bounds)
    for title, data, fields, step, bounds in charts
    if data or data is not probes
  )
  document = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two-dark training</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f2f4f7;color:#182840;font:15px system-ui,sans-serif}}
main{{max-width:1420px;margin:auto;padding:clamp(12px,3vw,36px)}}
h1,h2{{font-family:Georgia,serif}} h1{{margin:0}} h2{{font-size:20px;margin:0}}
p{{color:#485a71}} article{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
section{{min-width:0;border:1px solid #cbd5e1;border-radius:10px;background:white;padding:14px}}
svg{{display:block;width:100%;height:auto}} text{{fill:#526580;font:12px system-ui,sans-serif}}
footer{{display:flex;gap:14px;flex-wrap:wrap;font-size:13px}}
@media(max-width:750px){{article{{grid-template-columns:minmax(0,1fr)}}}}
</style>
<main><h1>Two-dark training</h1><p>Updates 1–{end:,} · Raw observations</p>
<article>{panels}</article></main></html>"""
  atomic_write(output, lambda handle: handle.write(document))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run-dir", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--evaluation-every", type=int, default=50)
  parser.add_argument("--watch-seconds", type=float)
  args = parser.parse_args()
  if args.evaluation_every < 1 or (args.watch_seconds is not None and args.watch_seconds <= 0):
    parser.error("intervals must be positive")
  while True:
    render(args.run_dir, args.output, args.evaluation_every)
    if args.watch_seconds is None:
      break
    time.sleep(args.watch_seconds)


if __name__ == "__main__":
  main()
