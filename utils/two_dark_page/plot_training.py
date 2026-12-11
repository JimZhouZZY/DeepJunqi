#!/usr/bin/env python3
"""绘制训练指标与定期评测曲线。"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

COLORS = ["#165d9a", "#c23b22", "#147d64", "#7b4ab5", "#c27b24", "#267f9e"]


def load_jsonl(path: Path):
  return [
    json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
  ]


def fixed_reference_scores(directory: Path, reference_update: int):
  scores = {}
  paths = list(directory.glob(f"fixed-{reference_update}-eval-*.json"))
  paths.extend(directory.glob("fixed-baseline-eval-*.json"))
  for path in paths:
    try:
      data = json.loads(path.read_text(encoding="utf-8"))
      if int(data.get("reference_update", -1)) != reference_update:
        continue
      target = int(data["checkpoint_update"])
      cases = [
        case
        for case in data.get("cases", [])
        if case.get("name", "").startswith("current_vs_reference")
      ]
      if len(cases) != 2 or any(int(case.get("games", -1)) <= 0 for case in cases):
        continue
      scores[target] = sum(float(case["current_score_all"]) for case in cases) / len(cases)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
      continue
  return scores


def evaluation_rows(summary, directory, reference_update, last_update=None):
  # 四暗这条线没有定期评测摘要，缺文件时当空处理，不要让整张图画不出来。
  path = Path(summary)
  rows = (
    {int(row["target_update"]): row for row in load_jsonl(path) if "target_update" in row}
    if path.is_file()
    else {}
  )
  if directory:
    for target, score in fixed_reference_scores(Path(directory), reference_update).items():
      rows.setdefault(target, {"target_update": target})["fixed_reference_score_all"] = score
  return [rows[key] for key in sorted(rows) if last_update is None or key <= last_update]


def finite(value):
  return type(value) in (int, float) and math.isfinite(value)


def is_two_dark(row):
  """两暗按 rank 分别上报，四暗在 rank 0 上汇总成一行。"""
  return isinstance(row.get("ranks"), list)


_FOUR_DARK_DIRECT = (
  "policy_loss",
  "value_loss",
  "entropy",
  "approx_kl",
  "replay_loss",
  "replay_weight",
  "grad_norm",
  "clip_rate",
)


def aggregate_four_dark(rows, base_env_steps=0):
  result = []
  running_steps = int(base_env_steps)
  for row in rows:
    plies = int(row.get("plies", 0))
    games = int(row.get("games", 0))
    draws = int(row.get("draws", 0))
    seconds = float(row.get("rollout_seconds", 0)) + float(row.get("optimize_seconds", 0))
    running_steps += plies
    # 一局最多走 max_plies 手，所以这是本次更新用掉的推进额度占比。
    capacity = games * int(row.get("max_plies") or 0)
    entry = {
      "update": int(row["update"]),
      "env_steps_total": int(row.get("total_plies", running_steps)),
      "throughput": float(row.get("plies_per_second") or (plies / seconds if seconds else 0.0)),
      "games": games,
      "decisive_games": games - draws,
      "decisive_rate": (games - draws) / games if games else 0.0,
      "no_decisive_result_rate": draws / games if games else 0.0,
      "slot_utilization": plies / capacity if capacity else 0.0,
      "plies_per_game": plies / games if games else 0.0,
    }
    for key in _FOUR_DARK_DIRECT:
      if finite(row.get(key)):
        entry[key] = float(row[key])
    # 保持段里 λ 严格为 0，根本不取辅助批，写下的 replay_loss 是占位的 0 而不是
    # 真的交叉熵。把它画进去会把纵轴拉到零，真实区间就看不清了。
    if not entry.get("replay_weight"):
      entry.pop("replay_loss", None)
    if "replay_weight" in entry:
      # λ 比梯度范数小两个数量级，同一块面板里放大一百倍才看得见。
      entry["replay_weight_scaled"] = entry["replay_weight"] * 100
    result.append(entry)
  return result


def aggregate_metrics(rows, base_env_steps=0):
  if rows and not is_two_dark(rows[0]):
    return aggregate_four_dark(rows, base_env_steps)
  result = []
  running_steps = int(base_env_steps)
  for row in rows:
    ranks = row["ranks"]
    steps = sum(int(item["steps"]) for item in ranks)
    games = sum(int(item["envs"]) for item in ranks)
    decisive = sum(int(item["decisive"]) for item in ranks)
    seconds = max(float(item["seconds"]) for item in ranks)
    running_steps += steps
    total_steps = int(row.get("env_steps_total", running_steps))
    result.append(
      {
        "update": int(row["update"]),
        "env_steps_total": total_steps,
        "throughput": steps / seconds if seconds else 0.0,
        "games": games,
        "decisive_games": decisive,
        "decisive_rate": decisive / games if games else 0.0,
        "no_decisive_result_rate": 1.0 - decisive / games if games else 0.0,
        "slot_utilization": steps
        / sum(int(item["envs"]) * int(item.get("rollout_horizon", 202)) for item in ranks)
        if games
        else 0.0,
        "loss": sum(float(item["loss"]) for item in ranks) / len(ranks),
        "policy_loss": sum(float(item["policy_loss"]) for item in ranks) / len(ranks),
        "value_loss": sum(float(item["value_loss"]) for item in ranks) / len(ranks),
        "entropy": sum(float(item["entropy"]) for item in ranks) / len(ranks),
      }
    )
  return result


def scale(value, low, high, out_low, out_high):
  if high <= low:
    return (out_low + out_high) / 2
  return out_high - (value - low) / (high - low) * (out_high - out_low)


def scale_x(value, low, high, out_low, out_high):
  if high <= low:
    return (out_low + out_high) / 2
  return out_low + (value - low) / (high - low) * (out_high - out_low)


def nice_bounds(values):
  values = [float(value) for value in values if math.isfinite(float(value))]
  if not values:
    return 0.0, 1.0
  low, high = min(values), max(values)
  if high == low:
    pad = max(1.0, abs(high) * 0.1)
  else:
    pad = (high - low) * 0.08
  return low - pad, high + pad


def contiguous_groups(rows, x_key, step=1):
  """按 x 的步长切段。抽稀后的曲线步长不是 1，断线要按实际步长判。"""
  if not rows:
    return []
  groups = [[rows[0]]]
  for row in rows[1:]:
    if int(row[x_key]) == int(groups[-1][-1][x_key]) + step:
      groups[-1].append(row)
    else:
      groups.append([row])
  return groups


def label(value):
  if abs(value) >= 1_000_000:
    return f"{value / 1_000_000:.1f}M"
  if abs(value) >= 1_000:
    return f"{value / 1_000:.0f}k"
  if abs(value) < 1:
    return f"{value:.2f}"
  return f"{value:.1f}"


def panel(
  svg,
  x,
  y,
  width,
  height,
  title,
  rows,
  series,
  x_key="update",
  x_label="update",
  x_bounds=None,
  x_step=1,
):
  left, top, right, bottom = x + 68, y + 30, x + width - 20, y + height - 42
  svg.append(
    f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="5" fill="#ffffff" stroke="#cbd5e1"/>'
  )
  svg.append(
    f'<text x="{x + 18}" y="{y + 23}" font-size="15" font-family="Georgia,serif" font-weight="600" fill="#172033">{html.escape(title)}</text>'
  )
  if not rows:
    svg.append(
      f'<text x="{x + width / 2}" y="{y + height / 2}" text-anchor="middle" font-size="14" font-family="Arial" fill="#6b7280">no data</text>'
    )
    return
  available = [
    (name, key, [row for row in rows if key in row and row[key] is not None])
    for name, key in series
  ]
  available = [(name, key, data) for name, key, data in available if data]
  if not available:
    svg.append(
      f'<text x="{x + width / 2}" y="{y + height / 2}" text-anchor="middle" font-size="14" font-family="Arial" fill="#6b7280">no data</text>'
    )
    return
  all_y = [float(row[key]) for _, key, data in available for row in data]
  ymin, ymax = nice_bounds(all_y)
  x_rows = [row for _, _, data in available for row in data]
  if x_bounds is None:
    data_xmin, data_xmax = (
      min(float(row[x_key]) for row in x_rows),
      max(float(row[x_key]) for row in x_rows),
    )
  else:
    data_xmin, data_xmax = x_bounds
  x_span = max(data_xmax - data_xmin, 1.0)
  x_padding = max(x_span * 0.02, 0.5)
  xmin, xmax = data_xmin - x_padding, data_xmax + x_padding
  for ratio in (0.0, 0.5, 1.0):
    gy = top + ratio * (bottom - top)
    value = ymax - ratio * (ymax - ymin)
    svg.append(f'<line x1="{left}" y1="{gy:.1f}" x2="{right}" y2="{gy:.1f}" stroke="#e5e7eb"/>')
    svg.append(
      f'<text x="{left - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" font-family="Arial" fill="#64748b">{html.escape(label(value))}</text>'
    )
  for ratio in (0.0, 1.0):
    value = data_xmin + ratio * (data_xmax - data_xmin)
    gx = scale_x(value, xmin, xmax, left, right)
    svg.append(
      f'<text x="{gx:.1f}" y="{bottom + 20}" text-anchor="middle" font-size="11" font-family="Arial" fill="#64748b">{int(value):,}</text>'
    )
  for index, (name, key, series_rows) in enumerate(available):
    color = COLORS[index % len(COLORS)]
    # Evaluation rows are intentionally sparse, one point every 50
    # updates. Connect them across the gaps so the chart shows the actual
    # time series. Training traces remain split at missing updates.
    groups = (
      [series_rows] if x_key == "target_update" else contiguous_groups(series_rows, x_key, x_step)
    )
    for group in groups:
      points = []
      for row in group:
        px = scale_x(float(row[x_key]), xmin, xmax, left, right)
        py = scale(float(row[key]), ymin, ymax, top, bottom)
        points.append(f"{px:.1f},{py:.1f}")
      svg.append(
        f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="1.15" opacity="0.78"/>'
      )
      marker_stride = max(1, len(points) // 70)
      for marker_index in range(0, len(points), marker_stride):
        px, py = points[marker_index].split(",")
        svg.append(f'<circle cx="{px}" cy="{py}" r="1.7" fill="{color}" opacity="0.8"/>')
      if group is groups[-1] and points:
        px, py = points[-1].split(",")
        svg.append(
          f'<circle cx="{px}" cy="{py}" r="3.4" fill="#ffffff" stroke="{color}" stroke-width="2"/>'
        )
    lx = left + index * min(140, max(90, (right - left) / max(1, len(available))))
    svg.append(
      f'<line x1="{lx:.1f}" y1="{y + height - 15}" x2="{lx + 18:.1f}" y2="{y + height - 15}" stroke="{color}" stroke-width="2.5"/>'
    )
    svg.append(
      f'<text x="{lx + 23:.1f}" y="{y + height - 11}" font-size="11" font-family="Arial" fill="#334155">{html.escape(name)}</text>'
    )
  svg.append(
    f'<text x="{(left + right) / 2:.1f}" y="{y + height - 5}" text-anchor="middle" font-size="11" font-family="Arial" fill="#64748b">{html.escape(x_label)}</text>'
  )


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--metrics", required=True)
  parser.add_argument("--summary", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--fixed-evals-dir")
  parser.add_argument("--fixed-reference-update", type=int, default=3000)
  parser.add_argument(
    "--base-env-steps",
    type=int,
    default=0,
    help="environment steps already present before the first metrics row",
  )
  args = parser.parse_args()
  metric_rows = {int(row["update"]): row for row in load_jsonl(Path(args.metrics))}
  metrics = aggregate_metrics(
    [metric_rows[key] for key in sorted(metric_rows)], args.base_env_steps
  )
  summaries = evaluation_rows(
    args.summary,
    args.fixed_evals_dir,
    args.fixed_reference_update,
    metrics[-1]["update"] if metrics else None,
  )
  supervised = any("replay_loss" in row for row in metrics)
  four_dark = any("plies_per_game" in row for row in metrics)
  # 监督那一行只有四暗带监督时才画，否则会多出三块空面板。
  width, height = 1600, (2080 if supervised else 1700)
  svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
  ]
  svg.append('<rect width="100%" height="100%" fill="#f6f7f9"/>')
  title = (
    "Four-player dark Junqi training dashboard"
    if four_dark
    else "Two-player dark Junqi training dashboard"
  )
  svg.append(
    f'<text x="48" y="42" font-size="26" font-family="Georgia,serif" font-weight="700" fill="#172033">{html.escape(title)}</text>'
  )
  evaluation_note = (
    "evaluation points every 50 updates" if summaries else "evaluation telemetry not attached"
  )
  svg.append(
    f'<text x="48" y="68" font-size="13" font-family="Arial" fill="#64748b">updates {metrics[0]["update"] if metrics else "-"}–{metrics[-1]["update"] if metrics else "-"} · raw traces from update {metrics[0]["update"] if metrics else "-"} · gaps mark phase transitions · {evaluation_note}</text>'
  )
  # 接续训练的 update 不从 1 开始，写死 1 会把整条曲线挤到右边。
  x_bounds = (float(metrics[0]["update"]), float(metrics[-1]["update"])) if metrics else None
  panel(
    svg,
    40,
    90,
    740,
    350,
    "Evaluation scores",
    summaries,
    [
      (f"vs {args.fixed_reference_update}", "fixed_reference_score_all"),
      ("vs random", "random_score_all"),
    ],
    x_key="target_update",
    x_bounds=x_bounds,
  )
  panel(
    svg,
    820,
    90,
    740,
    350,
    "Training throughput",
    metrics,
    [("plies/s" if four_dark else "env steps/s", "throughput")],
    x_bounds=x_bounds,
  )
  panel(
    svg,
    40,
    470,
    740,
    350,
    "Loss terms",
    metrics,
    [("total loss", "loss"), ("policy loss", "policy_loss"), ("value loss", "value_loss")],
    x_bounds=x_bounds,
  )
  panel(svg, 820, 470, 740, 350, "Entropy", metrics, [("entropy", "entropy")], x_bounds=x_bounds)
  panel(
    svg,
    40,
    850,
    740,
    350,
    "Decisive results per rollout",
    metrics,
    [("decisive", "decisive_rate"), ("no decisive result", "no_decisive_result_rate")],
    x_bounds=x_bounds,
  )
  panel(
    svg,
    820,
    850,
    740,
    350,
    "Rollout slot utilization",
    metrics,
    [("valid env steps / rollout capacity", "slot_utilization")],
    x_bounds=x_bounds,
  )
  if four_dark:
    panel(
      svg,
      40,
      1230,
      740,
      350,
      "Game length",
      metrics,
      [("plies per game", "plies_per_game")],
      x_bounds=x_bounds,
    )
  panel(
    svg,
    820,
    1230,
    740,
    350,
    "Cumulative environment steps",
    metrics,
    [("env steps total", "env_steps_total")],
    x_bounds=x_bounds,
  )
  if supervised:
    panel(
      svg,
      40,
      1610,
      740,
      350,
      "Recorder cross entropy",
      metrics,
      [("-log p(recorder move)", "replay_loss")],
      x_bounds=x_bounds,
    )
    panel(
      svg,
      820,
      1610,
      740,
      350,
      "Supervision weight and gradient norm",
      metrics,
      [("lambda x 100", "replay_weight_scaled"), ("pre-clip grad norm", "grad_norm")],
      x_bounds=x_bounds,
    )
  svg.append("</svg>")
  Path(args.output).write_text("\n".join(svg) + "\n", encoding="utf-8")
  print(
    json.dumps(
      {"metrics_rows": len(metrics), "evaluation_rows": len(summaries), "output": args.output}
    )
  )


if __name__ == "__main__":
  main()
