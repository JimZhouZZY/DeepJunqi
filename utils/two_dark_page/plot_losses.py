#!/usr/bin/env python3
"""按代数绘制各项损失。

plot_training.py 画的是最近一段跑得怎么样，横轴是 update；这张画的是整条
训练史上各项损失走到了哪里，横轴是代数。两者共用 panel 的画板。

每块面板画两条：原始曲线（淡）与滑动中位数（实）。原始那条留着是因为噪声
本身就是信息——某一段突然变抖，和中位数挪了位置，是两回事。
"""

from __future__ import annotations

import argparse
import html
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from plot_training import load_jsonl, panel  # noqa: E402

SOURCE_UPDATE = 380
COLUMNS = 2
MAX_POINTS = 1100
MIN_COVERAGE = 0.1

# 标题与字段
PANELS = (
  ("策略损失 policy loss", (("原始", "policy_loss"), ("滑动中位数", "policy_loss_smooth"))),
  ("价值损失 value loss", (("原始", "value_loss"), ("滑动中位数", "value_loss_smooth"))),
  ("策略熵 entropy", (("原始", "entropy"), ("滑动中位数", "entropy_smooth"))),
  (
    "KL 散度",
    (
      ("approx_kl", "approx_kl"),
      ("behavior_kl", "behavior_kl"),
      ("approx 中位数", "approx_kl_smooth"),
    ),
  ),
  (
    "录制者交叉熵 recorder CE",
    (("原始", "replay_loss"), ("滑动中位数", "replay_loss_smooth")),
  ),
  ("梯度范数 grad norm", (("原始", "grad_norm"), ("滑动中位数", "grad_norm_smooth"))),
)

SMOOTHED = ("policy_loss", "value_loss", "entropy", "approx_kl", "replay_loss", "grad_norm")


def generation(update):
  return SOURCE_UPDATE + int(update)


def smooth(rows, key, window):
  """滑动中位数。中位数而不是均值，因为这些指标偶有尖刺，均值会被一个点带偏。"""
  values = [row.get(key) for row in rows]
  half = max(1, window // 2)
  for index, row in enumerate(rows):
    if values[index] is None:
      continue
    near = [v for v in values[max(0, index - half) : index + half + 1] if v is not None]
    if near:
      row[f"{key}_smooth"] = statistics.median(near)


def covered(rows, key):
  """这个字段在画出来的行里占多大比例。"""
  return sum(1 for row in rows if row.get(key) is not None) / len(rows) if rows else 0.0


def decimate(rows, limit):
  """等步长抽稀，返回抽后的行与步长。步长要交给 panel，否则线会断成点。"""
  if len(rows) <= limit:
    return rows, 1
  step = -(-len(rows) // limit)
  return rows[::step], step


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--metrics", required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--since", type=int, help="只画这一代之后的")
  parser.add_argument("--until", type=int, help="只画这一代之前的")
  parser.add_argument("--window", type=int, default=0, help="滑动中位数窗口，0 为按点数自适应")
  args = parser.parse_args()

  rows = {int(row["update"]): row for row in load_jsonl(Path(args.metrics)) if "update" in row}
  rows = [dict(rows[key]) for key in sorted(rows)]
  for row in rows:
    row["generation"] = generation(row["update"])
    # 保持段里 λ 严格为 0，根本不取辅助批，写下的 replay_loss 是占位的 0 而不是
    # 真的交叉熵。画进去会让 CE 看起来“本来是零，然后跳到 4.1”。
    if not row.get("replay_weight"):
      row.pop("replay_loss", None)
  if args.since is not None:
    rows = [row for row in rows if row["generation"] >= args.since]
  if args.until is not None:
    rows = [row for row in rows if row["generation"] <= args.until]
  if not rows:
    raise SystemExit("这个代数区间里没有数据")

  window = args.window or max(5, min(99, len(rows) // 40 * 2 + 1))
  for key in SMOOTHED:
    smooth(rows, key, window)

  # 抽稀只为了让线画得出来；抽之前先平滑，免得把尖刺当成趋势。
  drawn, step = decimate(rows, MAX_POINTS)
  # 只覆盖一小段的字段在全史图里会被挤成一条竖线，什么也看不出来；
  # 它们留给缩放后的那张（--since），在那里占满整幅。
  boards = [
    (title, series)
    for title, series in PANELS
    if max(covered(drawn, key) for _, key in series) >= MIN_COVERAGE
  ]
  if not boards:
    raise SystemExit("这个代数区间里没有可画的字段")
  bounds = (drawn[0]["generation"], drawn[-1]["generation"])
  # 代数步长 = update 步长（两者差一个常数）
  step_generations = step

  columns, panel_width, panel_height = COLUMNS, 760, 300
  columns = min(columns, len(boards))
  margin_x, margin_y, gap = 48, 96, 24
  design_rows = -(-len(boards) // columns)
  width = margin_x * 2 + panel_width * columns + gap * (columns - 1)
  height = margin_y + panel_height * design_rows + gap * (design_rows - 1) + 36

  svg = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
    f'viewBox="0 0 {width} {height}">'
  ]
  svg.append('<rect width="100%" height="100%" fill="#f6f7f9"/>')
  svg.append(
    f'<text x="{margin_x}" y="42" font-size="26" font-family="Georgia,serif" '
    f'font-weight="700" fill="#172033">四暗军棋 · 损失项随代数变化</text>'
  )
  note = (
    f"第 {bounds[0]:,}–{bounds[1]:,} 代 · {len(rows):,} 次更新"
    f"{f'（每 {step} 次取一点）' if step > 1 else ''}"
    f" · 滑动中位数窗口 {window} · 曲线断开处是训练阶段的分界"
  )
  svg.append(
    f'<text x="{margin_x}" y="68" font-size="13" font-family="Arial" '
    f'fill="#64748b">{html.escape(note)}</text>'
  )

  for index, (title, series) in enumerate(boards):
    column, line = index % columns, index // columns
    x = margin_x + column * (panel_width + gap)
    y = margin_y + line * (panel_height + gap)
    present = [name_key for name_key in series if covered(drawn, name_key[1]) > 0]
    panel(
      svg,
      x,
      y,
      panel_width,
      panel_height,
      title,
      drawn if present else [],
      present,
      x_key="generation",
      x_label="代数",
      x_bounds=bounds,
      x_step=step_generations,
    )

  svg.append("</svg>")
  output = Path(args.output)
  output.write_text("\n".join(svg), encoding="utf-8")
  print(
    f"{output} · 第 {bounds[0]:,}–{bounds[1]:,} 代 · {len(boards)} 块面板："
    + "、".join(title.split()[0] for title, _ in boards)
  )


if __name__ == "__main__":
  main()
