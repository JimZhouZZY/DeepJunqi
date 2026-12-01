#!/usr/bin/env python3
"""Build a standalone, double-clickable HTML dashboard for two-dark training."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from plot_two_dark_training import evaluation_rows, load_jsonl


def percent(value: float) -> str:
    return f"{100.0 * float(value):.2f}%"


def latest_throughput(row) -> float | None:
    ranks = row.get("ranks", [])
    if not ranks:
        return None
    steps = sum(int(rank.get("steps", 0)) for rank in ranks)
    seconds = max(float(rank.get("seconds", 0.0)) for rank in ranks)
    return steps / seconds if seconds > 0 else None


def build(args) -> None:
    svg = Path(args.svg).read_text(encoding="utf-8")
    metrics = load_jsonl(Path(args.metrics)) if args.metrics else []
    current = max(metrics, key=lambda row: int(row["update"])) if metrics else {}
    rows = evaluation_rows(args.summary, args.fixed_evals_dir, args.fixed_reference_update, current.get("update"))
    latest = rows[-1] if rows else {}
    throughput = latest_throughput(current)
    latest_fixed = next((row for row in reversed(rows) if row.get("fixed_reference_score_all") is not None), None)
    random_rows = [row for row in rows if row.get("random_score_all") is not None]
    latest_random = random_rows[-1] if random_rows else None
    cards = [
        ("Latest vs fixed opponent", f"{percent(latest_fixed['fixed_reference_score_all'])} @ {latest_fixed['target_update']}" if latest_fixed else "not measured"),
        ("Latest vs random", f"{percent(latest_random['random_score_all'])} @ {latest_random['target_update']}" if latest_random else "not measured"),
        ("Latest evaluated update", f"update {latest.get('target_update', '—')}" if latest else "not measured"),
        ("Latest throughput", f"{throughput:,.0f}/s" if throughput is not None else "—"),
    ]
    card_html = "".join(
        f"<div class='card'><div class='label'>{html.escape(label)}</div>"
        f"<div class='value'>{html.escape(value)}</div></div>"
        for label, value in cards
    )
    table_rows = "".join(
        "<tr>"
        f"<td>{int(row.get('target_update', 0)):,}</td>"
        f"<td>{format(int(row['total_env_steps']), ',') if 'total_env_steps' in row else '—'}</td>"
        f"<td>{percent(row['fixed_reference_score_all']) if row.get('fixed_reference_score_all') is not None else '—'}</td>"
        f"<td>{percent(row['random_score_all']) if row.get('random_score_all') is not None else '—'}</td>"
        f"<td>{format(float(row['env_steps_per_second']), ',.0f') if 'env_steps_per_second' in row else '—'}</td>"
        "</tr>"
        for row in rows
    )
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two-player dark Junqi training dashboard</title>
<style>
:root {{
  --paper: #f4f1eb;
  --ink: #172033;
  --muted: #64748b;
  --line: #d6d3cc;
  --card: #fffdf9;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--paper); color: var(--ink); font-family: Arial, sans-serif; }}
main {{ max-width: 1680px; margin: 0 auto; padding: 28px; }}
h1 {{ margin: 0 0 6px; font: 700 30px Georgia, serif; letter-spacing: -0.02em; }}
.sub {{ color: var(--muted); margin: 0 0 20px; font-size: 14px; }}
.cards {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 16px; }}
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 7px; padding: 15px 16px 14px; box-shadow: 0 1px 2px rgba(23,32,51,.04); }}
.label {{ color: var(--muted); font-size: 11px; letter-spacing: .08em; text-transform: uppercase; }}
.value {{ margin-top: 7px; font: 700 25px Georgia, serif; }}
.chart, .table {{ background: var(--card); border: 1px solid var(--line); border-radius: 7px; overflow: auto; box-shadow: 0 1px 2px rgba(23,32,51,.04); }}
.chart svg {{ display: block; width: 100%; height: auto; }}
.table {{ margin-top: 16px; padding: 15px; }}
.table h2 {{ margin: 0 0 10px; font: 600 18px Georgia, serif; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e5e2dc; padding: 8px 9px; text-align: right; white-space: nowrap; }}
th:first-child, td:first-child {{ text-align: left; }}
th {{ color: #475569; background: #faf8f3; font-weight: 600; position: sticky; top: 0; }}
@media (max-width: 800px) {{ .cards {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} main {{ padding: 16px; }} }}
</style>
</head>
<body>
<main>
  <h1>Two-player dark Junqi · Ataraxos training</h1>
  <p class="sub">Raw traces run from update 1. {"Evaluation checkpoints are ordered by update and use the fixed baseline at checkpoint " + str(args.fixed_reference_update) + " plus an independent random-opponent monitor." if rows else "Evaluation telemetry has not been attached to this training run yet."} {html.escape(args.phase_note)} Double-click this file to open it.</p>
  <section class="cards">{card_html}</section>
  <section class="chart">{svg}</section>
  <section class="table">
    <h2>Evaluation checkpoints</h2>
    <table>
      <thead><tr><th>Update</th><th>Total env steps</th><th>Vs {args.fixed_reference_update}</th><th>Vs random</th><th>Env steps/s</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </section>
</main>
</body>
</html>
"""
    Path(args.output).write_text(document, encoding="utf-8")
    print(json.dumps({"output": args.output, "evaluation_rows": len(rows)}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--svg", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metrics")
    parser.add_argument("--fixed-evals-dir")
    parser.add_argument("--fixed-reference-update", type=int, default=3000)
    parser.add_argument("--phase-note", default="")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
