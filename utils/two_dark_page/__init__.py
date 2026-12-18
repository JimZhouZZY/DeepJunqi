"""双人暗棋的展示、阵型与训练监控工具。"""

from pathlib import Path

_checkout = Path(__file__).resolve().parents[2]
ROOT = (
  _checkout
  if (_checkout / "pyproject.toml").is_file() and (_checkout / "src/junqi").is_dir()
  else Path.cwd()
)
