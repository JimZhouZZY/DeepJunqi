"""DeepJunqi 的展示、数据准备、监控与性能工具。"""

from pathlib import Path

_checkout = Path(__file__).resolve().parents[1]
PROJECT_ROOT = (
  _checkout
  if (_checkout / "pyproject.toml").is_file() and (_checkout / "src/junqi").is_dir()
  else Path.cwd()
)
