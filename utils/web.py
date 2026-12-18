"""本机军棋工作台的启动入口、页面资源和 HTTP 接口。"""

import argparse
import json
import os
import re
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryFile
from urllib.parse import parse_qs

from junqi import RULESET
from junqi.agent import make_policy
from utils.web_session import MODEL_RULESETS, SCENARIO_ID, RequestError, Workbench, load_scenarios

_STATIC = {
  "/history.js": ("history.js", "text/javascript; charset=utf-8"),
  "/style.css": ("style.css", "text/css; charset=utf-8"),
  "/workbench.js": ("workbench.js", "text/javascript; charset=utf-8"),
  "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UI = Path(__file__).with_name("assets") / "web_ui"
_GAME_ROUTE = re.compile(
  r"/api/games/([0-9a-f]{32})"
  r"(?:/(move|move-options|pass|resign|amend|advance|analysis|quiet-urgency|undo|restart))?"
)
_SCENARIO_ROUTE = re.compile(rf"/api/scenarios/({SCENARIO_ID})(/analysis)?")
_MAX_BODY = 4096
# 最长的 JGS 复盘约 8 KiB，Base64 后仍远小于这个上限。
_MAX_REPLAY_BODY = 64 * 1024


class Handler(BaseHTTPRequestHandler):
  def send_payload(self, payload, content_type, status=HTTPStatus.OK):
    self.send_response(status)
    self.send_header("Content-Type", content_type)
    self.send_header("Content-Length", str(len(payload)))
    self.send_header("Cache-Control", "no-store")
    self.send_header("X-Content-Type-Options", "nosniff")
    self.send_header(
      "Content-Security-Policy",
      "default-src 'self'; style-src 'self' 'unsafe-inline'; "
      "base-uri 'none'; frame-ancestors 'none'",
    )
    self.end_headers()
    self.wfile.write(payload)

  def send_json(self, data, status=HTTPStatus.OK):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    self.send_payload(payload.encode("utf-8"), "application/json; charset=utf-8", status)

  # 工作台仅接受本机地址与同源请求。
  def verify_origin(self):
    host = self.headers.get("Host")
    port = self.server.server_port
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
      raise RequestError("请从服务器显示的本机地址打开。", HTTPStatus.FORBIDDEN)
    origin = self.headers.get("Origin")
    if origin is not None and origin != f"http://{host}":
      raise RequestError("请求来源与工作台地址不同。", HTTPStatus.FORBIDDEN)

  def read_json(self, limit=_MAX_BODY):
    if self.headers.get_content_type() != "application/json":
      raise RequestError("请求必须使用 JSON。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
    length = self.headers.get("Content-Length", "")
    if not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= limit:
      raise RequestError("请求大小无效。")
    try:
      data = json.loads(self.rfile.read(int(length)).decode("utf-8"))
    except (ValueError, RecursionError) as error:
      raise RequestError("无法读取请求内容。") from error
    if not isinstance(data, dict):
      raise RequestError("请求内容必须是对象。")
    return data

  def do_GET(self):
    try:
      self.verify_origin()
      path = self.path.partition("?")[0]
      if path in ("/", "/four-dark", "/two-dark"):
        two = path == "/two-dark" or (
          path == "/" and getattr(self.server, "ruleset", RULESET) == "two-dark-v1"
        )
        page = (_UI / "index.html").read_text(encoding="utf-8")
        page = page.replace("__RULESET__", "two-dark" if two else "four-dark")
        self.send_payload(page.encode("utf-8"), "text/html; charset=utf-8")
        return
      if path in _STATIC:
        name, content_type = _STATIC[path]
        try:
          payload = (_UI / name).read_bytes()
        except OSError as error:
          raise RequestError("无法读取页面。", HTTPStatus.INTERNAL_SERVER_ERROR) from error
        self.send_payload(payload, content_type)
        return
      app = self.server.app
      if path == "/api/config":
        self.send_json(app.config)
        return
      scenario = _SCENARIO_ROUTE.fullmatch(path)
      if scenario and not scenario[2]:
        self.send_json(app.scenario_frames(scenario[1]))
        return
      match = _GAME_ROUTE.fullmatch(path)
      if match and match[2] is None:
        with app.lock:
          state = app.get(match[1]).state()
        self.send_json(state)
        return
      raise RequestError("找不到页面。", HTTPStatus.NOT_FOUND)
    except RequestError as error:
      self.send_json({"error": str(error)}, error.status)

  def do_POST(self):
    try:
      self.verify_origin()
      path, _, query = self.path.partition("?")
      if path.startswith("/api/models/"):
        ruleset = path.removeprefix("/api/models/")
        params = parse_qs(query)
        name = params.get("name", [""])[0]
        coordinate_format = params.get("coordinate_format", [None])[0]
        if ruleset not in MODEL_RULESETS or not name.strip() or len(name) > 255:
          raise RequestError("请选择玩法和模型文件。")
        if self.headers.get_content_type() != "application/octet-stream":
          raise RequestError("请选择本地权重文件。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,10}", length) or not 0 < int(length) <= 2**31:
          raise RequestError("模型文件为空或超过 2 GiB。", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        # 分块接收文件；推理器完成加载后立即释放临时副本。
        with TemporaryFile() as source:
          remaining = int(length)
          while remaining:
            chunk = self.rfile.read(min(remaining, 1024 * 1024))
            if not chunk:
              raise RequestError("模型文件传输中断。")
            source.write(chunk)
            remaining -= len(chunk)
          source.seek(0)
          model = (
            self.server.app.add_model(ruleset, name, source, coordinate_format)
            if coordinate_format
            else self.server.app.add_model(ruleset, name, source)
          )
        self.send_json(model)
        return
      if path.startswith("/api/two-dark/"):
        result = self.server.app.two_dark_request(
          path.removeprefix("/api/two-dark/"), self.read_json()
        )
        self.send_json(result)
        return
      match = _GAME_ROUTE.fullmatch(path)
      scenario = _SCENARIO_ROUTE.fullmatch(path)
      if path not in ("/api/games", "/api/layouts", "/api/scenarios") and not (
        match and match[2] or scenario and scenario[2]
      ):
        raise RequestError("找不到操作。", HTTPStatus.NOT_FOUND)
      data = self.read_json(_MAX_REPLAY_BODY if path == "/api/scenarios" else _MAX_BODY)
      app = self.server.app
      # 分析自行取锁：只在取出局面时占用，计算期间其他请求照常处理。
      if scenario:
        result = app.scenario_analysis(scenario[1], data)
      elif match and match[2] == "analysis":
        result = app.analysis(match[1], data)
      else:
        with app.lock:
          if path == "/api/layouts":
            result = app.layouts(data)
          elif path == "/api/scenarios":
            result = app.import_replay(data)
          elif match:
            result = app.update(match[1], match[2], data)
          else:
            result = app.create(data)
      self.send_json(result)
    except RequestError as error:
      self.send_json({"error": str(error)}, error.status)
    except Exception as error:
      # 未预料的异常也要答复；否则连接直接断开，页面只能看到一次莫名的网络错误。
      self.log_error("Workbench operation failed: %r", error)
      self.send_json({"error": "策略运行失败，请查看服务日志。"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--model",
    action="append",
    default=[],
    metavar="RULESET=PATH",
    help="预载行棋权重，例如 two-dark-v1=runs/two.pt；可重复传入",
  )
  parser.add_argument(
    "--search-model",
    action="append",
    default=[],
    metavar="PATH",
    help="预载带推理时搜索的四暗权重；可重复传入",
  )
  parser.add_argument("--search-rollouts", type=int, default=64)
  parser.add_argument("--search-depth", type=int, default=8)
  parser.add_argument("--search-candidates", type=int, default=8)
  parser.add_argument("--search-network-kl", type=float, default=0.05)
  parser.add_argument(
    "--search-crowded-network-kl",
    type=float,
    default=0.0,
    help="敌方满员时的信赖域系数，零为全程固定；按存子数插值回 --search-network-kl",
  )
  parser.add_argument("--search-crowded-pieces", type=int, default=49)
  parser.add_argument("--search-settled-pieces", type=int, default=42)
  parser.add_argument(
    "--belief",
    type=Path,
    metavar="PATH",
    help="搜索采样隐藏阵型用的信念网络权重；不传则在规则约束下近似均匀采样",
  )
  parser.add_argument("--layouts", type=Path, help="human layout pool or deployment checkpoint")
  parser.add_argument(
    "--scenario",
    type=Path,
    action="append",
    default=[],
    help="judge replay with scenario metadata, or a JSON list of such replays (repeatable)",
  )
  parser.add_argument(
    "--threads", type=int, default=min(4, os.cpu_count() or 1), help="CPU inference threads"
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--precision",
    choices=("fp32", "bf16"),
    default="fp32",
    help="四暗行棋权重与搜索的推理精度；bf16 需要原生支持 BF16 的 CUDA GPU",
  )
  parser.add_argument("--port", type=int, default=8765)
  parser.add_argument("--ruleset", choices=MODEL_RULESETS, default=RULESET)
  parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
  args = parser.parse_args()
  if args.threads < 1 or not 0 <= args.port <= 65535:
    parser.error("threads must be positive and port must be between 0 and 65535")
  # 信念网络只在搜索里采样隐藏阵型，没有 --search-model 时它一次也不会被调用。
  if args.belief is not None and not args.search_model:
    parser.error("--belief 只作用于搜索，请同时传入 --search-model")

  try:
    if args.layouts and args.layouts.suffix.lower() != ".json":
      import torch

      torch.set_num_threads(args.threads)
    models = [("strong", "强启发式", make_policy("strong")), ("random", "随机策略", None)]
    setup, label = None, "随机合法布阵"
    if args.layouts:
      from junqi.agent import HumanLayoutPolicy, load_setup_policy

      setup = load_setup_policy(args.layouts, args.device)
      label = "人类阵型池" if isinstance(setup, HumanLayoutPolicy) else "预设布阵策略"
    app = Workbench(
      models,
      setup,
      label,
      load_scenarios(args.scenario),
      device=args.device,
      threads=args.threads,
      precision=args.precision,
    )
    for item in args.model:
      ruleset, _, path = item.partition("=")
      if ruleset not in MODEL_RULESETS or not path:
        parser.error("--model 使用 four-dark-v1=路径 或 two-dark-v1=路径")
      checkpoint = Path(path)
      app.add_model(ruleset, checkpoint.name, checkpoint)
    belief = None
    if args.belief is not None:
      from junqi.search import BeliefSampler

      belief = BeliefSampler.load(args.belief, args.device, precision=args.precision)
    for path in args.search_model:
      checkpoint = Path(path)
      staged = f"→{args.search_crowded_network_kl:g}" if args.search_crowded_network_kl else ""
      label = (
        f"{checkpoint.name} · 搜索 {args.search_rollouts}×{args.search_depth}"
        f" β={args.search_network_kl:g}{staged}"
        f"{' · 信念' if belief is not None else ''}"
      )
      options = {
        "rollouts": args.search_rollouts,
        "depth": args.search_depth,
        "max_candidates": args.search_candidates,
        "network_kl": args.search_network_kl,
        "crowded_network_kl": args.search_crowded_network_kl,
        "crowded_pieces": args.search_crowded_pieces,
        "settled_pieces": args.search_settled_pieces,
        "belief": belief,
      }
      app.add_model(RULESET, label, checkpoint, search=options)
    # 启动时指定的四暗模型优先列入默认对阵。
    app.config["models"].sort(key=lambda model: model["id"] in ("strong", "random"))
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
      server.app = app
      server.ruleset = args.ruleset
      print(f"Junqi workbench at http://127.0.0.1:{server.server_port}", flush=True)
      server.serve_forever()
  except (ImportError, KeyError, OSError, RuntimeError, ValueError, RequestError) as error:
    parser.error(str(error))
  except KeyboardInterrupt:
    pass


if __name__ == "__main__":
  main()
