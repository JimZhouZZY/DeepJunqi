"""Serve the local four-dark Junqi workbench and its referee-backed games."""

import argparse
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from sys import float_info
from threading import Lock

import numpy as np

from . import CELLS, RULESET, SEATS, Game, board, judge, transform_action
from .evaluation import CheckpointPolicy
from .replay import _annotations


_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
_UI = Path(__file__).with_name("web_ui")
_GAME_ROUTE = re.compile(r"/api/games/([0-9a-f]{32})(?:/(move|advance|analysis|quiet-urgency))?")
_SCENARIO_ID = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_SCENARIO_ROUTE = re.compile(rf"/api/scenarios/({_SCENARIO_ID})(/analysis)?")
_BOARD_FIELDS = ("coordinates", "terrain", "road_edges", "rail_edges")
_MAX_SESSIONS = 64
_MAX_BODY = 4096
_TOP_MOVES = 10
_QUIET_LIMIT = 70  # four-dark-v1


class RequestError(Exception):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.status = status


def _read_quiet_urgency_alpha(data):
    alpha = data.get("quiet_urgency_alpha")
    if type(alpha) not in (int, float) or not 1 <= alpha <= 5:
        raise RequestError("静默和棋观测指数 α 必须在 1 到 5 之间。")
    return float(alpha)


def _observed_quiet(quiet, alpha):
    if alpha == 1:
        return float(quiet)
    return _QUIET_LIMIT * (1.0 - (1.0 - quiet / _QUIET_LIMIT) ** alpha)


def _softmax(logits, temperature=1.0):
    logits = np.asarray(logits, dtype=np.float64)
    with np.errstate(over="ignore"):
        weights = np.exp((logits - logits.max()) / temperature)
    return weights / weights.sum()


@dataclass(frozen=True)
class Decision:
    actions: np.ndarray
    probabilities: np.ndarray
    order: np.ndarray
    value: list | None
    expected_value: float | None


@dataclass(frozen=True)
class Scenario:
    metadata: dict
    layouts: list
    first: int
    actions: list

    @classmethod
    def from_record(cls, record):
        if not isinstance(record, dict) or record.get("ruleset", RULESET) != RULESET:
            raise ValueError(f"scenario must use the {RULESET} ruleset")
        metadata = record.get("metadata")
        actions = record.get("actions")
        first = record.get("first")
        if not isinstance(metadata, dict) or not isinstance(actions, list) or "layouts" not in record:
            raise ValueError("scenario needs layouts, actions and metadata")
        if type(first) is not int or not 0 <= first < SEATS:
            raise ValueError("scenario first must be a seat ID from 0 to 3")
        scenario_id, title = metadata.get("id"), metadata.get("title")
        if not isinstance(scenario_id, str) or not re.fullmatch(_SCENARIO_ID, scenario_id):
            raise ValueError("scenario metadata.id must be a URL-safe name")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"scenario {scenario_id} needs a title")
        target_ply = metadata.get("target_ply")
        if type(target_ply) is not int or not 0 <= target_ply <= len(actions):
            raise ValueError(f"scenario {scenario_id} target_ply is outside the replay")
        details = {"id": scenario_id, "title": title, "target_ply": target_ply}
        for key in ("description", "category", "review_question", "answer"):
            value = metadata.get(key, "")
            if not isinstance(value, str):
                raise ValueError(f"scenario {scenario_id} metadata.{key} must be text")
            details[key] = value
        details["highlights"] = _annotations(metadata, len(actions))

        scenario = cls(details, record["layouts"], first, actions)
        expected = metadata.get("expected_actions", [])
        for name, moves in (("actions", actions), ("expected_actions", expected)):
            if not isinstance(moves, list) or any(type(action) is not int or not 0 <= action < CELLS ** 2
                                                  for action in moves):
                raise ValueError(f"scenario {scenario_id} {name} must contain absolute move IDs")
        details["expected_actions"] = expected
        game = scenario.game_at(0)
        for ply in range(len(actions) + 1):
            if ply == target_ply and expected:
                legal = set(game.legal_actions())
                if any(action not in legal for action in expected):
                    raise ValueError(f"scenario {scenario_id} has an illegal expected action at ply {ply}")
            if ply < len(actions):
                try:
                    game.step(actions[ply])
                except (TypeError, ValueError, OverflowError) as error:
                    raise ValueError(f"scenario {scenario_id} cannot replay ply {ply + 1}: {error}") from error
        return scenario

    def game_at(self, ply):
        return judge.replay(layouts=self.layouts, first=self.first, actions=self.actions[:ply])


def load_scenarios(paths):
    scenarios = []
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            records = data if isinstance(data, list) else [data]
            scenarios.extend(Scenario.from_record(record) for record in records)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error
    return scenarios


@dataclass
class Session:
    id: str
    game: Game
    mode: str
    seat: int
    teams: tuple[str, str]
    temperature: float
    rng: np.random.Generator
    quiet_urgency_alpha: float = 1.0
    decision: Decision | None = None

    def human_turn(self):
        return self.mode == "human" and self.game.turn == self.seat and not self.game.done

    def state(self):
        watch = self.mode == "watch"
        view = judge.observe_for(self.game, 0 if watch else self.seat,
                                 history_limit=min(1, self.game.ply))
        cells = view["cells"]
        empty_support = [0] * CELLS
        support = None if watch else view.get("piece_support")
        status = view["global"]
        quiet = int(status[3])
        state = {
            "id": self.id, "mode": self.mode, "seat": self.seat,
            "turn": self.game.turn, "ply": self.game.ply, "done": self.game.done,
            "winner": self.game.winner, "quiet": quiet, "first": int(status[11]),
            "quiet_urgency": self.quiet_urgency_alpha > 1,
            "quiet_urgency_alpha": self.quiet_urgency_alpha,
            "quiet_observed": _observed_quiet(quiet, self.quiet_urgency_alpha),
            "alive": status[6:10].astype(bool).tolist(),
            "support": support.tolist() if support is not None else empty_support,
            "legal": self.game.legal_actions().tolist() if self.human_turn() else [],
            "history": view["history"].tolist(),
            "north_south": self.teams[0], "east_west": self.teams[1],
        }
        if watch:
            perspectives = []
            for seat in range(SEATS):
                seat_view = view if seat == 0 else judge.observe_for(self.game, seat, history_limit=0)
                seat_support = seat_view.get("piece_support")
                perspectives.append({
                    "kinds": seat_view["cells"][:, 2].tolist(),
                    "support": seat_support.tolist() if seat_support is not None else empty_support,
                })
            state["perspectives"] = perspectives
            cells[:, 2] = -1
        state["cells"] = cells.tolist()
        return state

    def step(self, action, *, canonical=False):
        self.game.step(action, canonical=canonical)
        self.decision = None

    def predict(self, policy):
        if self.decision is not None:
            return self.decision
        actions = self.game.legal_actions(canonical=True)
        value = expected_value = None
        if policy is None:
            logits = np.zeros(len(actions))
        else:
            view = self.game.observe(history_limit=policy.history_length, canonical=True)
            if self.quiet_urgency_alpha != 1:
                phase = view["global"].astype(np.float32)
                phase[3] = _observed_quiet(int(phase[3]), self.quiet_urgency_alpha)
                view["global"] = phase
            _, logits, outcome = policy.predict(view, actions, np.array([0, len(actions)]))
            logits = logits[0, :len(actions)]
            if outcome.ndim == 2:
                value = _softmax(outcome[0])[::-1].tolist()
                expected_value = value[0] - value[2]
            else:
                expected_value = float(outcome[0])
        # For a greedy policy, show the model distribution at T=1 alongside its top move.
        probabilities = _softmax(logits, self.temperature or 1.0)
        order = np.argsort(-logits, kind="stable")
        self.decision = Decision(actions, probabilities, order, value, expected_value)
        return self.decision

    def analysis(self, policy, *, recorded_action=None, expected_actions=()):
        decision = self.predict(policy)
        game = self.game
        result = {
            "ply": game.ply, "seat": game.turn, "quiet_urgency_alpha": self.quiet_urgency_alpha,
            "value": decision.value,
            "expected_value": decision.expected_value,
            "moves": [
                {"action": transform_action(int(decision.actions[index]), game.turn),
                 "probability": float(decision.probabilities[index])}
                for index in decision.order[:_TOP_MOVES]
            ],
        }
        def action_details(action):
            canonical = transform_action(action, -game.turn)
            index = int(np.flatnonzero(decision.actions == canonical)[0])
            return {
                "action": action,
                "probability": float(decision.probabilities[index]),
                "rank": int(np.flatnonzero(decision.order == index)[0]) + 1,
            }

        if recorded_action is not None:
            result["recorded_move"] = action_details(recorded_action)
        if expected_actions:
            result["expected_moves"] = [action_details(action) for action in expected_actions]
        return result


class Workbench:
    def __init__(self, models, setup=None, layout_label="随机合法布阵", scenarios=()):
        self.policies = {model_id: policy for model_id, _, policy in models}
        self.setup = setup
        self.sessions = {}
        self.lock = Lock()
        self.scenarios = {}
        for scenario in scenarios:
            scenario_id = scenario.metadata["id"]
            if scenario_id in self.scenarios:
                raise ValueError(f"duplicate scenario id: {scenario_id}")
            self.scenarios[scenario_id] = scenario
        topology = board()
        self.config = {
            "board": {key: topology[key].tolist() for key in _BOARD_FIELDS},
            "models": [{"id": model_id, "label": label} for model_id, label, _ in models],
            "layouts": layout_label,
            "scenarios": [{key: item.metadata[key] for key in ("id", "title", "category", "target_ply")}
                          for item in self.scenarios.values()],
        }

    def scenario(self, scenario_id):
        scenario = self.scenarios.get(scenario_id)
        if scenario is None:
            raise RequestError("找不到这份局面棋谱。", HTTPStatus.NOT_FOUND)
        return scenario

    def scenario_frames(self, scenario_id):
        scenario = self.scenario(scenario_id)
        session = Session(scenario_id, scenario.game_at(0), "watch", 0, ("", ""), 1.0,
                          np.random.default_rng())
        frames = [session.state()]
        for action in scenario.actions:
            session.step(action)
            frames.append(session.state())
        return {"metadata": scenario.metadata, "frames": frames}

    def scenario_analysis(self, scenario_id, data):
        scenario = self.scenario(scenario_id)
        ply, model = data.get("ply"), data.get("model")
        if type(ply) is not int or not 0 <= ply <= len(scenario.actions):
            raise RequestError("步数超出棋谱范围。")
        if not isinstance(model, str) or model not in self.policies:
            raise RequestError("请从模型列表中选择分析策略。")
        alpha = _read_quiet_urgency_alpha(data) if "quiet_urgency_alpha" in data else 1.0
        game = scenario.game_at(ply)
        if game.done:
            raise RequestError("本局已结束。", HTTPStatus.CONFLICT)
        session = Session(scenario_id, game, "watch", 0, (model, model), 1.0,
                          np.random.default_rng(), quiet_urgency_alpha=alpha)
        recorded = scenario.actions[ply] if ply < len(scenario.actions) else None
        expected = scenario.metadata["expected_actions"] if ply == scenario.metadata["target_ply"] else ()
        return session.analysis(self.policies[model], recorded_action=recorded, expected_actions=expected)

    def create(self, data):
        mode, seat = data.get("mode"), data.get("seat")
        if mode not in ("human", "watch"):
            raise RequestError("请选择人机对弈或观战模式。")
        if type(seat) is not int or not 0 <= seat < SEATS:
            raise RequestError("席位必须在 0 到 3 之间。")
        teams = (data.get("north_south"), data.get("east_west"))
        if any(not isinstance(name, str) or name not in self.policies for name in teams):
            raise RequestError("请从模型列表中选择双方策略。")
        temperature = data.get("temperature", 1.0)
        if type(temperature) not in (int, float) or not 0 <= temperature <= float_info.max:
            raise RequestError("采样温度必须是有限的非负数。")
        if "quiet_urgency_alpha" in data:
            alpha = _read_quiet_urgency_alpha(data)
        else:
            quiet_urgency = data.get("quiet_urgency", False)
            if type(quiet_urgency) is not bool:
                raise RequestError("和棋紧迫感必须是布尔值。")
            alpha = 2.0 if quiet_urgency else 1.0
        rng = np.random.default_rng()
        first = int(rng.integers(SEATS))
        if self.setup is None:
            game = Game(int(rng.integers(2**63)), first=first)
        else:
            game = judge.game_from_layouts(self.setup.sample(rng, SEATS), first=first)
        session = Session(token_hex(16), game, mode, seat, teams, float(temperature), rng,
                          quiet_urgency_alpha=alpha)
        if len(self.sessions) == _MAX_SESSIONS:
            del self.sessions[next(iter(self.sessions))]
        self.sessions[session.id] = session
        return session.state()

    def get(self, game_id):
        session = self.sessions.get(game_id)
        if session is None:
            raise RequestError("找不到这盘棋，请开始新对局。", HTTPStatus.NOT_FOUND)
        return session

    def update(self, game_id, operation, data):
        session = self.get(game_id)
        game = session.game
        ply = data.get("ply")
        if type(ply) is not int:
            raise RequestError("步数必须是整数。")
        if ply != game.ply:
            raise RequestError("局面已经更新，请刷新后重试。", HTTPStatus.CONFLICT)
        if game.done:
            raise RequestError("本局已结束。", HTTPStatus.CONFLICT)
        if operation == "quiet-urgency":
            alpha = _read_quiet_urgency_alpha(data)
            if alpha != session.quiet_urgency_alpha:
                session.quiet_urgency_alpha = alpha
                session.decision = None
            return session.state()
        human_turn = session.human_turn()
        if operation == "move":
            if not human_turn:
                raise RequestError("当前轮到 AI 行棋。", HTTPStatus.CONFLICT)
            action = data.get("action")
            if type(action) is not int or not 0 <= action < CELLS ** 2:
                raise RequestError("走法编号无效。")
            try:
                session.step(action)
            except ValueError as error:
                raise RequestError("当前局面不能这样走。") from error
            return session.state()
        if operation == "advance" and human_turn:
            raise RequestError("当前轮到你行棋。", HTTPStatus.CONFLICT)
        if operation == "analysis" and session.mode == "human" and not human_turn:
            raise RequestError("仅在自己的回合显示分析。", HTTPStatus.FORBIDDEN)

        policy = self.policies[session.teams[game.turn % 2]]
        if operation == "advance":
            decision = session.predict(policy)
            index = (session.rng.choice(len(decision.actions), p=decision.probabilities)
                     if session.temperature > 0 or policy is None else decision.order[0])
            session.step(int(decision.actions[index]), canonical=True)
            return session.state()
        return session.analysis(policy)


class Handler(BaseHTTPRequestHandler):
    def send_payload(self, payload, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def send_json(self, data, status=HTTPStatus.OK):
        payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        self.send_payload(payload.encode("utf-8"), "application/json; charset=utf-8", status)

    def verify_origin(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            raise RequestError("请从服务器显示的本机地址打开。", HTTPStatus.FORBIDDEN)
        origin = self.headers.get("Origin")
        if origin is not None and origin != f"http://{host}":
            raise RequestError("请求来源与工作台地址不同。", HTTPStatus.FORBIDDEN)

    def read_json(self):
        if self.headers.get_content_type() != "application/json":
            raise RequestError("请求必须使用 JSON。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,5}", length) or not 0 < int(length) <= _MAX_BODY:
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
            path = self.path.partition("?")[0]
            match = _GAME_ROUTE.fullmatch(path)
            scenario = _SCENARIO_ROUTE.fullmatch(path)
            if path != "/api/games" and not (match and match[2] or scenario and scenario[2]):
                raise RequestError("找不到操作。", HTTPStatus.NOT_FOUND)
            data = self.read_json()
            app = self.server.app
            with app.lock:
                if scenario:
                    result = app.scenario_analysis(scenario[1], data)
                elif match:
                    result = app.update(match[1], match[2], data)
                else:
                    result = app.create(data)
            self.send_json(result)
        except RequestError as error:
            self.send_json({"error": str(error)}, error.status)
        except (RuntimeError, ValueError) as error:
            self.log_error("Workbench operation failed: %s", error)
            self.send_json({"error": "策略运行失败，请查看服务日志。"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=[], metavar="LABEL=PATH",
                        help="checkpoint to offer in the workbench (repeatable)")
    parser.add_argument("--layouts", type=Path, help="human layout pool or deployment checkpoint")
    parser.add_argument("--scenario", type=Path, action="append", default=[],
                        help="judge replay with scenario metadata, or a JSON list of such replays (repeatable)")
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                        help="CPU inference threads")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.port <= 65535:
        parser.error("threads must be positive and port must be between 0 and 65535")

    models = []
    labels = {"随机策略"}
    try:
        if args.model or (args.layouts and args.layouts.suffix.lower() != ".json"):
            import torch

            torch.set_num_threads(args.threads)
        for index, item in enumerate(args.model, 1):
            label, _, path = item.partition("=")
            label = label.strip()
            if not label or not path or label in labels:
                parser.error("each --model needs a distinct label and checkpoint path (LABEL=PATH)")
            labels.add(label)
            models.append((f"model-{index}", label, CheckpointPolicy(Path(path), args.device)))
        models.append(("random", "随机策略", None))
        if any(policy is not None and policy.requires_piece_support for _, _, policy in models):
            if "piece_support" not in Game().observe(history_limit=0):
                parser.error("Ataraxos inference requires the rebuilt Junqi engine with piece_support")
        setup, label = None, "随机合法布阵"
        if args.layouts:
            from .human_layouts import HumanLayoutPolicy
            from .setup_policy import load_setup_policy

            setup = load_setup_policy(args.layouts, args.device)
            label = "人类阵型池" if isinstance(setup, HumanLayoutPolicy) else "预设布阵策略"
        app = Workbench(models, setup, label, load_scenarios(args.scenario))
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.app = app
            print(f"Junqi workbench at http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
