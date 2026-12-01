"""Local manual adapter for playing two-player dark Junqi in a third-party app.

The adapter never drives the external app.  It keeps a private shadow position,
accepts the human's move/result annotations, and exposes the trained policy's
top legal suggestions.  The browser UI is served by this file and can be
opened with ``tools/open_human_adapter.cmd``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from junqi.two_dark import BLACK, CELLS, RED, Environment

ROOT = Path(__file__).resolve().parents[1]

PIECE_NAMES = {
    1: "雷",
    2: "炸",
    3: "旗",
    10: "工",
    20: "排",
    30: "连",
    40: "营",
    50: "团",
    60: "旅",
    70: "师",
    80: "军",
    90: "司",
}
PIECE_TO_KIND = {
    10: 0,
    20: 1,
    30: 2,
    40: 3,
    50: 4,
    60: 5,
    70: 6,
    80: 7,
    90: 8,
    1: 9,
    2: 10,
    3: 11,
}
KIND_TO_PIECE = {value: key for key, value in PIECE_TO_KIND.items()}
ALL_SUPPORT = (1 << 12) - 1
RESULT_NAMES = {0: "移动", 1: "攻击方胜", 2: "防守方胜", 3: "同归于尽"}

# This is the authoritative two-dark board geometry mirrored from the native
# ruleset.  A model cell is rotated by 59-position reflection for the black
# viewer, exactly as the CUDA rollout does.
TERRAIN_NAMES = {0: "路", 1: "铁", 2: "营", 3: "本"}


def terrain_at(position: int) -> int:
    row, col = divmod(position, 5)
    if (row in (0, 11)) and col in (1, 3):
        return 3
    if row in (1, 5, 6, 10):
        return 1
    if row in (2, 4, 7, 9) and col in (0, 4):
        return 1
    if row in (2, 4, 7, 9) and col in (1, 3):
        return 2
    if row in (3, 8) and col in (0, 4):
        return 1
    if row in (3, 8) and col == 2:
        return 2
    return 0


def side_index(side: int) -> int:
    return 0 if side == RED else 1


def setup_positions(side: int) -> list[int]:
    start = 0 if side == RED else 6
    return [row * 5 + col for row in range(start, start + 6) for col in range(5)]


def parse_setup(value: Any, side: int) -> list[int]:
    """Parse either 25 non-camp values or all 30 deployment slots."""
    if value is None:
        raise ValueError("布阵不能为空")
    if isinstance(value, str):
        tokens = value.replace(",", " ").split()
    else:
        tokens = list(value)
    values = []
    for token in tokens:
        if isinstance(token, str) and token.strip() in {"?", "暗"}:
            raise ValueError("布阵中不能使用未知棋子")
        try:
            number = int(token)
        except (TypeError, ValueError) as error:
            raise ValueError(f"无法解析棋子编码 {token!r}") from error
        if number not in {0, *PIECE_NAMES}:
            raise ValueError(f"未知棋子编码 {number}")
        values.append(number)
    if len(values) == 25:
        red_standard = []
        cursor = 0
        for position in setup_positions(RED):
            if terrain_at(position) != 2:
                red_standard.append(values[cursor])
                cursor += 1
            else:
                red_standard.append(0)
        return side_setup_from_canonical(red_standard, side)
    if len(values) == 30:
        return side_setup_from_canonical(values, side)
    raise ValueError("布阵需要 25 个棋子编码，或按六行输入 30 个槽位")


def setup_text(values: list[int]) -> str:
    return " ".join(str(value) for value in values)


def canonical_setup(values: list[int], side: int) -> list[int]:
    """Return a setup in the red-side standard orientation."""
    return list(values) if side == RED else list(reversed(values))


def side_setup_from_canonical(values: list[int], side: int) -> list[int]:
    """Map a red-standard setup into native slots for the selected side."""
    return list(values) if side == RED else list(reversed(values))


def default_setups(seed: int) -> tuple[list[int], list[int]]:
    environment = Environment()
    environment.seed(int(seed))
    return list(environment.generate_red_setup()), list(environment.generate_black_setup())


class Policy:
    """Lazy CPU policy loader so the board remains usable without a checkpoint."""

    def __init__(self, checkpoint: Path | None):
        self.checkpoint = checkpoint
        self.model = None
        self.config: dict[str, Any] | None = None
        self.error: str | None = None
        self.lock = threading.Lock()

    def load(self):
        if self.model is not None or self.error is not None:
            return
        with self.lock:
            if self.model is not None or self.error is not None:
                return
            if self.checkpoint is None or not self.checkpoint.exists():
                self.error = "没有找到模型权重。仍可使用手动记录功能。"
                return
            try:
                import torch

                from junqi.two_dark_networks import AtaraxosTwoMoveNet

                checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
                config = checkpoint["config"]
                model = AtaraxosTwoMoveNet(
                    width=int(config["width"]),
                    history_length=int(config["history_limit"]),
                    depth=int(config["depth"]),
                    heads=int(config["heads"]),
                )
                model.load_state_dict(checkpoint["model"])
                self.model = model.float().eval()
                self.config = {
                    "update": int(checkpoint.get("update", -1)),
                    "env_steps_total": int(checkpoint.get("env_steps_total", 0)),
                    "history_limit": int(config["history_limit"]),
                }
            except Exception as error:  # keep the manual board available
                self.error = f"模型加载失败：{error}"


class ManualGame:
    def __init__(self, policy: Policy, session_dir: Path):
        self.policy = policy
        self.session_dir = session_dir
        self.lock = threading.RLock()
        self.seed = 20261122
        self.my_side = RED
        self.first_side = RED
        self.environment = Environment()
        self.board: list[int] = [0] * CELLS
        self.moved: list[bool] = [False] * CELLS
        self.known_engineer: list[bool] = [False] * CELLS
        self.revealed_flags: list[int | None] = [None, None]
        self.current_player = RED
        self.done = False
        self.winner: int | None = None
        self.quiet_plies = 0
        self.history: list[dict[str, Any]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.red_setup: list[int] = []
        self.black_setup: list[int] = []
        self.reset()

    def reset(
        self,
        *,
        seed: int | None = None,
        my_side: int | None = None,
        red_setup: Any = None,
        black_setup: Any = None,
    ):
        with self.lock:
            if seed is not None:
                self.seed = int(seed)
            if my_side in (RED, BLACK):
                self.my_side = int(my_side)
            generated_red, generated_black = default_setups(self.seed)
            self.red_setup = parse_setup(red_setup, RED) if red_setup is not None else generated_red
            self.black_setup = parse_setup(black_setup, BLACK) if black_setup is not None else generated_black
            self.environment = Environment()
            self.environment.seed(self.seed)
            self.environment.reset(self.red_setup, self.black_setup)
            self.board = list(self.environment.perfect_state())
            self.moved = [False] * CELLS
            self.known_engineer = [False] * CELLS
            self.revealed_flags = [None, None]
            self.current_player = RED
            self.done = False
            self.winner = None
            self.quiet_plies = 0
            self.history = []
            self.snapshots = []
            self._save_session()

    def set_side(self, side: int) -> dict[str, Any]:
        """Change the display/player perspective without changing the board."""
        with self.lock:
            side = int(side)
            if side not in (RED, BLACK):
                raise ValueError("我方必须是红方或黑方")
            self.my_side = side
            self._save_session()
            return self.state()

    def _snapshot(self) -> dict[str, Any]:
        return {
            "board": self.board[:],
            "moved": self.moved[:],
            "known_engineer": self.known_engineer[:],
            "revealed_flags": self.revealed_flags[:],
            "current_player": self.current_player,
            "done": self.done,
            "winner": self.winner,
            "quiet_plies": self.quiet_plies,
            "history": copy.deepcopy(self.history),
        }

    def _restore(self, snapshot: dict[str, Any]):
        self.board = list(snapshot["board"])
        self.moved = list(snapshot["moved"])
        self.known_engineer = list(snapshot["known_engineer"])
        self.revealed_flags = list(snapshot["revealed_flags"])
        self.current_player = int(snapshot["current_player"])
        self.done = bool(snapshot["done"])
        self.winner = snapshot["winner"]
        self.quiet_plies = int(snapshot["quiet_plies"])
        self.history = copy.deepcopy(snapshot["history"])
        self._sync_engine()

    def _sync_engine(self):
        if self.done:
            return
        self.environment.load_board_state(self.board, self.current_player)

    def _public_value(self, position: int) -> dict[str, Any]:
        value = self.board[position]
        owner = 0 if value > 0 else 1 if value < 0 else None
        piece_type = abs(value) if value else 0
        public_type = piece_type if owner is not None and owner == side_index(self.my_side) else None
        if owner is not None and self.revealed_flags[owner] == position:
            public_type = 3
        elif owner is not None and self.known_engineer[position]:
            public_type = 10
        return {
            "position": position,
            "row": position // 5,
            "col": position % 5,
            "terrain": terrain_at(position),
            "terrain_name": TERRAIN_NAMES.get(terrain_at(position), "路"),
            "owner": owner,
            "owner_name": "红" if owner == 0 else "黑" if owner == 1 else "",
            "type": public_type,
            "label": PIECE_NAMES.get(public_type, "暗" if owner is not None else ""),
            "hidden": owner is not None and public_type is None,
            "moved": bool(self.moved[position]) if owner is not None else False,
        }

    def _legal_actions(self) -> list[int]:
        if self.done:
            return []
        self._sync_engine()
        return [int(action) for action in self.environment.legal_actions(self.current_player)]

    def _check_move(self, source: int, destination: int):
        """Check a move, allowing hidden opponent pieces to use their real type.

        The native referee cannot know an opponent's hidden type.  For a move
        entered from the third-party app, try the legal mobile piece classes
        when the current source is an enemy shadow.  Own moves always use the
        exact native check.
        """
        direct = self.environment.check_move(source, destination)
        if bool(direct["legal"]):
            return direct
        value = int(self.board[source])
        owner_index = 0 if value > 0 else 1 if value < 0 else None
        if owner_index is None or owner_index == side_index(self.my_side):
            return direct
        original = value
        sign = 1 if value > 0 else -1
        for piece_type in (10, 20, 30, 40, 50, 60, 70, 80, 90, 2):
            self.board[source] = sign * piece_type
            try:
                self._sync_engine()
                candidate = self.environment.check_move(source, destination)
                if bool(candidate["legal"]):
                    self.board[source] = original
                    self._sync_engine()
                    return candidate
            finally:
                self.board[source] = original
                self._sync_engine()
        return direct

    def _event_history(self, viewer: int) -> np.ndarray:
        limit = int(self.policy.config["history_limit"]) if self.policy.config else 32
        rows = np.full((limit, 10), -1, dtype=np.int16)
        recent = self.history[-limit:]
        viewer_index = side_index(viewer)
        start = limit - len(recent)
        for offset, event in enumerate(recent):
            row = rows[start + offset]
            actor_index = side_index(int(event["actor"]))
            row[0] = (actor_index - viewer_index) % 2
            row[1] = self._relative_cell(int(event["from"]), viewer)
            row[2] = self._relative_cell(int(event["to"]), viewer)
            row[3] = int(event["result"])
            row[8] = 0
            for owner_index, position in enumerate(event.get("revealed_flags", [-1, -1])):
                if position is not None and int(position) >= 0:
                    row[4 + ((owner_index - viewer_index) % 2)] = self._relative_cell(int(position), viewer)
            eliminated = int(event.get("eliminated", 0))
            for owner_index in range(2):
                if eliminated & (1 << owner_index):
                    row[8] |= 1 << ((owner_index - viewer_index) % 2)
            winner = event.get("winner")
            row[9] = -1 if winner is None else (side_index(int(winner)) - viewer_index) % 2
        return rows

    @staticmethod
    def _relative_cell(position: int, viewer: int) -> int:
        return position if viewer == RED else CELLS - 1 - position

    def _model_observation(self, viewer: int):
        import torch

        viewer_index = side_index(viewer)
        cells = np.full((CELLS, 8), -1, dtype=np.int16)
        support = np.zeros(CELLS, dtype=np.int32)
        for relative in range(CELLS):
            absolute = relative if viewer == RED else CELLS - 1 - relative
            value = self.board[absolute]
            owner = 0 if value > 0 else 1 if value < 0 else None
            cells[relative, 0] = terrain_at(absolute)
            cells[relative, 1] = -1 if owner is None else (owner - viewer_index) % 2
            if owner is not None:
                kind = PIECE_TO_KIND[abs(value)]
                cells[relative, 2] = kind if owner == viewer_index else -1
                if self.revealed_flags[owner] == absolute:
                    cells[relative, 3] = 11
                    support[relative] = 1 << 11
                elif self.known_engineer[absolute]:
                    cells[relative, 3] = 0
                    support[relative] = 1
                elif owner == viewer_index:
                    support[relative] = 1 << kind
                else:
                    support[relative] = ALL_SUPPORT
                cells[relative, 4] = int(self.moved[absolute])
                cells[relative, 5] = int(self.known_engineer[absolute])
            else:
                cells[relative, 2:6] = -1
                support[relative] = 0
            cells[relative, 6:8] = 0
        alive = [any(value > 0 for value in self.board), any(value < 0 for value in self.board)]
        winner = -1 if self.winner is None else (side_index(self.winner) - viewer_index) % 2
        global_state = np.array(
            [
                0,
                0,
                len(self.history),
                self.quiet_plies,
                int(self.done),
                winner,
                int(alive[viewer_index]),
                int(alive[(viewer_index + 1) % 2]),
                0,
                0,
                len(self.history),
                (side_index(self.first_side) - viewer_index) % 2,
            ],
            dtype=np.int32,
        )
        return {
            "cells": torch.from_numpy(cells[None]),
            "history": torch.from_numpy(self._event_history(viewer)[None]),
            "global": torch.from_numpy(global_state[None]),
            "piece_support": torch.from_numpy(support[None]),
        }

    def suggest(self, count: int = 8) -> dict[str, Any]:
        with self.lock:
            if self.current_player != self.my_side:
                return {"available": False, "reason": "当前是对手行动，请先在第三方 App 中记录对手走法。"}
            legal = self._legal_actions()
            if not legal:
                return {"available": False, "reason": "当前没有合法动作"}
            self.policy.load()
            if self.policy.model is None:
                return {"available": False, "reason": self.policy.error or "模型不可用"}
            import torch

            viewer = self.current_player
            relative_legal = [
                self._relative_cell(action // CELLS, viewer) * CELLS
                + self._relative_cell(action % CELLS, viewer)
                for action in legal
            ]
            legal_tensor = torch.full((1, len(relative_legal)), -1, dtype=torch.int64)
            legal_tensor[0, :] = torch.as_tensor(relative_legal, dtype=torch.int64)
            with torch.inference_mode():
                logits, outcome_logits = self.policy.model(
                    self._model_observation(viewer), legal_tensor, return_outcome_logits=True
                )
                probabilities = logits.softmax(-1)[0]
                outcome = outcome_logits.softmax(-1)[0]
            order = torch.argsort(probabilities, descending=True)[: max(1, int(count))].tolist()
            suggestions = []
            for index in order:
                action = legal[int(index)]
                source, destination = divmod(action, CELLS)
                suggestions.append(
                    {
                        "from": source,
                        "to": destination,
                        "probability": float(probabilities[int(index)]),
                        "move": self._move_text(source, destination),
                    }
                )
            return {
                "available": True,
                "model": self.policy.config,
                "current_player": self.current_player,
                "value": {
                    "loss": float(outcome[0]),
                    "draw": float(outcome[1]),
                    "win": float(outcome[2]),
                    "score": float(outcome[2] - outcome[0]),
                },
                "suggestions": suggestions,
            }

    @staticmethod
    def _move_text(source: int, destination: int) -> str:
        sr, sc = divmod(source, 5)
        dr, dc = divmod(destination, 5)
        return f"{sr + 1},{sc + 1} → {dr + 1},{dc + 1}"

    def commit(
        self,
        source: int,
        destination: int,
        result: int,
        reveal_type: int | None = None,
        engineer_revealed: bool = False,
        attacker_marshal: bool = False,
        defender_marshal: bool = False,
        flag_positions: dict[str, Any] | None = None,
        terminal: bool = False,
        winner: int | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if self.done:
                raise ValueError("对局已经结束")
            source = int(source)
            destination = int(destination)
            result = int(result)
            if source < 0 or destination < 0 or source >= CELLS or destination >= CELLS:
                raise ValueError("格子编号越界")
            if result not in RESULT_NAMES:
                raise ValueError("战斗结果必须是 0、1、2、3")
            self._sync_engine()
            legality = self._check_move(source, destination)
            if not bool(legality["legal"]):
                raise ValueError(f"非法动作：{legality['code']}")
            actor = self.current_player
            actor_index = side_index(actor)
            defender_index = 1 - actor_index
            source_value = int(self.board[source])
            target_value = int(self.board[destination])
            source_known_engineer = bool(self.known_engineer[source])
            viewer_index = side_index(self.my_side)
            attacker_is_marshal = (
                (abs(source_value) == 90 and actor_index == viewer_index)
                or bool(attacker_marshal)
            )
            defender_is_marshal = target_value != 0 and (
                (abs(target_value) == 90 and defender_index == viewer_index)
                or reveal_type == 90
                or bool(defender_marshal)
            )
            selected_flags = self._parse_flag_positions(flag_positions)
            marshal_owners = set()
            if attacker_is_marshal and result in (2, 3):
                marshal_owners.add(actor_index)
            if defender_is_marshal and result in (1, 3):
                marshal_owners.add(defender_index)
            for owner_index in marshal_owners:
                if self.revealed_flags[owner_index] is not None:
                    continue
                if selected_flags[owner_index] is None and owner_index != side_index(self.my_side):
                    side_name = "红方" if owner_index == 0 else "黑方"
                    raise ValueError(f"{side_name}司令阵亡，请选择该方军旗所在的大本营")
            shadow_flag_captured = (
                target_value != 0
                and abs(target_value) == 3
                and (0 if target_value > 0 else 1) == defender_index
                and not terminal
                and reveal_type != 3
            )
            if shadow_flag_captured:
                # The internal type is only a legal shadow.  If the human did
                # not mark a flag capture, preserve one hidden flag elsewhere
                # so the shadow cannot end the game by itself.
                target_value = (1 if defender_index == 0 else -1) * 20
            if target_value == 0 and result != 0:
                raise ValueError("目标为空时只能标记为移动")
            if target_value != 0 and result == 0:
                raise ValueError("目标有棋子时必须标记战斗结果")
            if reveal_type is not None and int(reveal_type) not in PIECE_NAMES:
                raise ValueError("揭示棋子编码无效")
            revealed_flags: list[int | None] = [-1, -1]
            self.snapshots.append(self._snapshot())
            if shadow_flag_captured:
                self.board[destination] = target_value
            if attacker_is_marshal and result in (2, 3):
                flag_position = self._reveal_flag(actor_index, selected_flags[actor_index])
                if flag_position is not None:
                    revealed_flags[actor_index] = flag_position
            if defender_is_marshal and result in (1, 3):
                flag_position = self._reveal_flag(defender_index, selected_flags[defender_index])
                if flag_position is not None:
                    revealed_flags[defender_index] = flag_position
            self.board[source] = 0
            self.moved[source] = False
            self.known_engineer[source] = False
            eliminated = 0
            if result in (0, 1):
                self.board[destination] = source_value
                self.moved[destination] = True
                self.known_engineer[destination] = bool(
                    source_known_engineer or engineer_revealed
                )
            elif result == 2:
                # The defender stayed in place, so its prior moved bit remains.
                pass
            else:
                self.board[destination] = 0
                self.moved[destination] = False
                self.known_engineer[destination] = False
            if result in (2, 3) and reveal_type is not None and self.board[destination] != 0:
                self.board[destination] = (1 if defender_index == 0 else -1) * int(reveal_type)
                self.known_engineer[destination] = int(reveal_type) == 10
                self.revealed_flags[defender_index] = (
                    destination if int(reveal_type) == 3 else self.revealed_flags[defender_index]
                )
                if int(reveal_type) == 3:
                    revealed_flags[defender_index] = destination
            if result == 1 and reveal_type == 3:
                revealed_flags[defender_index] = destination
                self.revealed_flags[defender_index] = destination
            if shadow_flag_captured:
                flag_value = 1 if defender_index == 0 else -1
                if not any(value == flag_value * 3 for value in self.board):
                    headquarters = [1, 3] if defender_index == 0 else [56, 58]
                    replacement = next((position for position in headquarters if position != destination), headquarters[0])
                    self.board[replacement] = flag_value * 3
            if terminal:
                self.done = True
                self.winner = int(winner) if winner in (RED, BLACK) else actor
                eliminated |= 1 << defender_index if self.winner == actor else 1 << actor_index
            self.quiet_plies = self.quiet_plies + 1 if result == 0 else 0
            event = {
                "ply": len(self.history) + 1,
                "from": source,
                "to": destination,
                "actor": actor,
                "result": result,
                "result_name": RESULT_NAMES[result],
                "revealed_flags": revealed_flags,
                "eliminated": eliminated,
                "winner": self.winner,
            }
            self.history.append(event)
            if not self.done:
                self.current_player = -actor
                try:
                    self._sync_engine()
                except Exception:
                    snapshot = self.snapshots.pop()
                    self._restore(snapshot)
                    raise
                if self.environment.game_over:
                    self.done = True
                    native_winner = int(self.environment.winner)
                    self.winner = native_winner if native_winner in (RED, BLACK) else None
            self._save_session()
            return self.state()

    @staticmethod
    def _parse_flag_positions(flag_positions: dict[str, Any] | None) -> list[int | None]:
        values = [None, None]
        if not flag_positions:
            return values
        for owner_index, key, allowed in (
            (0, "red", {1, 3}),
            (1, "black", {56, 58}),
        ):
            value = flag_positions.get(key)
            if value in (None, "", 0):
                continue
            position = int(value)
            if position not in allowed:
                raise ValueError("军旗位置必须选择对应方的大本营")
            values[owner_index] = position
        return values

    def _reveal_flag(self, owner_index: int, selected_position: int | None = None) -> int | None:
        flag_value = 3 if owner_index == 0 else -3
        existing = next((position for position, value in enumerate(self.board) if value == flag_value), None)
        if existing is None:
            return None
        if selected_position is not None and selected_position != existing:
            target_value = self.board[selected_position]
            self.board[existing] = target_value
            self.board[selected_position] = flag_value
            existing = selected_position
        self.revealed_flags[owner_index] = existing
        return existing

    def undo(self) -> dict[str, Any]:
        with self.lock:
            if not self.snapshots:
                raise ValueError("没有可撤销的动作")
            self._restore(self.snapshots.pop())
            self._save_session()
            return self.state()

    def swap_setup(self, source: int, destination: int) -> dict[str, Any]:
        """Swap two pieces in the selected side's initial deployment."""
        with self.lock:
            if self.history or self.done:
                raise ValueError("布阵只能在开局前编辑")
            source = int(source)
            destination = int(destination)
            if source == destination or not (0 <= source < CELLS and 0 <= destination < CELLS):
                raise ValueError("请选择两个不同的棋子")
            source_value = int(self.board[source])
            destination_value = int(self.board[destination])
            my_owner = side_index(self.my_side)
            if source_value == 0 or destination_value == 0:
                raise ValueError("只能交换两个棋子，行营和空位不能作为交换对象")
            source_owner = 0 if source_value > 0 else 1
            destination_owner = 0 if destination_value > 0 else 1
            if source_owner != my_owner or destination_owner != my_owner:
                raise ValueError("布阵编辑只能交换己方棋子")
            positions = setup_positions(self.my_side)
            try:
                source_slot = positions.index(source)
                destination_slot = positions.index(destination)
            except ValueError as error:
                raise ValueError("所选格子不在己方布阵区") from error
            setup = self.red_setup if self.my_side == RED else self.black_setup
            updated = list(setup)
            updated[source_slot], updated[destination_slot] = updated[destination_slot], updated[source_slot]
            mine_rows = (0, 1) if self.my_side == RED else (10, 11)
            for position, value in ((source, destination_value), (destination, source_value)):
                if abs(int(value)) == 1 and position // 5 not in mine_rows:
                    raise ValueError(
                        f"雷只能布置在己方最后两排，当前目标是第 {position // 5 + 1} 排"
                    )
            if self.my_side == RED:
                self.red_setup = updated
            else:
                self.black_setup = updated
            self.environment.reset(self.red_setup, self.black_setup)
            self.board = list(self.environment.perfect_state())
            self.moved = [False] * CELLS
            self.known_engineer = [False] * CELLS
            self.revealed_flags = [None, None]
            self.current_player = RED
            self.done = False
            self.winner = None
            self.quiet_plies = 0
            self.snapshots = []
            self._save_session()
            return self.state()

    def _save_session(self):
        self.session_dir.mkdir(parents=True, exist_ok=True)
        target = self.session_dir / "current.json"
        temporary = target.with_name(".current.json.tmp")
        temporary.write_text(json.dumps(self.export(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, target)

    def export(self) -> dict[str, Any]:
        public_history = copy.deepcopy(self.history)
        public_board = []
        for position, value in enumerate(self.board):
            item = self._public_value(position)
            item["value"] = value if item["owner"] == side_index(self.my_side) else (1 if value > 0 else -1 if value < 0 else 0)
            public_board.append(item)
        return {
            "format": "deepjunqi-human-session-v1",
            "ruleset": "two-dark-v1",
            "seed": self.seed,
            "my_side": self.my_side,
            "first_side": self.first_side,
            "current_player": self.current_player,
            "done": self.done,
            "winner": self.winner,
            "ply": len(self.history),
            "my_setup": setup_text(canonical_setup(
                self.red_setup if self.my_side == RED else self.black_setup,
                self.my_side,
            )),
            "board": public_board,
            "history": public_history,
            "model": self.policy.config,
        }

    def state(self) -> dict[str, Any]:
        legal = set(self._legal_actions()) if not self.done else set()
        cells = []
        for position in range(CELLS):
            cell = self._public_value(position)
            cell["legal_source"] = any(action // CELLS == position for action in legal)
            cell["legal_dest"] = position in {action % CELLS for action in legal}
            cells.append(cell)
        return {
            "ruleset": "two-dark-v1",
            "seed": self.seed,
            "my_side": self.my_side,
            "current_player": self.current_player,
            "done": self.done,
            "winner": self.winner,
            "ply": len(self.history),
            "quiet_plies": self.quiet_plies,
            "cells": cells,
            "legal_actions": sorted(legal),
            "history": self.history[-32:],
            "my_setup": setup_text(canonical_setup(
                self.red_setup if self.my_side == RED else self.black_setup,
                self.my_side,
            )),
            "red_setup": setup_text(canonical_setup(self.red_setup, RED)),
            "black_setup": setup_text(canonical_setup(self.black_setup, BLACK)),
            "model": self.policy.config,
            "model_error": self.policy.error,
            "setup_editable": not self.history and not self.done,
        }


def choose_checkpoint() -> Path | None:
    candidates = [
        path
        for path in (ROOT / "artifacts").glob("checkpoint-update-*-fp16.pt")
        if path.stat().st_size >= 20_000_000
    ]
    candidates.sort(
        key=lambda path: int(re.search(r"update-(\d+)-fp16", path.name).group(1))
    )
    return candidates[-1] if candidates else None


class Handler(BaseHTTPRequestHandler):
    game: ManualGame
    html: str
    local_hosts: frozenset[str]

    def _is_local(self) -> bool:
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host in self.local_hosts and origin in (None, f"http://{host}"):
            return True
        self._send(403, {"error": "只接受本机页面发出的请求"})
        return False

    def _send(self, status: int, payload: Any, content_type: str = "application/json; charset=utf-8"):
        body = payload if isinstance(payload, bytes) else (
            json.dumps(payload, ensure_ascii=False).encode("utf-8")
            if content_type.startswith("application/json")
            else str(payload).encode("utf-8")
        )
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._is_local():
            return
        if self.path in {"/", "/index.html", "/human_adapter.html"}:
            self._send(200, self.html, "text/html; charset=utf-8")
        elif self.path == "/api/state":
            self._send(200, self.game.state())
        else:
            self._send(404, {"error": "未找到资源"})

    def do_POST(self):
        if not self._is_local():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 64 * 1024:
                self._send(413, {"error": "请求体过大"})
                return
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/new":
                self.game.reset(
                    seed=data.get("seed"),
                    my_side=int(data.get("my_side", RED)),
                    red_setup=data.get("red_setup"),
                    black_setup=data.get("black_setup"),
                )
                self._send(200, self.game.state())
            elif self.path == "/api/set-side":
                self._send(200, self.game.set_side(data["my_side"]))
            elif self.path == "/api/commit":
                result = self.game.commit(
                    data["from"],
                    data["to"],
                    data["result"],
                    data.get("reveal_type"),
                    bool(data.get("engineer_revealed", False)),
                    bool(data.get("attacker_marshal", False)),
                    bool(data.get("defender_marshal", False)),
                    data.get("flag_positions"),
                    bool(data.get("terminal", False)),
                    data.get("winner"),
                )
                self._send(200, result)
            elif self.path == "/api/undo":
                self._send(200, self.game.undo())
            elif self.path == "/api/swap":
                self._send(200, self.game.swap_setup(data["from"], data["to"]))
            elif self.path == "/api/suggest":
                self._send(200, self.game.suggest(data.get("count", 8)))
            elif self.path == "/api/export":
                self._send(200, self.game.export())
            else:
                self._send(404, {"error": "未找到接口"})
        except Exception as error:
            self._send(400, {"error": str(error)})

    def log_message(self, format: str, *args: Any):
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=choose_checkpoint())
    parser.add_argument("--host", choices=("127.0.0.1", "localhost"), default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    policy = Policy(checkpoint)
    policy.load()
    html_path = ROOT / "tools" / "human_adapter.html"
    Handler.html = html_path.read_text(encoding="utf-8")
    Handler.game = ManualGame(policy, ROOT / "artifacts" / "human_sessions")
    server = HTTPServer((args.host, args.port), Handler)
    port = server.server_port
    Handler.local_hosts = frozenset((f"127.0.0.1:{port}", f"localhost:{port}"))
    url = f"http://{args.host}:{port}/"
    print(f"DeepJunqi 人工适配器：{url}")
    print(f"模型权重：{checkpoint or '未找到'}")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
