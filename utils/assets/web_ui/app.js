import {
  el,
  span,
  policyPercent,
  request,
  openLiveGame,
  error,
  moveHistory,
  showValue,
  bindCandidateOverlay,
  bindPieceDrag,
  playerSettings,
  bindModelPicker,
  candidateRow,
  showCandidates,
} from "./workbench.js";

// 浏览器只在开始与结束之间提交走子；暂停看谱不会改变这项状态。
let playing = false;
let started = false;
let analysisEnabled = true;
let turnTimer;

function createBoardCells(count, onSelect) {
  const buttons = Array.from({ length: count }, (_, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "cell";
    button.dataset.position = index;
    button.onclick = () => onSelect(index);
    return button;
  });
  el("cells").replaceChildren(...buttons);
  return buttons;
}

function showMatchStatus(done, seats, names, colors) {
  const status = el("match-status");
  status.style.color = colors[seats[0]] ?? "var(--muted)";
  if (!seats.length) {
    status.textContent = "和棋";
    return;
  }
  const labels = seats.map((seat) => {
    const label = span(names[seat]);
    label.style.color = colors[seat];
    return label;
  });
  const side = seats.length === 2 ? "队" : "方";
  status.replaceChildren(...labels, side + (done ? "胜利" : "行棋"));
}

// 每次落子完成后，由新局面的行棋席决定是否继续自动推进。
function scheduleModelTurn(ready, player, advance) {
  clearTimeout(turnTimer);
  if (playing && ready && player?.human === false) turnTimer = setTimeout(advance, 300);
}

function renderMatchButton(disabled, done = false) {
  const active = playing && !done;
  const locked = (started && !done) || disabled;
  const start = el("start");
  start.textContent = active ? "暂停对局" : "开始对局";
  start.classList.toggle("primary", !active);
  start.disabled = disabled;
  start.hidden = el("setup-mode").value === "scenario";
  const refresh = el("refresh-layout");
  refresh.textContent = started ? "重新对局" : "刷新布局";
  refresh.hidden = start.hidden;
  refresh.disabled = disabled;
  for (const field of document.querySelectorAll(
    "#setup-mode, #players select, #first-seat, #direction, #temperature, #seat, #mySide",
  )) {
    field.disabled = locked;
  }
}

function bindOpeningButton(changeOpening) {
  const button = el("refresh-layout");
  button.onclick = (event) => {
    // 重开后同一按钮会变为刷新，双击的第二下仍属于本次重开。
    if (!button.disabled && event.detail < 2) return changeOpening(!started);
  };
}

function preferredView(players) {
  const seat = players?.findIndex((player) => player.human) ?? -1;
  return seat >= 0 ? String(seat) : "public";
}

function renderAnalysisControls(done) {
  const button = el("toggle-analysis");
  button.setAttribute("aria-expanded", String(analysisEnabled));
  button.classList.toggle("primary", !analysisEnabled);
  button.textContent = analysisEnabled ? "关闭分析" : "显示分析";
  el("analysis-panel").hidden = !analysisEnabled;
  el("move-overlay").closest("label").hidden = el("move-count-option").hidden =
    !analysisEnabled || done;
  if (done) {
    el("value-box").hidden = el("policy").hidden = el("scenario-model-label").hidden = true;
    el("analysis-seat").textContent = "";
    const status = el("analysis-status");
    status.textContent = "已到达终局。";
    status.hidden = false;
  }
}

function bindAnalysisToggle(update) {
  const overlay = el("move-overlay");
  let overlayWhenShown = overlay.checked;
  el("toggle-analysis").onclick = () => {
    analysisEnabled = !analysisEnabled;
    // 关闭分析时连同箭头一起收起；再打开时回到原先的勾选，不必重新勾一遍。
    if (analysisEnabled) overlay.checked = overlayWhenShown;
    else {
      overlayWhenShown = overlay.checked;
      overlay.checked = false;
    }
    update();
  };
}

const names = [
  "工兵",
  "排长",
  "连长",
  "营长",
  "团长",
  "旅长",
  "师长",
  "军长",
  "司令",
  "地雷",
  "炸弹",
  "军旗",
];
const glyphs = ["工", "排", "连", "营", "团", "旅", "师", "军", "司", "雷", "炸", "旗"];
let chosenView;
el("perspective").addEventListener("change", () => {
  chosenView = el("perspective").value;
});

function setDefaultView(value) {
  const select = el("perspective");
  const chosen = [...select.options].find(
    (option) => option.value === chosenView && !option.disabled,
  );
  select.value = chosen ? chosen.value : value;
}

if (document.documentElement.dataset.ruleset === "two-dark") await startTwoDark();
else await startFourDark();

async function startFourDark() {
  const seats = ["橙", "蓝", "绿", "紫"];
  const terrain = ["兵站", "行营", "大本营", "中央铁路"];
  const outcomes = ["移子", "进攻方存活", "防守方存活", "双亡"];
  const teamSeats = [
    [0, 2],
    [3, 1],
  ];
  const teams = teamSeats.map((members) => members.map((seat) => seats[seat]).join(""));
  const defaultSeat = 0;
  const theme = getComputedStyle(document.documentElement);
  const seatColors = seats.map((_, seat) => theme.getPropertyValue("--seat-" + seat).trim());
  const canvas = el("map");
  const context = canvas.getContext("2d");
  const candidateCanvas = el("candidate-map");
  const candidatePen = candidateCanvas.getContext("2d");
  const extent = 18;
  const scale = canvas.width / extent;
  const base = document.createElement("canvas");
  base.width = base.height = canvas.width;

  let config;
  let topology;
  let points = [];
  let boardRotation;
  let buttons = [];
  let frames = [];
  let current = null;
  let review = null;
  let viewedPly = 0;
  let selected = -1;
  let inspected = -1;
  let preview = null;
  let pinned = null;
  let busy = false;
  const showHistory = moveHistory(seek);
  let players;
  const storedFormationKey = "junqi.four-dark.manual-layout.v1";
  let formation = null;
  let formationSource = -1;
  let formationRequest = null;
  let startingGame = false;
  let liveOpening;
  let openingRequest = 0;
  let reportAnchor = -1;
  let reportFlagCells = [];
  const analyses = new Map();
  const pending = new Map();
  let lookingBack = false;
  let seekTimer;
  let observer;

  function coordinates(index) {
    if (index >= 120) {
      const local = index - 120;
      return "中" + (Math.floor(local / 3) + 1) + "·" + ((local % 3) + 1);
    }
    const local = index % 30;
    return seats[Math.floor(index / 30)] + (Math.floor(local / 5) + 1) + "·" + ((local % 5) + 1);
  }

  function unpack(action) {
    return [Math.floor(action / points.length), action % points.length];
  }

  function isPassAction(action) {
    return action === config.pass_action;
  }

  function moveLabel(action, frame) {
    if (isPassAction(action)) {
      return frame.pass_remaining?.[frame.turn] === 1 ? "跳过（退场）" : "跳过";
    }
    const [src, dst] = unpack(action);
    return coordinates(src) + " → " + coordinates(dst);
  }

  function rotationForSeat(seat) {
    // 把指定颜色转到棋盘下方，裁判格点编号保持不变。
    return (2 - seat + seats.length) % seats.length;
  }

  function screenPoint([x, y], rotation) {
    const a = x + 1;
    const b = y + 1;
    if (rotation === 1) return [extent - b, a];
    if (rotation === 2) return [extent - a, extent - b];
    if (rotation === 3) return [b, extent - a];
    return [a, b];
  }

  // 棋盘连通关系来自裁判导出的拓扑；绘图坐标只用于展示。
  function orientBoard() {
    const choice = el("perspective").value;
    const fallback = choice === "actor" ? frames[viewedPly].turn : defaultSeat;
    const rotation = rotationForSeat(/^\d$/.test(choice) ? Number(choice) : fallback);
    if (rotation === boardRotation) return;
    boardRotation = rotation;
    const board = config.board;
    points = board.coordinates.map((point) => screenPoint(point, rotation));
    const seatAt = (side) => (side - rotation + seats.length) % seats.length;
    const map = base.getContext("2d");
    map.setTransform(scale, 0, 0, scale, 0, 0);
    map.fillStyle = "#f4ead6";
    map.fillRect(0, 0, extent, extent);
    map.strokeStyle = "#c6ae85";
    map.lineWidth = 0.022;
    map.strokeRect(0.26, 0.26, 17.48, 17.48);

    const arms = [
      [6.45, 0.45, 5.1, 6.1],
      [11.45, 6.45, 6.1, 5.1],
      [6.45, 11.45, 5.1, 6.1],
      [0.45, 6.45, 6.1, 5.1],
    ];
    arms.forEach(([x, y, w, h], side) => {
      map.beginPath();
      map.roundRect(x, y, w, h, 0.23);
      map.save();
      map.fillStyle = seatColors[seatAt(side)];
      map.globalAlpha = 0.08;
      map.fill();
      map.strokeStyle = seatColors[seatAt(side)];
      map.globalAlpha = 0.4;
      map.stroke();
      map.restore();
    });

    function strokeEdges(edges, color, width, rail) {
      map.beginPath();
      for (const [src, dst] of edges) {
        const a = points[src],
          b = points[dst];
        map.moveTo(...a);
        const bend = rail && railBend(points, src, dst);
        if (bend) {
          map.quadraticCurveTo(...bend, ...b);
        } else {
          map.lineTo(...b);
        }
      }
      map.strokeStyle = color;
      map.lineWidth = width;
      map.stroke();
    }

    strokeEdges(board.road_edges, "#a0957d", 0.033, false);
    strokeEdges(board.rail_edges, "#6d7160", 0.117, true);
    strokeEdges(board.rail_edges, "#ece3cb", 0.047, true);
    points.forEach(([x, y], index) => {
      const kind = board.terrain[index];
      map.beginPath();
      if (kind === 1 || kind === 3) {
        map.arc(x, y, kind === 1 ? 0.27 : 0.16, 0, Math.PI * 2);
      } else {
        const w = kind === 2 ? 0.37 : 0.22;
        const h = kind === 2 ? 0.27 : 0.14;
        map.roundRect(x - w, y - h, 2 * w, 2 * h, 0.055);
      }
      map.fillStyle = ["#f9efdc", "#c7d0b1", "#d4bd8f", "#faf1dd"][kind];
      map.strokeStyle = "#8b8068";
      map.lineWidth = 0.024;
      map.fill();
      map.stroke();
    });

    map.textAlign = "center";
    map.textBaseline = "middle";
    [
      [3.35, 3.22],
      [14.65, 3.22],
      [14.65, 14.78],
      [3.35, 14.78],
    ].forEach(([x, y], side) => {
      const seat = seatAt(side);
      map.fillStyle = seatColors[seat];
      map.font = '700 .53px "Songti SC", "PingFang SC", serif';
      map.fillText(seats[seat] + "方", x, y);
    });

    if (!buttons.length) buttons = createBoardCells(points.length, selectCell);
    points.forEach(([x, y], index) => {
      const button = buttons[index];
      button.style.left = (100 * x) / extent + "%";
      button.style.top = (100 * y) / extent + "%";
    });
  }

  function railBend(points, src, dst) {
    const sector = (cell) => Math.floor(cell / 30);
    // Only adjacent front corners of two neighboring sectors form curved edges.
    const bridge = (from, to) =>
      from % 30 === 4 && to % 30 === 0 && (sector(from) + 1) % 4 === sector(to);
    if (src >= 120 || dst >= 120 || (!bridge(src, dst) && !bridge(dst, src))) return null;
    const corner = src % 30 === 4 ? src : dst;
    const [x, y] = points[corner];
    const [nx, ny] = points[corner === src ? dst : src];
    return (sector(corner) + boardRotation) % 2 ? [nx, y] : [x, ny];
  }

  function routeTopology(board) {
    const size = board.coordinates.length;
    const adjacency = (edges) => {
      const neighbors = Array.from({ length: size }, () => []);
      for (const [a, b] of edges) {
        neighbors[a].push(b);
        neighbors[b].push(a);
      }
      neighbors.forEach((list) => list.sort((a, b) => a - b));
      return neighbors;
    };
    const rails = adjacency(board.rail_edges);
    const roads = adjacency(board.road_edges);
    const arcTurns = new Set();
    const turnKey = (a, b, c) => a * size ** 2 + b * size + c;
    // The only ordinary turns are the two joins around each curved sector edge.
    for (let seat = 0; seat < 4; seat++) {
      const frontRight = seat * 30 + 4;
      const nextFrontLeft = ((seat + 1) % 4) * 30;
      for (const [a, b, c] of [
        [frontRight + 5, frontRight, nextFrontLeft],
        [frontRight, nextFrontLeft, nextFrontLeft + 5],
      ]) {
        arcTurns.add(turnKey(a, b, c));
        arcTurns.add(turnKey(c, b, a));
      }
    }
    const continues = (a, b, c) => {
      if (arcTurns.has(turnKey(a, b, c))) return true;
      const [ax, ay] = board.coordinates[a];
      const [bx, by] = board.coordinates[b];
      const [cx, cy] = board.coordinates[c];
      const dx = bx - ax,
        dy = by - ay,
        ex = cx - bx,
        ey = cy - by;
      return dx * ey === dy * ex && dx * ex + dy * ey > 0;
    };
    return { rails, roads, continues };
  }

  // 对合法动作重建一条可展示的铁路路径，不据此判定走法是否合法。
  function moveRoute(cells, src, dst) {
    const { rails, roads, continues } = topology;
    const direct = [src, dst];
    if (roads[src].includes(dst) || rails[src].includes(dst)) return direct;
    const occupied = (cell) => cells[cell][1] >= 0;

    function ordinaryRoute(path) {
      const cell = path.at(-1);
      if (cell === dst) return path;
      if (occupied(cell)) return null;
      for (const next of rails[cell]) {
        if (path.includes(next) || !continues(path.at(-2), cell, next)) continue;
        const route = ordinaryRoute([...path, next]);
        if (route) return route;
      }
      return null;
    }

    const [, , ownKind, publicKind] = cells[src];
    const kind = ownKind >= 0 ? ownKind : publicKind;
    const engineer = 0;
    if (kind !== engineer) {
      for (const next of rails[src]) {
        const route = ordinaryRoute([src, next]);
        if (route) return route;
      }
      if (kind >= 0) return null;
      // For an already legal action, only an engineer can reach beyond ordinary rays.
    }

    // The engine accepts any open rail path for an engineer and stores only the
    // endpoints. Reproduce its sorted breadth-first traversal for a stable path.
    const previous = new Int16Array(cells.length).fill(-1);
    const queue = [src];
    previous[src] = src;
    for (let i = 0; i < queue.length; i++) {
      const cell = queue[i];
      for (const next of rails[cell]) {
        if (previous[next] !== -1) continue;
        previous[next] = cell;
        if (next === dst) {
          const route = [dst];
          for (let at = cell; at !== src; at = previous[at]) route.push(at);
          route.push(src);
          return route.reverse();
        }
        if (!occupied(next)) queue.push(next);
      }
    }
    return null;
  }

  function moveWaypoints(frame, action) {
    const [src, dst] = unpack(action);
    return moveRoute(frame.cells, src, dst) ?? [src, dst];
  }

  function edgeKey(a, b) {
    return Math.min(a, b) * points.length + Math.max(a, b);
  }

  function sharedEdges(routes) {
    const edges = new Map();
    routes.forEach((route, index) => {
      for (let i = 1; i < route.length; i++) {
        const key = edgeKey(route[i - 1], route[i]);
        const users = edges.get(key) ?? [];
        users.push(index);
        edges.set(key, users);
      }
    });
    return edges;
  }

  function routePoints(route, edges, index) {
    const samples = [points[route[0]]];
    for (let i = 1; i < route.length; i++) {
      const from = route[i - 1],
        to = route[i];
      const [x, y] = points[from],
        [endX, endY] = points[to];
      const bend = railBend(points, from, to);
      const users = edges?.get(edgeKey(from, to));
      let lane = 0;
      if (users?.length > 1) {
        const step = Math.min(0.23, 0.56 / (users.length - 1));
        lane = (users.indexOf(index) - (users.length - 1) / 2) * step * Math.sign(to - from);
      }
      if (bend || lane) {
        const [cx, cy] = bend ?? [(x + endX) / 2, (y + endY) / 2];
        const chord = Math.hypot(endX - x, endY - y);
        const singleEdge = route.length === 2 && chord < 1.5;
        // Fan out along shared edges. Keep the departure and arrival centered.
        const lead = i === 1 ? (singleEdge ? 0.2 : 0.47) / chord : 0;
        const tail = i === route.length - 1 ? (singleEdge ? 0.2 : 0.49) / chord : 0;
        if (singleEdge) lane *= 0.55;
        for (let j = 1; j < 12; j++) {
          const t = j / 12,
            u = 1 - t;
          const dx = u * (cx - x) + t * (endX - cx);
          const dy = u * (cy - y) + t * (endY - cy);
          const phase = Math.max(0, Math.min(1, (t - lead) / (1 - lead - tail)));
          const offset = (lane * Math.sin(Math.PI * phase) ** 2) / Math.hypot(dx, dy);
          samples.push([
            u * u * x + 2 * u * t * cx + t * t * endX - dy * offset,
            u * u * y + 2 * u * t * cy + t * t * endY + dx * offset,
          ]);
        }
      }
      samples.push(points[to]);
    }
    return samples;
  }

  function routePosition(path, distance) {
    for (let i = 1; i < path.length; i++) {
      const [x, y] = path[i - 1];
      const dx = path[i][0] - x,
        dy = path[i][1] - y;
      const length = Math.hypot(dx, dy);
      if (distance <= length || i === path.length - 1) {
        const ux = dx / length,
          uy = dy / length;
        return { x: x + ux * distance, y: y + uy * distance, ux, uy, next: i };
      }
      distance -= length;
    }
  }

  const pieceHalfWidth = 0.435,
    pieceHalfHeight = 0.41; // The .cell footprint in board units.

  function stationInset(cell, cells, direction) {
    if (cells[cell][1] >= 0) {
      return (
        Math.min(
          pieceHalfWidth / Math.abs(direction.ux),
          pieceHalfHeight / Math.abs(direction.uy),
        ) + 0.024
      );
    }
    return [0.13, 0.2, 0.21, 0.12][config.board.terrain[cell]];
  }

  function candidatePath(route, cells, edges, index) {
    const path = routePoints(route, edges, index);
    let length = 0;
    for (let i = 1; i < path.length; i++) {
      length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
    }
    const start = stationInset(route[0], cells, routePosition(path, 0));
    const end = stationInset(route.at(-1), cells, routePosition(path, length));
    const visible = length - start - end;
    const headLength = Math.min(0.245, visible * 0.55);
    return { path, start, tip: length - end, headLength };
  }

  function drawCandidate(
    { path, start, tip, headLength, color, opacity = 1, weight = 1 },
    pen = candidatePen,
  ) {
    const tail = routePosition(path, start);
    const base = routePosition(path, tip - headLength * 0.65);
    const { x, y, ux, uy } = routePosition(path, tip);
    const headWidth = 0.12 * weight;
    pen.save();
    pen.globalAlpha = opacity;
    pen.lineCap = "butt";
    pen.lineJoin = "round";
    pen.beginPath();
    pen.moveTo(tail.x, tail.y);
    for (let i = tail.next; i < base.next; i++) pen.lineTo(...path[i]);
    pen.lineTo(base.x, base.y);
    pen.lineWidth = 0.14 * weight + 0.055;
    pen.strokeStyle = "#fff9e9";
    pen.stroke();
    pen.lineWidth = 0.14 * weight;
    pen.strokeStyle = color;
    pen.stroke();

    pen.beginPath();
    pen.moveTo(x, y);
    pen.lineTo(x - ux * headLength - uy * headWidth, y - uy * headLength + ux * headWidth);
    pen.lineTo(x - ux * headLength + uy * headWidth, y - uy * headLength - ux * headWidth);
    pen.closePath();
    pen.strokeStyle = "#fff9e9";
    pen.lineWidth = 0.04;
    pen.stroke();
    pen.fillStyle = color;
    pen.fill();
    pen.restore();
  }

  function drawCandidates(frame, moves) {
    const occupied = points.filter((_, index) => frame.cells[index][1] >= 0);
    const pen = candidatePen;
    pen.save();
    pen.beginPath();
    pen.rect(0, 0, extent, extent);
    for (const [x, y] of occupied) {
      pen.rect(x - pieceHalfWidth, y - pieceHalfHeight, 2 * pieceHalfWidth, 2 * pieceHalfHeight);
    }
    pen.clip("evenodd");
    for (const move of [...moves].sort((a, b) => a.opacity - b.opacity)) drawCandidate(move);
    pen.restore();
  }

  function drawArrows(moves = []) {
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.drawImage(base, 0, 0);
    context.setTransform(scale, 0, 0, scale, 0, 0);
    candidatePen.setTransform(1, 0, 0, 1, 0, 0);
    candidatePen.clearRect(0, 0, candidateCanvas.width, candidateCanvas.height);
    candidatePen.setTransform(scale, 0, 0, scale, 0, 0);
    const frame = frames[viewedPly];
    const last = frame?.history.at(-1);
    if (last?.[1] >= 0) {
      const before = frames[viewedPly - 1];
      const action = last[1] * points.length + last[2];
      const route = moveWaypoints(before ?? frame, action);
      drawCandidate(
        {
          ...candidatePath(route, frame.cells),
          color: seatColors[last[0]],
          opacity: 1,
          weight: 0.8,
        },
        context,
      );
    }
    if (moves.length) drawCandidates(frame, moves);
  }

  function isLive() {
    return current && viewedPly === current.ply;
  }

  function canMove() {
    return (
      playing &&
      !review &&
      isLive() &&
      !current.done &&
      (current.mode === "external" || current.players?.[current.turn].human)
    );
  }

  function setupPerspective(frame) {
    const select = el("perspective");
    for (const option of select.options) {
      option.disabled = option.hidden = !frame.perspectives && option.value !== String(frame.seat);
    }
    setDefaultView(frame.perspectives ? preferredView(frame.players) : String(frame.seat));
    el("perspective-label").hidden = false;
  }

  function overlayMoves() {
    if (!el("move-overlay").checked) return [];
    const frame = frames[viewedPly];
    if (frame.done || (!frame.perspectives && frame.turn !== frame.seat)) return [];
    const moves = analyses.get(viewedPly)?.moves ?? [];
    return moves
      .filter(({ action }) => !isPassAction(action))
      .slice(0, el("move-count").valueAsNumber);
  }

  function candidateStrength(probability) {
    // Use a fixed scale and expand the differences between small probabilities.
    return probability ** 0.45;
  }

  // 切换视角只影响展示，模型仍读取该步行棋方自己的观测。
  function visibleKind(frame, index, choice = el("perspective").value) {
    const [, owner, own, publicKind] = frame.cells[index];
    let kind = own;
    if (frame.perspectives) {
      const viewer = choice === "actor" ? frame.turn : choice === "public" ? owner : Number(choice);
      kind = frame.perspectives?.[viewer]?.kinds[index] ?? -1;
    }
    return kind >= 0 ? kind : publicKind;
  }

  function visibleSupport(frame, index) {
    if (!frame.perspectives) return frame.support[index];
    const choice = el("perspective").value;
    if (choice === "public") return 0;
    const viewer = choice === "actor" ? frame.turn : Number(choice);
    return frame.perspectives?.[viewer]?.support[index] ?? 0;
  }

  function chooseMove(action) {
    if (!canMove() || busy || !current.legal.includes(action)) return;
    if (isPassAction(action)) {
      apply("pass");
    } else if (current.mode === "external") {
      const [, dst] = unpack(action);
      if (current.cells[dst][1] < 0) apply("move", { action, outcome: 0 });
      else chooseCombat(action, dst);
    } else {
      apply("move", { action });
    }
  }

  function selectCell(index) {
    if (!current) return;
    const frame = frames[viewedPly];
    if (canMove() && !busy) {
      const action = selected * points.length + index;
      if (selected >= 0 && current.legal.includes(action)) {
        chooseMove(action);
        return;
      }
      const isSource = current.legal.some((id) => !isPassAction(id) && unpack(id)[0] === index);
      selected = isSource && selected !== index ? index : -1;
    }
    inspected = frame.cells[index][1] >= 0 ? index : -1;
    pinned = preview = null;
    renderBoard();
    renderPiece();
    renderControls();
  }

  function renderBoard() {
    const frame = frames[viewedPly];
    const sources = new Set();
    const destinations = new Set();
    if (canMove()) {
      for (const action of current.legal) {
        if (isPassAction(action)) continue;
        const [src, dst] = unpack(action);
        sources.add(src);
        if (src === selected) destinations.add(dst);
      }
    }
    const shown = overlayMoves();
    const overlayCount = shown.length;
    const analysis = analyses.get(viewedPly);
    const analysisMoves = analysis?.moves ?? [];
    const previewed = analysisEnabled ? (preview ?? pinned) : null;
    const candidate = isPassAction(previewed) ? null : previewed;
    const [origin, destination] = candidate === null ? [] : unpack(candidate);
    const expected =
      review &&
      viewedPly === review.metadata.target_ply &&
      el("scenario-answer").open &&
      review.metadata.expected_actions.includes(candidate);
    const highlighted =
      analysisMoves.find((move) => move.action === candidate) ??
      (analysis?.recorded_move?.action === candidate ? analysis.recorded_move : null) ??
      (expected
        ? (analysis?.expected_moves?.find((move) => move.action === candidate) ?? {
            action: candidate,
            probability: null,
          })
        : null);
    if (highlighted && !shown.includes(highlighted)) {
      // Fit a temporary preview within the selected number of visible paths.
      if (shown.length === el("move-count").valueAsNumber) shown.pop();
      shown.push(highlighted);
    }
    const routes = shown.map((move) => moveWaypoints(frame, move.action));
    const edges = sharedEdges(routes);
    const actorColor = seatColors[frame.turn];
    const drawn = shown.map((move, index) => {
      const strength = move.probability === null ? 0.7 : candidateStrength(move.probability);
      return {
        ...candidatePath(routes[index], frame.cells, edges, index),
        color: actorColor,
        opacity: 0.28 + 0.38 * strength,
        weight: 1.25,
      };
    });
    frame.cells.forEach(([type, owner], index) => {
      const button = buttons[index];
      const kind = visibleKind(frame, index);
      const occupied = owner >= 0;
      button.dataset.owner = owner;
      button.dataset.concealed = occupied && kind < 0;
      button.dataset.selectable = sources.has(index) || destinations.has(index);
      button.dataset.selected = index === selected;
      button.dataset.target = destinations.has(index);
      button.dataset.preview =
        index === origin ? "origin" : index === destination ? "destination" : "";
      button.textContent = kind >= 0 ? glyphs[kind] : "";
      const label =
        coordinates(index) +
        " " +
        terrain[type] +
        (occupied ? " · " + seats[owner] + "方" + (kind >= 0 ? names[kind] : "暗子") : "");
      button.title = label;
      button.setAttribute("aria-label", label);
      button.tabIndex = occupied || destinations.has(index) ? 0 : -1;
    });
    for (const row of document.querySelectorAll(".policy-move")) {
      const action = Number(row.dataset.action);
      const index = shown.findIndex((move) => move.action === action);
      row.dataset.onBoard = el("move-overlay").checked && index !== -1;
      row.dataset.previewed = action === candidate;
      row.style.setProperty("--move-strength", 100 * (drawn[index]?.opacity ?? 1) + "%");
    }
    el("move-count-value").value =
      el("move-count").valueAsNumber +
      " 条" +
      (overlayCount > 0 && overlayCount < el("move-count").valueAsNumber
        ? "（本局面 " + overlayCount + " 条）"
        : "");
    drawArrows(drawn);
  }

  function renderPiece() {
    const frame = frames[viewedPly];
    const piece = inspected < 0 ? null : frame.cells[inspected];
    el("piece-info").hidden = !piece || piece[1] < 0;
    if (el("piece-info").hidden) return;
    const [, owner] = piece;
    const kind = visibleKind(frame, inspected);
    let label = coordinates(inspected) + " · " + seats[owner] + "方";
    if (kind >= 0) {
      label += names[kind];
    } else {
      const support = visibleSupport(frame, inspected);
      label += "暗子";
      if (support) {
        label +=
          "。按当前视角可推断的棋种：" +
          names.filter((_, rank) => support & (1 << rank)).join("、");
      }
    }
    el("piece-text").textContent = label;
  }

  function renderControls() {
    const frame = frames[viewedPly];
    const live = isLive();
    renderStartButton();
    const external = current.mode === "external";
    const playerTurn = canMove();
    const turn = frame.turn;
    document.documentElement.style.setProperty("--actor-color", seatColors[turn] ?? "#7c7569");
    const pass = el("pass");
    const remaining = frame.pass_remaining?.[turn] ?? 0;
    pass.hidden = !playerTurn || !config.pass_limit || !frame.pass_remaining;
    const canPass = config.pass_action == null || frame.legal.includes(config.pass_action);
    pass.disabled = pass.hidden || busy || !remaining || !canPass;
    pass.textContent =
      remaining > 1
        ? "跳过（剩 " + remaining + " 次）"
        : remaining === 1
          ? "跳过（剩 1 次，退场）"
          : "跳过（已用完）";
    const resign = el("resign");
    resign.hidden = !playing || !external || !config.resign_supported || !live || frame.done;
    resign.disabled = resign.hidden || busy;
    el("undo").hidden = !playing || !external;
    el("undo").disabled = !external || !live || current.ply === 0 || busy;
    el("supplement-flag").hidden = !playing || !external || !live || !current.report_flags?.length;
    el("supplement-result").hidden =
      !playing ||
      !external ||
      !live ||
      !current.ply ||
      (current.done && !current.report_retire?.length);
    el("supplement-result").textContent = current.report_retire?.length
      ? current.done
        ? "补录退场"
        : "补录退场或终局"
      : "补录终局";
    el("supplement-flag").disabled = el("supplement-result").disabled = busy;
    el("move-overlay").disabled = false;
  }

  function nonMoveLabel(frame, actor) {
    const reason = frame.elimination_reasons[actor];
    if (reason === "RESIGNED") return "投降";
    if (reason === "PASS_LIMIT") return "跳过 · 退场";
    return "跳过";
  }

  function renderHistory() {
    const perspective = el("perspective").value;
    const view = perspective === "actor" ? String(frames[viewedPly].turn) : perspective;
    showHistory(current, current.ply, viewedPly, view, !playing || current.done, (ply) => {
      const frame = frames[ply];
      const highlight = review?.metadata.highlights.find((item) => item.ply === ply);
      const note = [
        review?.metadata.target_ply === ply ? "关键局面" : "",
        highlight?.label,
        highlight?.detail,
      ]
        .filter(Boolean)
        .join(" · ");
      if (!ply) return ["开局", note];
      const [actor, src, dst, outcome] = frame.history.at(-1);
      const move =
        src < 0
          ? nonMoveLabel(frame, actor)
          : (names[visibleKind(frames[ply - 1], src, view)] ?? "暗子") +
            "：" +
            coordinates(src) +
            " → " +
            coordinates(dst);
      return [
        seats[actor] + " · " + move,
        [src >= 0 ? outcomes[outcome] : "", note].filter(Boolean).join(" · "),
      ];
    });
  }

  function modelLabel(id) {
    return config.models.find((model) => model.id === id)?.label || id;
  }

  function renderMatchup() {
    const frame = frames[viewedPly];
    showMatchStatus(
      frame.done,
      frame.done ? (teamSeats[frame.winner] ?? []) : [frame.turn],
      seats,
      seatColors,
    );
    el("match-teams").hidden = Boolean(review);
    el("scenario-panel").hidden = !review;
    const external = current.mode === "external";
    el("match-title").textContent = external ? "本席分析模型" : "对阵";
    el("team-a-display").hidden = external && current.seat % 2 !== 0;
    el("team-b-display").hidden = external && current.seat % 2 !== 1;
    if (review) return;
    for (const [id, team, seatsOnTeam] of [
      ["team-a", current.north_south, teamSeats[0]],
      ["team-b", current.east_west, teamSeats[1]],
    ]) {
      el(id).textContent = current.players
        ? seatsOnTeam
            .map((s) => (current.players[s].human ? "真人" : modelLabel(current.players[s].model)))
            .join(" / ")
        : modelLabel(external ? el("external-model").value : team);
    }
  }

  function renderScenario(metadata) {
    const fields = {
      title: "title",
      category: "category",
      description: "description",
      question: "review_question",
      "answer-text": "answer",
    };
    for (const [element, field] of Object.entries(fields)) {
      const node = el("scenario-" + element);
      node.textContent = metadata[field];
      node.hidden = !metadata[field];
    }
    const target = metadata.target_ply;
    el("scenario-target").textContent = "关键局面（第 " + target + " 步后）";
    const marker = (text, help, handler) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = text;
      if (help) button.title = help;
      button.addEventListener("click", handler);
      return button;
    };
    const answer = el("scenario-answer");
    answer.open = false;
    answer.hidden = !metadata.answer && metadata.expected_actions.length === 0;
    const expected = el("scenario-expected");
    expected.replaceChildren(
      ...metadata.expected_actions.map((action) => {
        const button = marker(moveLabel(action, frames[target]), "在关键局面预览参考走法", () => {
          if (viewedPly !== target) return;
          pinned = pinned === action ? null : action;
          renderBoard();
        });
        button.dataset.action = action;
        button.dataset.label = button.textContent;
        return button;
      }),
    );
    expected.hidden = metadata.expected_actions.length === 0;
  }

  function policyRow(move, frame) {
    const piece = isPassAction(move.action)
      ? ""
      : (names[visibleKind(frame, unpack(move.action)[0])] ?? "暗子") + "：";
    const row = candidateRow(piece + moveLabel(move.action, frame), move.probability, (hover) => {
      if (frames[viewedPly] !== frame) return;
      preview = hover ? move.action : null;
      renderBoard();
    });
    row.dataset.action = move.action;
    return row;
  }

  function renderAnalysis() {
    const frame = frames[viewedPly];
    renderAnalysisControls(frame.done);
    if (!analysisEnabled || frame.done) return;

    const data = analyses.get(viewedPly);
    const status = el("analysis-status");
    const available = data && !data.error && data.available !== false;
    status.hidden = Boolean(available);
    el("analysis-seat").textContent = available
      ? seats[data.seat] + "方估计"
      : review
        ? seats[frame.turn] + "方"
        : "";
    el("scenario-model-label").hidden = !review;
    el("scenario-model-label").textContent = review ? modelLabel(review.model) : "";
    if (review) {
      const targetAnalysis = analyses.get(review.metadata.target_ply);
      for (const button of el("scenario-expected").children) {
        const move = targetAnalysis?.expected_moves?.find(
          (item) => item.action === Number(button.dataset.action),
        );
        button.disabled = viewedPly !== review.metadata.target_ply;
        button.textContent = button.dataset.label;
        if (move) {
          const probability = policyPercent(move.probability);
          button.textContent += " · " + probability + " · 第 " + move.rank + " 位";
        }
      }
    }
    el("policy").hidden = !available;
    el("value-box").hidden = !available || (!data.value && data.expected_value == null);
    if (!available) {
      status.textContent =
        data?.error ||
        (frame.players?.[frame.turn]?.human && !observer
          ? "添加模型后可查看分析。"
          : frame.mode === "external" && frame.turn !== frame.seat
            ? "轮到己方时显示分析。"
            : "正在计算…");
      return;
    }

    showValue(data.value, data.expected_value);
    // 带搜索的模型说明候选概率的来源，以及这一步没有搜索的原因。
    const search = data.search;
    el("policy-source").textContent = !search
      ? "策略概率"
      : search.searched
        ? "搜索 " + search.rollouts + " 次 · " + search.seconds.toFixed(1) + " 秒"
        : search.reason
          ? "未搜索：" + search.reason
          : "仅一个候选，未搜索";
    showCandidates(data.moves.map((move) => policyRow(move, frame)));
    const recorded = el("recorded-move");
    recorded.hidden = !data.recorded_move;
    if (data.recorded_move) {
      const { rank } = data.recorded_move;
      recorded.replaceChildren(
        span("棋谱下一手 · 模型第 " + rank + " 选择", "muted"),
        policyRow(data.recorded_move, frame),
      );
    }
  }

  function render() {
    if (!current) return;
    orientBoard();
    renderControls();
    renderMatchup();
    renderAnalysis();
    renderBoard();
    renderPiece();
    renderHistory();
  }

  // 录入席和真人席的分析模型由页面指定，可以中途更换；模型席用它自己的策略。
  function analysisModel(frame) {
    if (frame.mode === "external") return el("external-model").value;
    return frame.players?.[frame.turn]?.human ? observer : null;
  }

  // 分析请求可能与落子并行，丢弃已经过时的异步响应。
  async function analyze() {
    if (!analysisEnabled) return;
    const frame = frames[viewedPly];
    if (
      !frame ||
      frame.done ||
      (frame.players?.[frame.turn]?.human && !observer) ||
      (frame.mode === "external" && frame.turn !== frame.seat)
    )
      return;
    const { id, ply } = frame;
    const activeReview = review;
    const model = analysisModel(frame);
    if (analyses.has(ply) || pending.get(frame) === model) return;
    // 翻看棋谱会接连换步，而一次搜索要几秒：回看只留一个在途请求，回来后再补当前所看的一步。
    const lookback = Boolean(activeReview) || ply !== current.ply;
    if (lookback && lookingBack) return;
    lookingBack ||= lookback;
    pending.set(frame, model);
    let result;
    try {
      result = activeReview
        ? await request("/api/scenarios/" + id + "/analysis", { ply, model: activeReview.model })
        : await request("/api/games/" + id + "/analysis", { ply, model });
    } catch (exception) {
      result = { error: "分析暂不可用。 " + exception.message };
    } finally {
      if (pending.get(frame) === model) pending.delete(frame);
      if (lookback) lookingBack = false;
    }
    if (lookback && frames[viewedPly] !== frame) analyze();
    if (current?.id !== id || frames[ply] !== frame || review !== activeReview) return;
    if (!activeReview && model !== analysisModel(frame)) return;
    // Advancing and analyzing can overlap. Ignore a stale request rejected by the server.
    if (!result.error || activeReview || current.ply === ply) analyses.set(ply, result);
    if (viewedPly === ply) {
      renderAnalysis();
      if (el("move-overlay").checked) renderBoard();
    }
  }

  function schedule() {
    const ready = isLive() && !review && !current.done && !busy;
    scheduleModelTurn(ready, current?.players?.[current.turn], () => apply("advance"));
  }

  function resetSelection() {
    selected = inspected = -1;
    preview = pinned = null;
  }

  function seek(ply) {
    if (!current || (playing && !current.done) || !frames[ply]) return;
    closeMoveReport();
    viewedPly = ply;
    resetSelection();
    // 上次没取到分析的局面，回到这一步时再试一次。
    if (analyses.get(ply)?.error) analyses.delete(ply);
    render();
    schedule();
    // 滚轮和方向键会一路经过许多步，停下来才请求分析。
    clearTimeout(seekTimer);
    seekTimer = setTimeout(analyze, 120);
  }

  function reportError(message = "") {
    el("report-error").hidden = !message;
    el("report-error").textContent = message;
  }

  function previewReportFlags(selected = []) {
    for (const cell of reportFlagCells) {
      buttons[cell].dataset.flagReveal = selected.includes(cell) ? "selected" : "possible";
    }
  }

  function markReportFlags(cells) {
    for (const cell of reportFlagCells) {
      delete buttons[cell].dataset.flagReveal;
      buttons[cell].style.removeProperty("--flag-color");
    }
    reportFlagCells = [...new Set(cells.filter((cell) => cell >= 0))];
    for (const cell of reportFlagCells) {
      buttons[cell].style.setProperty("--flag-color", seatColors[Math.floor(cell / 30)]);
    }
    previewReportFlags();
    el("report-flag-guide").hidden = !reportFlagCells.length;
  }

  function closeMoveReport(restoreFocus = false) {
    if (restoreFocus && reportAnchor >= 0) buttons[reportAnchor].focus({ preventScroll: true });
    reportAnchor = -1;
    markReportFlags([]);
    el("move-report").hidden = true;
  }

  function positionMoveReport() {
    if (reportAnchor < 0) return;
    const panel = el("move-report");
    const board = el("board");
    const target = buttons[reportAnchor];
    const gap = target.offsetWidth / 2 + 6;
    const { offsetWidth: width, offsetHeight: height } = panel;
    const { offsetLeft: x, offsetTop: y } = target;
    const maxLeft = board.clientWidth - width - 6;
    const maxTop = board.clientHeight - height - 6;
    const sides = [
      [x + gap, y - 18],
      [x - gap - width, y - 18],
    ];
    if (sides[0][0] > maxLeft) sides.reverse();
    const positions = [
      ...sides,
      [x - width / 2, y - gap - height],
      [x - width / 2, y + gap],
      [6, 6],
      [maxLeft, 6],
      [6, maxTop],
      [maxLeft, maxTop],
    ].map(([left, top]) => [
      Math.max(6, Math.min(left, maxLeft)),
      Math.max(6, Math.min(top, maxTop)),
    ]);
    const covered = ([left, top]) =>
      reportFlagCells.filter((cell) => {
        const { offsetLeft: flagX, offsetTop: flagY } = buttons[cell];
        return (
          flagX + 14 > left &&
          flagX - 14 < left + width &&
          flagY + 10 > top &&
          flagY - 27 < top + height
        );
      }).length;
    const [left, top] = positions.reduce((best, pos) =>
      covered(pos) < covered(best) ? pos : best,
    );
    panel.style.left = left + "px";
    panel.style.top = top + "px";
  }

  function reportButton(text, onClick) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.addEventListener("click", onClick);
    return button;
  }

  function showMoveReport(dst, title, choices, flagCells = []) {
    const panel = el("move-report");
    reportAnchor = dst;
    el("move-report-title").textContent = title;
    el("report-choices").replaceChildren(...choices);
    markReportFlags(flagCells);
    reportError();
    panel.hidden = false;
    positionMoveReport();
    panel.scrollIntoView({ block: "nearest", inline: "nearest" });
    el("report-choices")
      .querySelector("button:not(:disabled), select, input")
      ?.focus({ preventScroll: true });
    previewReportFlags();
  }

  function flagPosition(cell) {
    const seat = Math.floor(cell / 30);
    const first = seat * 30;
    const paired = config.board.terrain.findIndex(
      (type, index) => type === 2 && index >= first && index < first + 30 && index !== cell,
    );
    const [x, y] = points[cell];
    const [otherX, otherY] = points[paired];
    const side = x === otherX ? (y < otherY ? "上" : "下") : x < otherX ? "左" : "右";
    return seats[seat] + "方" + side + "侧大本营";
  }

  function flagLabel(flags) {
    return (
      flags
        .filter((cell) => cell >= 0)
        .map(flagPosition)
        .join("、") || "未亮旗"
    );
  }

  function combatChoices(action, options) {
    const grouped = new Map();
    for (const option of options) {
      const key = option.outcome + ":" + option.flag_captured;
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(option);
    }
    return [...grouped.values()].map((variants) => {
      const first = variants[0];
      const row = document.createElement("div");
      row.className = "report-choice";
      const caption =
        (first.flag_captured ? "夺旗 · " : "") +
        (first.outcome === 3 ? "双方同归于尽" : outcomes[first.outcome]);
      const noReveal = variants.findIndex(({ flag_cells }) => flag_cells.every((cell) => cell < 0));
      const flags = document.createElement("select");
      const pick = reportButton(caption, () =>
        apply("move", { action, ...variants[Number(flags.value)] }),
      );
      const showFlags = () =>
        previewReportFlags(flags.value === "" ? [] : variants[Number(flags.value)].flag_cells);
      flags.setAttribute("aria-label", caption + "时军旗出现的位置");
      if (noReveal < 0 && variants.length > 1) {
        const placeholder = new Option("军旗出现在哪一格？", "");
        placeholder.disabled = true;
        flags.add(placeholder);
        pick.disabled = true;
        flags.addEventListener("change", () => (pick.disabled = false));
      }
      variants.forEach(({ flag_cells }, index) => {
        flags.add(new Option(flagLabel(flag_cells), index));
      });
      flags.value = noReveal >= 0 ? String(noReveal) : variants.length > 1 ? "" : "0";
      flags.addEventListener("focus", showFlags);
      pick.addEventListener("focus", showFlags);
      row.addEventListener("pointerenter", showFlags);
      row.append(pick);
      if (variants.length > 1) {
        const summary = span("", "report-flag-summary muted");
        summary.hidden = true;
        flags.addEventListener("change", () => {
          showFlags();
          const cells = flags.value === "" ? [] : variants[Number(flags.value)].flag_cells;
          summary.hidden = cells.filter((cell) => cell >= 0).length < 2;
          summary.textContent = summary.hidden ? "" : flagLabel(cells);
          positionMoveReport();
        });
        row.append(flags, summary);
      } else if (noReveal < 0) {
        row.append(span(flagLabel(first.flag_cells) + "亮旗", "muted"));
      }
      return row;
    });
  }

  async function chooseCombat(action, dst) {
    const frame = current;
    const { id, ply } = frame;
    error();
    busy = true;
    renderControls();
    let options;
    try {
      ({ options } = await request("/api/games/" + id + "/move-options", { action, ply }));
    } catch (exception) {
      error("无法取得战果选项。 " + exception.message);
    } finally {
      busy = false;
      renderControls();
    }
    if (!options || current !== frame || !canMove()) return;
    if (options.length === 1) {
      apply("move", { action, ...options[0] });
      return;
    }
    if (options.length) {
      showMoveReport(
        dst,
        coordinates(dst) + " · 碰子结果",
        combatChoices(action, options),
        options.flatMap(({ flag_cells }) => flag_cells),
      );
    }
  }

  function supplementFlag() {
    const [, , dst, , ...recordedFlags] = current.history.at(-1);
    const flagCells = [];
    const choices = current.report_flags.map((flags) => {
      const additions = flags.map((cell, seat) => (recordedFlags[seat] < 0 ? cell : -1));
      flagCells.push(...additions);
      const pick = reportButton(flagLabel(additions), () => apply("amend", { flag_cells: flags }));
      const showFlags = () => previewReportFlags(additions);
      pick.addEventListener("focus", showFlags);
      pick.addEventListener("pointerenter", showFlags);
      return pick;
    });
    showMoveReport(dst, "补录军旗出现的位置", choices, flagCells);
  }

  function chooseResignation() {
    if (!canMove() || busy || current.mode !== "external") return;
    const { turn, direction, alive } = current;
    const choices = seats
      .map((_, offset) => (turn + direction * offset + seats.length) % seats.length)
      .filter((seat) => alive[seat])
      .map((seat) => {
        const pick = reportButton(seats[seat] + "方投降", () => apply("resign", { seat }));
        const dot = document.createElement("i");
        dot.className = "dot resign-dot";
        dot.dataset.seat = seat;
        dot.setAttribute("aria-hidden", "true");
        pick.prepend(dot);
        return pick;
      });
    showMoveReport(turn * 30 + 27, "记录哪一方投降？", choices);
  }

  function supplementResult() {
    const [actor, , dst] = current.history.at(-1);
    const choices = [];
    if (current.report_retire.length) {
      const field = document.createElement("fieldset");
      field.className = "report-eliminations";
      const legend = document.createElement("legend");
      legend.textContent = "无棋可走";
      const selectedSeats = new Set();
      const confirm = reportButton("记录退场", () => {
        const mask = [...selectedSeats].reduce((value, seat) => value | (1 << seat), 0);
        apply("amend", { no_move_eliminated: mask });
      });
      confirm.disabled = true;
      field.append(legend);
      for (const seat of current.report_retire) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "checkbox";
        input.addEventListener("change", () => {
          if (input.checked) selectedSeats.add(seat);
          else selectedSeats.delete(seat);
          confirm.disabled = !selectedSeats.size;
        });
        label.append(input, seats[seat] + "方");
        field.append(label);
      }
      field.append(confirm);
      choices.push(field);
    }
    if (!current.done) {
      choices.push(
        ...["和棋", ...teams.map((team) => team + "队胜")].map((label, index) =>
          reportButton(label, () => apply("amend", { winner: index - 1 })),
        ),
      );
    }
    // 跳过和投降没有落点，菜单停靠在对应颜色的底排中央。
    const anchor = dst < 0 ? actor * 30 + 27 : dst;
    const label = dst < 0 ? seats[actor] + "方" + nonMoveLabel(current, actor) : coordinates(dst);
    showMoveReport(anchor, label + " · 补录线上结果", choices);
  }

  async function apply(path, data = {}) {
    if (startingGame) return;
    const undo = path === "undo";
    const amend = path === "amend";
    if (!playing || review || !isLive() || busy || (current.done && !undo && !amend)) return;
    const { id, ply } = current;
    error();
    reportError();
    busy = true;
    clearTimeout(turnTimer);
    renderControls();
    try {
      const state = await request("/api/games/" + id + "/" + path, { ...data, ply });
      if (current.id !== id) return;
      closeMoveReport();
      const followed = viewedPly === ply;
      current = state;
      if (undo || amend) {
        // 撤回或补录使该步的观测失效，清除对应的缓存。
        frames.length = state.ply + 1;
        for (const step of analyses.keys()) {
          if (step >= state.ply) analyses.delete(step);
        }
      }
      frames[state.ply] = state;
      if (followed) {
        viewedPly = state.ply;
        resetSelection();
      }
    } catch (exception) {
      const displayError = el("move-report").hidden ? error : reportError;
      const message = { undo: "悔棋", amend: "补录", pass: "跳过", resign: "投降" }[path] ?? "走子";
      displayError(message + "失败。 " + exception.message);
      return;
    } finally {
      busy = false;
      render();
    }
    analyze();
    schedule();
    return true;
  }

  function setupError(message = "") {
    el("setup-error").hidden = !message;
    el("setup-error").textContent = message;
  }

  function renderStartButton() {
    const waitingForFormation =
      el("setup-mode").value === "external" && (formationRequest !== null || formation === null);
    const locked = started && !current?.done;
    renderMatchButton(!players || busy || startingGame, current?.done);
    if (!locked && waitingForFormation) el("start").disabled = true;
    el("refresh-layout").disabled ||= formationRequest !== null;
    el("manual-setup").hidden = locked || el("setup-mode").value !== "external";
  }

  function renderFormation() {
    const grid = el("formation-grid");
    const orientation = el("formation-orientation");
    const loading = formationRequest !== null;
    grid.hidden = formation === null;
    orientation.hidden = grid.hidden;
    el("import-formation").disabled = loading;
    el("paste-formation").disabled = loading;
    renderStartButton();
    if (!formation) return;

    const seat = Number(el("seat").value);
    const first = 30 * seat;
    const rotation = rotationForSeat(seat);
    // 用开局后的视角显示阵型，保存时仍按裁判的布阵格序。
    const screen = config.board.coordinates.slice(first, first + 30).map((point, local) => {
      const [x, y] = screenPoint(point, rotation);
      return { cell: first + local, x, y };
    });
    screen.sort((left, right) => left.y - right.y || left.x - right.x);
    orientation.textContent = "上方为前排，与开局后的棋盘同向。";
    grid.style.setProperty("--formation-columns", 5);
    grid.style.setProperty("--formation-color", seatColors[seat]);
    grid.setAttribute("aria-label", seats[seat] + "方阵型");
    const deployment = config.deployment_cells[seat];
    [...grid.children].forEach((button, position) => {
      const { cell } = screen[position];
      const type = config.board.terrain[cell];
      const index = deployment.indexOf(cell);
      const kind = formation[index];
      const label = index < 0 ? terrain[type] : names[kind];
      button.disabled = index < 0 || loading;
      button.dataset.slot = index;
      button.dataset.hq = type === 2;
      button.textContent = label;
      button.title = coordinates(cell) + " · " + terrain[type];
      button.setAttribute("aria-label", button.title + " · " + label);
      button.setAttribute("aria-pressed", String(index >= 0 && index === formationSource));
    });
  }

  function buildFormation() {
    for (let local = 0; local < 30; local++) {
      const button = document.createElement("button");
      button.type = "button";
      button.addEventListener("click", () => {
        const index = Number(button.dataset.slot);
        if (!formation || formationRequest || index < 0) return;
        if (formationSource < 0) {
          formationSource = index;
        } else {
          [formation[formationSource], formation[index]] = [
            formation[index],
            formation[formationSource],
          ];
          formationSource = -1;
          previewFormation();
          setupError();
        }
        renderFormation();
      });
      el("formation-grid").append(button);
    }
  }

  function validateFormation(value, seat) {
    const counts = Array(config.kind_counts.length).fill(0);
    const deployment = config.deployment_cells[seat];
    if (!Array.isArray(value) || value.length !== deployment.length) {
      throw new Error("请填入本席的 25 个棋种编号。");
    }
    for (const [slot, kind] of value.entries()) {
      if (!Number.isInteger(kind) || kind < 0 || kind >= counts.length) {
        throw new Error("棋种编号必须是 0 至 " + (counts.length - 1) + " 的整数。");
      }
      const cell = deployment[slot];
      const rank = Math.floor((cell % 30) / 5);
      if (
        (kind === 11 && config.board.terrain[cell] !== 2) ||
        (kind === 9 && rank < 4) ||
        (kind === 10 && rank === 0)
      ) {
        throw new Error("军旗须在大本营，地雷须在后两排，炸弹不能在前排。");
      }
      counts[kind]++;
    }
    if (!counts.every((count, kind) => count === config.kind_counts[kind])) {
      throw new Error("棋种数量与本席库存不符。");
    }
    return value;
  }

  function keepFormation(layout) {
    try {
      localStorage.setItem(storedFormationKey, JSON.stringify(layout));
    } catch {
      // 浏览器禁用本地存储时，仍可开局。
    }
  }

  function previewFormation() {
    if (
      !startingGame &&
      formation &&
      el("setup-mode").value === "external" &&
      (!started || current?.done)
    ) {
      createGame(openingOptions()).catch(console.warn);
    }
  }

  function ensureFormation() {
    if (formation !== null || formationRequest !== null) return;
    try {
      const saved = localStorage.getItem(storedFormationKey);
      if (saved !== null)
        formation = validateFormation(JSON.parse(saved), Number(el("seat").value));
    } catch {
      // 无法读取或验证旧阵型时，按通常流程抽取。
    }
    if (formation === null) {
      loadFormation();
      return;
    }
    el("formation-status").textContent = "已恢复上次开局使用的阵型。";
    previewFormation();
    renderFormation();
  }

  async function loadFormation(file = null) {
    if (formationRequest) return;
    const token = Symbol();
    const seat = Number(el("seat").value);
    const action = file ? "导入 JQL" : "抽取阵型";
    formationRequest = token;
    formationSource = -1;
    setupError();
    el("formation-status").textContent = "正在" + action + "…";
    renderFormation();
    try {
      const body = { seat };
      if (file) {
        if (file.size !== 50) throw new Error("阵型文件应为 50 字节。");
        const bytes = new Uint8Array(await file.arrayBuffer());
        if (formationRequest !== token) return;
        body.jql = btoa(String.fromCharCode(...bytes));
        // 阵型的左右手随行棋顺序而定，导入后再改行棋顺序需要重新导入。
        body.direction = Number(el("direction").value);
      }
      const result = await request("/api/layouts", body);
      if (formationRequest !== token) return;
      formation = validateFormation(result.layout, seat);
      previewFormation();
      el("formation-status").textContent = file ? "已导入本席阵型。" : "已抽取本席阵型。";
    } catch (exception) {
      if (formationRequest !== token) return;
      el("formation-status").textContent =
        action +
        "失败。 " +
        exception.message +
        (formation ? " 可以继续使用已显示的阵型。" : " 可以重抽、导入或粘贴本席阵型。");
    } finally {
      if (formationRequest === token) {
        formationRequest = null;
        renderFormation();
      }
    }
  }

  function pasteFormation() {
    if (formationRequest) return;
    try {
      const value = JSON.parse(el("formation-json").value);
      const seat = Number(el("seat").value);
      formation = validateFormation(value, seat);
      previewFormation();
      formationSource = -1;
      setupError();
      el("formation-status").textContent = "已应用阵型。";
      renderFormation();
    } catch (exception) {
      setupError("无法应用阵型。 " + exception.message);
    }
  }

  function renderSetupMode() {
    const mode = el("setup-mode").value;
    const external = mode === "external";
    el("players").hidden = mode !== "live";
    el("setup-form").hidden = mode === "scenario";
    el("scenario-form").hidden = mode !== "scenario";
    el("seat-label").hidden = !external;
    el("manual-setup").hidden = !external;
    el("external-model-label").hidden = !external;
    el("temperature-label").hidden = mode !== "live";
    if (external && el("formation-editor").open) ensureFormation();
    renderStartButton();
  }

  function openingOptions() {
    const mode = el("setup-mode").value;
    const options = {
      mode,
      seat: Number(el("seat").value),
      first: Number(el("first-seat").value),
      direction: Number(el("direction").value),
      temperature: mode === "external" ? 1 : Number(el("temperature").value),
    };
    if (mode === "external") {
      options.layout = formation.slice();
      options.north_south = options.east_west = el("external-model").value;
    } else {
      options.players = players.values();
    }
    return options;
  }

  async function createGame(options, start = false, refresh = false) {
    const ticket = ++openingRequest;
    const opening =
      options.mode === "live"
        ? await openLiveGame("/api/games", options, refresh ? null : liveOpening, current)
        : null;
    const state = opening ? opening.state : await request("/api/games", options);
    if (ticket !== openingRequest) return;
    // 在预览的同一盘棋上开始时，局面没有变，已有的分析继续有效。
    const sameGame = state === current;
    playing = started = start;
    if (opening) liveOpening = opening;
    review = null;
    current = state;
    frames = [state];
    viewedPly = state.ply;
    setupPerspective(state);
    resetSelection();
    if (!sameGame) analyses.clear();
    render();
    analyze();
    schedule();
  }

  // 上传外部对局的复盘文件，服务端按裁判规则逐手核对后加入棋谱列表。
  async function importReplay(file) {
    const status = el("replay-status");
    const button = el("import-replay");
    button.disabled = true;
    status.textContent = "正在导入 " + file.name + "…";
    try {
      if (file.size > 32768) throw new Error("JGS 复盘文件不应超过 32 KiB。");
      const bytes = new Uint8Array(await file.arrayBuffer());
      let binary = "";
      for (const byte of bytes) binary += String.fromCharCode(byte);
      const { id, title } = await request("/api/scenarios", { name: file.name, jgs: btoa(binary) });
      const select = el("scenario-select");
      if (![...select.options].some((option) => option.value === id)) {
        select.add(new Option(title, id));
        config.scenarios.push({ id, title });
      }
      select.value = id;
      el("open-scenario").disabled = false;
      status.textContent = "已导入「" + title + "」。";
      await loadScenario(id, el("scenario-model").value);
    } catch (exception) {
      status.textContent = "导入失败。 " + exception.message;
    } finally {
      button.disabled = false;
    }
  }

  async function loadScenario(id, model) {
    const ticket = ++openingRequest;
    const { metadata, frames: recordedFrames } = await request("/api/scenarios/" + id);
    if (ticket !== openingRequest) return;
    playing = started = false;
    review = { metadata, model };
    frames = recordedFrames;
    current = frames.at(-1);
    viewedPly = metadata.target_ply;
    resetSelection();
    analyses.clear();
    setupPerspective(current);
    renderScenario(metadata);
    render();
    analyze();
  }

  el("setup-mode").addEventListener("change", () => {
    if (el("setup-mode").value === "external") {
      el("formation-editor").open = true;
    } else if (formationRequest) {
      formationRequest = null;
      el("formation-status").textContent = "";
      renderFormation();
    }
    ++openingRequest;
    renderSetupMode();
    if (el("setup-mode").value === "live" && current?.mode !== "live") {
      createGame(openingOptions()).catch(console.warn);
    } else if (el("setup-mode").value === "external" && formation) {
      previewFormation();
    }
  });
  el("seat").addEventListener("change", () => {
    formation = formationRequest = null;
    formationSource = -1;
    el("formation-json").value = "";
    el("formation-status").textContent = "";
    renderFormation();
    if (el("setup-mode").value !== "external") return;
    setupError();
    el("formation-editor").open = true;
    renderSetupMode();
  });
  el("formation-editor").addEventListener("toggle", () => {
    if (el("setup-mode").value === "external" && el("formation-editor").open) {
      ensureFormation();
    }
    renderStartButton();
  });
  // 换分析模型只重算分析：对局、所看的步数和棋谱都留在原处。
  function reanalyze() {
    analyses.clear();
    preview = pinned = null;
    render();
    analyze();
  }
  el("external-model").addEventListener("change", () => {
    if (current?.mode === "external" && !review) reanalyze();
  });
  el("scenario-model").addEventListener("change", () => {
    if (!review) return;
    review = { ...review, model: el("scenario-model").value };
    reanalyze();
  });
  el("import-formation").addEventListener("click", () => el("formation-file").click());
  el("formation-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    event.target.value = "";
    if (file && el("setup-mode").value === "external") loadFormation(file);
  });
  el("paste-formation").addEventListener("click", pasteFormation);
  el("scenario-answer").addEventListener("toggle", () => {
    if (review && !el("scenario-answer").open) {
      pinned = preview = null;
      renderBoard();
    }
  });
  el("import-replay").addEventListener("click", () => el("replay-file").click());
  el("replay-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    event.target.value = "";
    if (file) importReplay(file);
  });
  el("scenario-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = el("open-scenario");
    if (button.disabled) return;
    button.disabled = true;
    error();
    try {
      await loadScenario(el("scenario-select").value, el("scenario-model").value);
    } catch (exception) {
      console.warn(exception);
    } finally {
      button.disabled = false;
    }
  });
  bindOpeningButton(async (refresh) => {
    startingGame = true;
    clearTimeout(turnTimer);
    closeMoveReport();
    renderStartButton();
    try {
      if (refresh && el("setup-mode").value === "external") await loadFormation();
      await createGame(openingOptions(), false, refresh);
    } catch (exception) {
      error(exception.message);
    } finally {
      startingGame = false;
      renderStartButton();
      schedule();
    }
  });
  el("setup-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    renderStartButton();
    const start = el("start");
    if (start.disabled) return;
    if (started && !current.done) {
      playing = !playing;
      if (playing) viewedPly = current.ply;
      clearTimeout(turnTimer);
      closeMoveReport();
      resetSelection();
      render();
      analyze();
      schedule();
      return;
    }
    startingGame = true;
    renderStartButton();
    error();
    setupError();
    try {
      const options = openingOptions();
      await createGame(options, true);
      if (options.mode === "external") keepFormation(options.layout);
    } catch (exception) {
      error(exception.message);
    } finally {
      startingGame = false;
      renderStartButton();
    }
  });
  el("cancel-move-report").addEventListener("click", () => closeMoveReport(true));
  el("supplement-flag").addEventListener("click", supplementFlag);
  el("supplement-result").addEventListener("click", supplementResult);
  document.addEventListener("pointerdown", (event) => {
    if (
      reportAnchor >= 0 &&
      !busy &&
      !el("move-report").contains(event.target) &&
      !event.target.closest("#supplement-flag, #supplement-result")
    ) {
      closeMoveReport();
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && reportAnchor >= 0 && !busy) closeMoveReport(true);
  });
  window.addEventListener("resize", () => {
    positionMoveReport();
  });
  bindAnalysisToggle(() => {
    preview = pinned = null;
    if (current) {
      render();
      analyze();
    }
  });
  bindCandidateOverlay((visible) => {
    if (!visible) preview = pinned = null;
    if (visible && analyses.get(viewedPly)?.error) analyses.delete(viewedPly);
    renderAnalysis();
    renderBoard();
    analyze();
  }, renderBoard);
  el("close-piece").addEventListener("click", () => {
    inspected = -1;
    renderPiece();
  });
  el("perspective").addEventListener("change", () => {
    closeMoveReport();
    resetSelection();
    render();
    analyze();
  });
  el("undo").addEventListener("click", () => apply("undo"));
  el("pass").addEventListener("click", () => apply("pass"));
  el("resign").addEventListener("click", chooseResignation);

  try {
    config = await request("/api/config");
    topology = routeTopology(config.board);
    if (
      config.external_play === true &&
      Array.isArray(config.deployment_cells) &&
      Array.isArray(config.kind_counts)
    ) {
      const manualOption = el("setup-mode").querySelector('[value="external"]');
      manualOption.hidden = manualOption.disabled = false;
      buildFormation();
    }
    players = playerSettings(seats, config.models);
    el("players").onchange = () => {
      setDefaultView(preferredView(players.values()));
      render();
    };
    observer = config.models.filter((m) => !["strong", "random"].includes(m.id)).at(-1)?.id;
    function addOption(model) {
      for (const id of ["external-model", "scenario-model"])
        el(id).add(new Option(model.label, model.id));
    }
    config.models.forEach(addOption);
    bindModelPicker(config.models, (model) => {
      config.models.push(model);
      observer = model.id;
      players.add(model);
      addOption(model);
      el("external-model").value = el("scenario-model").value = model.id;
      // 新模型随即成为分析模型；下拉框换了，面板里的分析也要跟着换。
      if (review) {
        review = { ...review, model: model.id };
        reanalyze();
      } else if (current?.mode === "external") {
        reanalyze();
      } else if (current) {
        for (const ply of analyses.keys()) {
          const frame = frames[ply];
          if (frame?.players?.[frame.turn]?.human) analyses.delete(ply);
        }
        renderAnalysis();
        analyze();
      }
    });
    const scenarios = config.scenarios ?? [];
    // 没有预载棋谱时仍可进入「局面复盘」上传 JGS。
    el("open-scenario").disabled = !scenarios.length;
    el("setup-mode").querySelector('[value="external"]').disabled = !config.external_play;
    for (const { id, title } of scenarios) el("scenario-select").add(new Option(title, id));
    renderSetupMode();
    bindPieceDrag(
      (src) =>
        canMove() && !busy && current.legal.some((a) => !isPassAction(a) && unpack(a)[0] === src),
      (src) => {
        selected = src;
        renderBoard();
      },
      (src, dst) => chooseMove(src * points.length + dst),
    );
    const requested = new URLSearchParams(location.search).get("scenario");
    startingGame = true;
    renderStartButton();
    if (scenarios.some(({ id }) => id === requested)) {
      el("setup-mode").value = "scenario";
      el("scenario-select").value = requested;
      renderSetupMode();
      await loadScenario(requested, config.models[0].id);
    } else {
      const options = openingOptions();
      await createGame(options);
    }
  } catch (exception) {
    console.warn(exception);
  } finally {
    startingGame = false;
    renderStartButton();
  }
}

async function startTwoDark() {
  const theme = getComputedStyle(document.documentElement);
  const seatColors = [0, 1].map((seat) => theme.getPropertyValue("--seat-" + seat).trim());
  const sideNames = ["红", "黑"];
  const sideIndex = (side) => (side === 1 ? 0 : 1);
  const sideName = (side) => sideNames[sideIndex(side)] + "方";
  let gameId = "",
    liveOpening,
    players,
    config;
  const manual = (op, data = {}) => request("/api/two-dark/" + op, data);
  const api = (op, data = {}) => manual(gameId ? gameId + "/" + op : op, data);
  const currentPlayer = () => live?.players?.[sideIndex(live.current_player)];
  function canPlay() {
    return (
      (mode === "setup" ? !started : playing) &&
      state &&
      state === live &&
      !state.done &&
      !busy &&
      !seeking &&
      currentPlayer()?.human !== false
    );
  }
  function viewer() {
    const choice = el("perspective").value;
    if (!state.players) return state.my_side;
    return choice === "actor" ? state.current_player : choice === "1" ? -1 : 1;
  }
  function schedule() {
    const ready = live && live === state && !live.done && !busy && !seeking;
    scheduleModelTurn(ready, currentPlayer(), () => change("advance", { ply: live.ply }));
  }
  const showHistory = moveHistory(seek);
  let evaluations = new WeakMap();
  let seeking = false;
  let live,
    state,
    selectedFrom = null,
    pending = null;
  let mode = "play",
    busy = false,
    navigation = 0,
    preview = null;
  let analysisPosition,
    suggestions = [];

  function moveText(from, to) {
    const cell = (n) => Math.floor(n / 5) + 1 + "·" + ((n % 5) + 1);
    return cell(from) + " → " + cell(to);
  }

  async function seek(ply) {
    if (!live || (playing && !live.done) || busy || mode === "setup" || el("combat-dialog").open)
      return;
    const ticket = ++navigation;
    seeking = true;
    clearTimeout(turnTimer);
    try {
      const frame = ply === live.ply ? live : await api("position", { ply });
      if (ticket !== navigation) return;
      state = frame;
      selectedFrom = preview = null;
      render();
    } catch (exception) {
      if (ticket === navigation) error(exception.message);
    } finally {
      if (ticket === navigation) {
        seeking = false;
        schedule();
      }
    }
  }

  async function mutate(op, data = {}) {
    if (busy) throw new Error("请等待当前操作完成。");
    busy = true;
    renderMatchButton(true);
    ++navigation;
    try {
      const frame = await api(op, data);
      live = state = frame;
      selectedFrom = preview = null;
    } finally {
      busy = false;
      renderMatchButton(false, live?.done);
    }
  }

  function point(index) {
    const col = index % 5,
      row = Math.floor(index / 5);
    return [0.5 + (viewer() === 1 ? col : 4 - col), 0.5 + (viewer() === 1 ? 11 - row : row)];
  }

  // 棋盘按本席旋转，按钮、棋格和候选箭头使用同一套坐标。
  function layer(id) {
    const canvas = el(id),
      ctx = canvas.getContext("2d");
    ctx.setTransform(canvas.width / 5, 0, 0, canvas.height / 12, 0, 0);
    ctx.clearRect(0, 0, 5, 12);
    return ctx;
  }

  function visibleFace(position, cell) {
    return position.players
      ? el("perspective").value === "public" || cell.owner === sideIndex(viewer()) || cell.revealed
        ? cell.face
        : ""
      : cell.hidden
        ? ""
        : cell.label;
  }

  let boardSide;
  let buttons;
  function orientBoard() {
    const side = viewer();
    if (side === boardSide) return;
    boardSide = side;
    // 两种朝向共享棋格按钮，只有翻转棋盘时才重画铁路与地形。
    const ctx = layer("map");
    function line(a, b, color, width) {
      ctx.beginPath();
      ctx.moveTo(...point(a));
      ctx.lineTo(...point(b));
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.stroke();
    }
    const cells = state.cells;
    for (const { position: i, col, row, terrain } of cells) {
      // 行营画斜线，两处山界留空；合法走法由裁判返回。
      const adjacent = [];
      if (col < 4) adjacent.push(i + 1);
      if (row < 11 && !(row === 5 && (col === 1 || col === 3))) adjacent.push(i + 5);
      for (const j of adjacent) {
        const rail = terrain === 1 && cells[j].terrain === 1;
        line(i, j, rail ? "#777964" : "#bcae90", rail ? 0.058 : 0.025);
        if (rail) line(i, j, "#f4ead6", 0.018);
      }
      if (terrain === 2) for (const offset of [-6, -4, 4, 6]) line(i, i + offset, "#bcae90", 0.025);
    }
    buttons ??= createBoardCells(cells.length, cellClick);
    for (const cell of cells) {
      const i = cell.position,
        [x, y] = point(i);
      ctx.fillStyle = cell.terrain === 2 ? "#c7d0b1" : cell.terrain === 3 ? "#d4bd8f" : "#f9efdc";
      ctx.strokeStyle = "#8b8068";
      ctx.lineWidth = 0.025;
      ctx.beginPath();
      if (cell.terrain === 2) ctx.ellipse(x, y, 0.23, 0.34, 0, 0, 2 * Math.PI);
      else ctx.roundRect(x - 0.24, y - 0.18, 0.48, 0.36, 0.04);
      ctx.fill();
      ctx.stroke();

      const button = buttons[i];
      button.style.left = x * 20 + "%";
      button.style.top = (y / 12) * 100 + "%";
    }
  }

  function drawBoard() {
    orientBoard();
    for (const cell of state.cells) {
      const i = cell.position;
      const button = buttons[i];
      button.dataset.owner = cell.owner ?? -1;
      const face = visibleFace(state, cell);
      button.dataset.concealed = cell.owner !== null && !face;
      button.dataset.moved = cell.moved;
      button.dataset.selected = i === selectedFrom;
      button.dataset.target =
        mode === "play" &&
        selectedFrom !== null &&
        state.legal_actions.includes(selectedFrom * 60 + i);
      button.textContent = face;
      button.title =
        cell.row +
        1 +
        "·" +
        (cell.col + 1) +
        " " +
        cell.terrain_name +
        " " +
        cell.owner_name +
        (face || (cell.owner === null ? "" : "暗子"));
      button.setAttribute("aria-label", button.title);
    }
    drawArrows();
  }

  function drawArrows() {
    const ctx = layer("candidate-map");
    function arrow(move, actor, opacity) {
      const [x, y] = point(move.from),
        [u, v] = point(move.to);
      const angle = Math.atan2(v - y, u - x);
      const dx = Math.cos(angle),
        dy = Math.sin(angle);
      const tipX = u - 0.31 * dx,
        tipY = v - 0.31 * dy;
      ctx.globalAlpha = opacity;
      ctx.strokeStyle = ctx.fillStyle = seatColors[sideIndex(actor)];
      ctx.lineWidth = opacity === 1 ? 0.055 : 0.085;
      ctx.beginPath();
      ctx.moveTo(x + 0.28 * dx, y + 0.28 * dy);
      ctx.lineTo(tipX, tipY);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(tipX, tipY);
      const headAngle = opacity === 1 ? 0.42 : 0.58;
      for (const delta of [-headAngle, headAngle]) {
        ctx.lineTo(tipX - 0.24 * Math.cos(angle + delta), tipY - 0.24 * Math.sin(angle + delta));
      }
      ctx.fill();
    }
    const last = state?.history.at(-1);
    if (last) arrow(last, last.actor, 1);
    const moves = preview
      ? [preview]
      : el("move-overlay").checked
        ? suggestions.slice(0, el("move-count").valueAsNumber)
        : [];
    for (const move of moves) {
      arrow(move, state.current_player, preview ? 0.72 : 0.28 + 0.38 * Math.sqrt(move.probability));
    }
    ctx.globalAlpha = 1;
  }

  async function analyze(position) {
    if (!analysisEnabled) return;
    analysisPosition = position;
    suggestions = [];
    preview = null;
    if (position?.done) return;

    showValue(null);
    el("policy").hidden = true;
    el("analysis-status").hidden = false;
    const model = config.two_model;
    const message = !position
      ? "完成布阵后查看。"
      : position.players?.[sideIndex(position.current_player)]?.human && !model
        ? "添加模型后可查看分析。"
        : position.current_player !== position.my_side
          ? "轮到己方时可查看候选走法。"
          : position.model_error;
    el("analysis-status").textContent = message || "正在分析…";
    if (message) return;
    try {
      const result =
        evaluations.get(position) ||
        (await api("suggest", { ply: position.ply, count: 10, model }));
      if (!analysisEnabled || analysisPosition !== position || model !== config.two_model) return;
      if (!result.available) throw new Error(result.reason);
      evaluations.set(position, result);
      const value = result.value;
      showValue(value ? [value.win, value.draw, value.loss] : null);
      suggestions = result.suggestions;
      el("policy").hidden = false;
      el("analysis-status").hidden = true;
      showCandidates(
        suggestions.map((move) => {
          const face = visibleFace(position, position.cells[move.from]);
          const piece = names[glyphs.indexOf(face)] ?? "暗子";
          return candidateRow(
            piece + "：" + moveText(move.from, move.to),
            move.probability,
            (hover) => {
              preview = hover ? move : null;
              drawArrows();
            },
          );
        }),
      );
      drawArrows();
    } catch (exception) {
      if (analysisPosition === position) el("analysis-status").textContent = exception.message;
    }
  }

  function render() {
    if (!state) return;
    renderMatchButton(busy, live.done);
    error();
    const editing = mode === "setup",
      current = state === live;
    const observation = editing ? null : state;
    renderAnalysisControls(state.done);
    if (observation !== analysisPosition) analyze(observation);
    el("edit-layout").hidden = started || !current || !state.setup_editable;
    el("edit-layout").textContent = editing ? "完成布阵" : "编辑布阵";
    el("undo").hidden = !playing || Boolean(state.players) || !current || !state.ply;
    el("export-record").hidden = Boolean(state.players);
    el("undo").disabled = busy;
    const side = state.done ? state.winner : state.current_player;
    showMatchStatus(state.done, side ? [sideIndex(side)] : [], sideNames, seatColors);
    const players = state.players?.map((p) =>
      p.human
        ? "真人"
        : (config.two_models.find((m) => m.id === p.model)?.label ??
          (p.model === "strong" ? "强启发式" : "随机策略")),
    );
    el("team-a").textContent = players?.[0] ?? (state.my_side === 1 ? "我方" : "对手");
    el("team-b").textContent = players?.[1] ?? (state.my_side === -1 ? "我方" : "对手");
    el("two-layout").disabled = started && !live.done;
    el("mySide").value = live.my_side;
    const layout = el("two-layout");
    if (layout.dataset.initial !== live.my_setup || playing) {
      layout.value = layout.dataset.initial = live.my_setup;
    }
    if (!gameId && layout.value.trim() && layout.value.trim() !== live.my_setup)
      el("start").disabled = true;
    const view = state.players && el("perspective").value === "public" ? "public" : viewer();
    showHistory(live, live.ply, state.ply, view, !playing || live.done, (ply) => {
      if (!ply) return ["开局"];
      const event = live.history[ply - 1];
      const visible = !state.players || view === "public" || event.actor === view || event.revealed;
      const piece = (visible && names[glyphs.indexOf(event.piece)]) || "暗子";
      return [
        sideName(event.actor) + " · " + piece + "：" + moveText(event.from, event.to),
        event.result_name,
      ];
    });
    drawBoard();
  }

  async function cellClick(position) {
    error("");
    if (!canPlay()) return;
    if (mode === "setup") {
      const cell = state.cells[position];
      const myOwner = sideIndex(state.my_side);
      if (cell.owner !== myOwner || cell.type === null) {
        return;
      }
      if (selectedFrom === null || selectedFrom === position) {
        selectedFrom = selectedFrom === position ? null : position;
        render();
        return;
      }
      try {
        await mutate("swap", { from: selectedFrom, to: position });
        render();
      } catch (exception) {
        selectedFrom = null;
        render();
        error(exception.message);
      }
      return;
    }
    if (selectedFrom === null) {
      const cell = state.cells[position];
      const currentOwner = sideIndex(state.current_player);
      const manualOpponent = state.current_player !== state.my_side && cell.owner === currentOwner;
      if (!cell.legal_source && !manualOpponent) {
        return;
      }
      selectedFrom = position;
      render();
      return;
    }
    if (position === selectedFrom) {
      selectedFrom = null;
      render();
      return;
    }
    if (
      state.current_player === state.my_side &&
      !state.legal_actions.includes(selectedFrom * 60 + position)
    ) {
      const sourceCell = state.cells[selectedFrom];
      error(
        sourceCell.type === 1
          ? "雷是固定棋子，不能行棋。布阵阶段只能在最后两排交换。"
          : "这个终点不是合法动作。",
      );
      return;
    }
    if (gameId) {
      await change("move", { action: selectedFrom * 60 + position, ply: state.ply });
      return;
    }
    pending = { from: selectedFrom, to: position };
    const target = state.cells[position];
    if (target.owner === null) {
      await commit(0);
    } else {
      el("modalMove").textContent =
        `${sideName(state.current_player)} ${moveText(selectedFrom, position)}`;
      el("combat-dialog").showModal();
    }
  }
  async function commit(result) {
    if (!canPlay() || !pending) return;
    try {
      const reveal = el("revealType").value;
      const terminal = el("terminal").checked;
      const terminalWinner = el("terminalWinner").value;
      const winner =
        !terminal || terminalWinner === "draw"
          ? null
          : terminalWinner === "attacker"
            ? state.current_player
            : -state.current_player;
      const flag_positions = {
        red: el("redFlagPosition").value === "" ? null : Number(el("redFlagPosition").value),
        black: el("blackFlagPosition").value === "" ? null : Number(el("blackFlagPosition").value),
      };
      await mutate("commit", {
        ...pending,
        ply: state.ply,
        result: Number(result),
        reveal_type: reveal === "" ? null : Number(reveal),
        engineer_revealed: el("engineerRevealed").checked,
        attacker_marshal: el("attackerMarshal").checked,
        defender_marshal: el("defenderMarshal").checked,
        flag_positions,
        terminal,
        winner,
      });
      selectedFrom = null;
      pending = null;
      el("combat-dialog").close();
      el("combat-form").reset();
      render();
    } catch (exception) {
      error(exception.message);
    }
  }

  el("edit-layout").onclick = () => {
    mode = mode === "setup" ? "play" : "setup";
    selectedFrom = null;
    render();
  };
  el("combat-dialog").onclose = () => {
    pending = selectedFrom = null;
    render();
  };
  el("cancelModal").onclick = () => el("combat-dialog").close();
  for (const button of document.querySelectorAll("[data-result]")) {
    button.onclick = () =>
      button.dataset.result === "0" ? el("combat-dialog").close() : commit(+button.dataset.result);
  }
  async function change(op, options = {}) {
    if (op !== "set-side" && (!playing || state !== live || seeking)) return;
    try {
      await mutate(op, options);
      mode = "play";
      render();
      schedule();
    } catch (exception) {
      error(exception.message);
    }
  }
  el("undo").onclick = () => change("undo");
  el("two-layout").oninput = () => {
    const draft = el("two-layout").value.trim();
    el("start").disabled = Boolean(draft && draft !== live?.my_setup);
  };
  el("mySide").onchange = async () => {
    await change("set-side", { my_side: +el("mySide").value });
    configureView();
  };
  el("export-record").onclick = async () => {
    try {
      const record = await api("export");
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(record, null, 2)], { type: "application/json" }),
      );
      const link = document.createElement("a");
      link.href = url;
      link.download = "deepjunqi-" + Date.now() + ".json";
      link.click();
      URL.revokeObjectURL(url);
    } catch (exception) {
      error(exception.message);
    }
  };
  el("move-overlay").disabled = false;
  bindAnalysisToggle(() => {
    analysisPosition = undefined;
    preview = null;
    suggestions = [];
    render();
  });
  bindCandidateOverlay(drawArrows, drawArrows);
  function configureView() {
    const select = el("perspective");
    for (const option of select.options) {
      const seat = option.value === "0" ? 1 : option.value === "1" ? -1 : 0;
      if (seat) option.textContent = sideName(seat);
      option.disabled = option.hidden = state.players
        ? !seat && !["actor", "public"].includes(option.value)
        : seat !== state.my_side;
    }
    setDefaultView(state.players ? preferredView(state.players) : state.my_side === 1 ? "0" : "1");
    el("perspective-label").hidden = false;
  }
  async function enterGame(start = false, opening = "keep") {
    if (busy) return;
    busy = true;
    renderMatchButton(true);
    clearTimeout(turnTimer);
    ++navigation;
    seeking = false;
    try {
      const external = el("setup-mode").value === "external";
      let next;
      if (external) {
        const layout = el("two-layout").value.trim();
        if (opening === "restart" || (start && live?.done)) {
          next = await manual("restart");
        } else if (opening === "refresh") {
          const side = live?.my_side ?? 1;
          const setup = { my_side: side, seed: Math.floor(Math.random() * 1e9) };
          if (layout && layout !== live?.my_setup)
            setup[side === 1 ? "red_setup" : "black_setup"] = layout;
          next = await manual("new", setup);
        } else {
          next = await manual("position");
        }
      } else if (start || opening !== "keep" || !liveOpening) {
        liveOpening = await openLiveGame(
          "/api/two-dark/live",
          {
            players: players.values(),
            temperature: Number(el("temperature").value),
            repetition_rule: el("two-repetition").value,
          },
          opening === "refresh" ? null : liveOpening,
          live,
        );
        next = liveOpening.state;
      } else {
        next = await manual(liveOpening.state.id + "/position");
      }
      playing = started = start;
      gameId = external ? "" : liveOpening.state.id;
      live = state = next;
      mode = "play";
      selectedFrom = preview = pending = null;
      el("players").hidden = external;
      el("two-record-settings").hidden = !external;
      el("temperature-label").hidden = external;
      el("two-repetition-label").hidden = external;
      el("two-model-label").hidden = !external || !config.two_models.length;
      configureView();
      render();
    } catch (exception) {
      if (live) el("setup-mode").value = gameId ? "live" : "external";
      error(exception.message);
    } finally {
      busy = false;
      renderMatchButton(false, live?.done);
      if (live) schedule();
    }
  }
  try {
    config = await request("/api/config");
    players = playerSettings(["红", "黑"], config.two_models);
    el("players").onchange = () => {
      setDefaultView(preferredView(players.values()));
      analysisPosition = undefined;
      render();
    };
    el("team-a-name").textContent = "红方";
    el("team-b-name").textContent = "黑方";
    const models = el("two-model");
    for (const model of config.two_models) models.add(new Option(model.label, model.id));
    models.value = config.two_model ?? "";
    el("start").type = "button";
    el("start").onclick = () => {
      if (busy) return;
      if (!started || live.done) return enterGame(true);
      playing = !playing;
      clearTimeout(turnTimer);
      if (playing) {
        ++navigation;
        seeking = false;
        state = live;
      }
      selectedFrom = preview = pending = null;
      mode = "play";
      render();
      schedule();
    };
    bindOpeningButton((refresh) => enterGame(false, refresh ? "refresh" : "restart"));
    el("setup-mode").onchange = () => enterGame(false);
    el("perspective").onchange = () => {
      analysisPosition = undefined;
      selectedFrom = preview = null;
      render();
    };
    bindModelPicker(config.two_models, (model) => {
      players.add(model);
      config.two_models.push(model);
      models.add(new Option(model.label, model.id));
      el("two-model-label").hidden = el("setup-mode").value !== "external";
      useModel(model.id);
    });
    await enterGame();
    bindPieceDrag(
      (src) =>
        canPlay() &&
        (mode === "setup"
          ? state.cells[src].owner === sideIndex(state.my_side)
          : state.cells[src].legal_source ||
            (!gameId && state.cells[src].owner === sideIndex(state.current_player))),
      (src) => {
        selectedFrom = src;
        drawBoard();
      },
      (_, dst) => cellClick(dst),
    );
    function useModel(id) {
      models.value = config.two_model = id;
      if (!live) return;
      evaluations = new WeakMap();
      if (gameId) {
        analyze(state);
        return;
      }
      const latest = { ...live, model_error: null };
      state = state === live ? latest : { ...state, model_error: null };
      live = latest;
      render();
    }
    models.onchange = async () => {
      try {
        await manual("select-model", { model: models.value });
        useModel(models.value);
      } catch (exception) {
        models.value = config.two_model;
        error(exception.message);
      }
    };
  } catch (exception) {
    console.warn(exception);
  }
}
