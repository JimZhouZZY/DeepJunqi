"use strict";

const el = (id) => document.getElementById(id);
const seats = ["北", "东", "南", "西"];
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
const terrain = ["兵站", "行营", "大本营", "中央铁路"];
const outcomes = ["移子", "进攻方存活", "防守方存活", "双亡"];
const teams = ["北南", "东西"];
const quietLimit = 70; // four-dark-v1
const displayedCandidateCount = 4;
const defaultDirection = -1;
const theme = getComputedStyle(document.documentElement);
const seatColors = seats.map((_, seat) => theme.getPropertyValue("--seat-" + seat).trim());
const percent = (n) => (100 * n).toFixed(1) + "%";
const roundedPercent = (n) => (n > 0 && n < 0.005 ? "<1%" : Math.round(100 * n) + "%");
const canvas = el("map");
const context = canvas.getContext("2d");
const candidateCanvas = el("candidate-map");
const candidatePen = candidateCanvas.getContext("2d");
const extent = 18;
const scale = canvas.width / extent;
const base = document.createElement("canvas");
base.width = base.height = canvas.width;

let config;
let points = [];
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
let playing = false;
let hints = false;
let moveOverlay = false;
let moveCount = displayedCandidateCount;
let timer = null;
let formation = null;
let formationSource = -1;
let formationRequest = null;
let startingGame = false;
let reportedAction = null;
const analyses = new Map();
const pending = new Set();

function span(value, className = "") {
  const node = document.createElement("span");
  node.className = className;
  node.textContent = value;
  return node;
}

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

function error(message = "") {
  el("error").hidden = !message;
  el("error").textContent = message;
}

// 所有服务请求使用同源 JSON，错误统一反馈到页面。
async function request(path, body) {
  const options =
    body === undefined
      ? {}
      : {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        };
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "请求失败（" + response.status + "）");
  }
  return payload;
}

// 棋盘连通关系来自裁判导出的拓扑；绘图坐标只用于展示。
function buildBoard(board) {
  points = board.coordinates.map(([x, y]) => [x + 1, y + 1]);
  const map = base.getContext("2d");
  map.scale(scale, scale);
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
    map.fillStyle = seatColors[side];
    map.globalAlpha = 0.08;
    map.fill();
    map.strokeStyle = seatColors[side];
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
    map.fillStyle = seatColors[side];
    map.font = '700 .53px "Songti SC", "PingFang SC", serif';
    map.fillText(seats[side] + "方", x, y);
  });

  buttons = points.map(([x, y], index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "cell";
    button.style.left = (100 * x) / extent + "%";
    button.style.top = (100 * y) / extent + "%";
    button.addEventListener("click", () => selectCell(index));
    return button;
  });
  el("cells").replaceChildren(...buttons);
  drawArrows();
}

const moveRouteTopology = new WeakMap();

function railBend(points, src, dst) {
  const sector = (cell) => Math.floor(cell / 30);
  // Only adjacent front corners of two neighboring sectors form curved edges.
  const bridge = (from, to) =>
    from % 30 === 4 && to % 30 === 0 && (sector(from) + 1) % 4 === sector(to);
  if (src >= 120 || dst >= 120 || (!bridge(src, dst) && !bridge(dst, src))) return null;
  const corner = src % 30 === 4 ? src : dst;
  const [x, y] = points[corner];
  const [nx, ny] = points[corner === src ? dst : src];
  return sector(corner) % 2 ? [nx, y] : [x, ny];
}

function routeTopology(board) {
  if (moveRouteTopology.has(board)) return moveRouteTopology.get(board);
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
  const topology = { rails, roads, continues };
  moveRouteTopology.set(board, topology);
  return topology;
}

// 对合法动作重建一条可展示的铁路路径，不据此判定走法是否合法。
function moveRoute(board, cells, src, dst) {
  const { rails, roads, continues } = routeTopology(board);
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
  return moveRoute(config.board, frame.cells, src, dst) ?? [src, dst];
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
      Math.min(pieceHalfWidth / Math.abs(direction.ux), pieceHalfHeight / Math.abs(direction.uy)) +
      0.024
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
  const headWidth = Math.min(0.12, headLength * 0.6 + 0.022) * weight;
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
  if (moves.length) drawCandidates(frame, moves);
  else if (last) {
    const before = frames[viewedPly - 1];
    const action = last[1] * points.length + last[2];
    const route = moveWaypoints(before ?? frame, action);
    drawCandidate(
      {
        ...candidatePath(route, frame.cells),
        color: seatColors[last[0]],
        opacity: 0.8,
        weight: 0.8,
      },
      context,
    );
  }
}

function isLive() {
  return current && viewedPly === current.ply;
}

function canMove() {
  return (
    isLive() &&
    !current.done &&
    (current.mode === "external" || (current.mode === "human" && current.turn === current.seat))
  );
}

function canAskForHints() {
  return canMove() && (current.mode !== "external" || current.turn === current.seat);
}

function overlayMoves() {
  if (!moveOverlay) return [];
  const frame = frames[viewedPly];
  if (frame.done || (!frame.perspectives && frame.turn !== frame.seat)) return [];
  return analyses.get(viewedPly)?.moves?.slice(0, moveCount) ?? [];
}

function candidateStrength(probability) {
  // Use a fixed scale and expand the differences between small probabilities.
  return probability ** 0.45;
}

// 切换视角只影响展示，模型仍读取该步行棋方自己的观测。
function visibleKind(frame, index) {
  const [, owner, own, publicKind] = frame.cells[index];
  const choice = el("perspective").value;
  let kind = own;
  if (frame.perspectives && choice !== "public") {
    const viewer = choice === "actor" ? frame.turn : choice === "referee" ? owner : Number(choice);
    kind = frame.perspectives?.[viewer]?.kinds[index] ?? -1;
  }
  return kind >= 0 ? kind : publicKind;
}

function visibleSupport(frame, index) {
  if (!frame.perspectives) return frame.support[index];
  const choice = el("perspective").value;
  if (choice === "public" || choice === "referee") return 0;
  const viewer = choice === "actor" ? frame.turn : Number(choice);
  return frame.perspectives?.[viewer]?.support[index] ?? 0;
}

function chooseMove(action) {
  if (!canMove() || busy || !current.legal.includes(action)) return;
  if (current.mode === "external") openMoveReport(action);
  else apply("move", { action });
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
    const isSource = current.legal.some((id) => unpack(id)[0] === index);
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
  const sourceMoves = canMove() ? current.legal : [];
  const sources = new Set(sourceMoves.map((id) => unpack(id)[0]));
  const destinations = new Set(
    sourceMoves
      .map(unpack)
      .filter(([src]) => src === selected)
      .map(([, dst]) => dst),
  );
  const moves = overlayMoves();
  const analysis = analyses.get(viewedPly);
  const analysisMoves = analysis?.moves ?? [];
  const candidate = preview ?? pinned;
  const [origin, destination] = candidate === null ? [] : unpack(candidate);
  const shown = moves.slice();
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
    if (shown.length === moveCount) shown.pop();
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
      opacity: 0.36 + 0.64 * strength,
      weight: 0.65 + 0.35 * strength,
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
    row.dataset.onBoard = moveOverlay && index !== -1;
    row.dataset.previewed = action === candidate;
    row.style.setProperty("--move-strength", 100 * (drawn[index]?.opacity ?? 1) + "%");
  }
  el("move-count-value").value =
    moveCount +
    " 条" +
    (moves.length > 0 && moves.length < moveCount ? "（本局面 " + moves.length + " 条）" : "");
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
        "。按当前视角可推断的棋种：" + names.filter((_, rank) => support & (1 << rank)).join("、");
    }
  }
  el("piece-text").textContent = label;
}

function renderControls() {
  const frame = frames[viewedPly];
  const live = isLive();
  const watching = current.mode === "watch";
  const external = current.mode === "external";
  const direction = current.direction === -1 ? " · 逆时针" : current.direction === 1 ? " · 顺时针" : "";
  const playerTurn = canMove();
  const turn = frame.turn;
  const playingNow = playing && (Boolean(review) || live);
  document.documentElement.style.setProperty("--actor-color", seatColors[turn] ?? "#7c7569");
  el("board-view").hidden = Boolean(frame.perspectives);
  el("board-view").textContent = (external ? "本席 · " : "") + seats[current.seat] + "方视角";
  el("perspective-label").hidden = !frame.perspectives;
  el("turn").textContent = frame.done
    ? frame.winner >= 0
      ? teams[frame.winner] + "队胜"
      : "和棋"
    : seats[turn] + "方行棋" + direction + (!external && playerTurn ? " · 轮到你" : "");
  const partner = el("partner-dot");
  const turnDot = el("turn-dot");
  turnDot.hidden = frame.done && frame.winner < 0;
  turnDot.dataset.seat = frame.done ? frame.winner : turn;
  partner.hidden = !frame.done || frame.winner < 0;
  partner.dataset.seat = frame.winner + 2;

  el("position").textContent = "第 " + viewedPly + " / " + current.ply + " 步";
  el("timeline").max = current.ply;
  el("timeline").value = viewedPly;
  el("timeline").disabled = current.ply === 0;
  el("return-live").hidden = live || Boolean(review);
  el("previous").disabled = viewedPly === 0;
  el("next").disabled = review
    ? live || playingNow
    : live && (!watching || busy || frame.done || playingNow);
  el("undo").hidden = !external;
  el("undo").disabled = !external || !live || current.ply === 0 || busy;
  el("play").hidden = !watching;
  el("play").disabled = review ? current.ply === 0 : !live || frame.done || (busy && !playingNow);
  el("play").setAttribute("aria-pressed", String(playingNow));
  el("play").textContent = playingNow ? "Ⅱ 暂停" : "▶ 播放";
  el("speed-label").hidden = !watching;
  el("move-overlay").disabled = false;
  el("move-overlay").checked = moveOverlay;
  el("move-count-option").hidden = !moveOverlay;
  el("board-hint").hidden = watching;
  el("board-hint").textContent = !live
    ? "正在回看"
    : frame.done
      ? "对局结束"
      : playerTurn
        ? selected < 0
          ? external
            ? "选择行棋方的棋子"
            : "选择己方棋子"
          : "选择高亮落点"
        : "模型正在行棋…";
  el("quiet").textContent =
    "实际无交战 " +
    frame.quiet +
    (external ? "" : " / " + quietLimit) +
    " 步 · 模型观测 " +
    frame.quiet_observed.toFixed(1) +
    " 步";
}

function renderHistory() {
  const log = el("history");
  const previousScroll = log.scrollTop;
  if (current.ply === 0) {
    log.replaceChildren(span("尚未走子", "muted"));
    return;
  }
  const items = [];
  const from = review ? 0 : Math.max(0, current.ply - 32);
  for (let ply = current.ply; ply > from; ply--) {
    const entry = frames[ply]?.history.at(-1);
    if (!entry) continue;
    const [actor, src, dst, outcome] = entry;
    const button = document.createElement("button");
    button.type = "button";
    if (ply === viewedPly) button.setAttribute("aria-current", "step");
    button.append(
      span(String(ply), "muted numbers"),
      span(seats[actor] + " · " + coordinates(src) + " → " + coordinates(dst)),
      span(outcomes[outcome], "muted"),
    );
    button.addEventListener("click", () => seek(ply));
    items.push(button);
  }
  log.replaceChildren(...items);
  if (review) {
    log.scrollTop = previousScroll;
    const active = log.querySelector('[aria-current="step"]');
    if (active) {
      const outer = log.getBoundingClientRect();
      const inner = active.getBoundingClientRect();
      if (inner.top < outer.top) log.scrollTop += inner.top - outer.top;
      if (inner.bottom > outer.bottom) log.scrollTop += inner.bottom - outer.bottom;
    }
  }
}

function modelLabel(id) {
  return config.models.find((model) => model.id === id)?.label || id;
}

function renderMatchup() {
  el("matchup").hidden = Boolean(review);
  el("scenario-panel").hidden = !review;
  el("scenario-mode").setAttribute("aria-pressed", String(Boolean(review)));
  el("watch-mode").setAttribute("aria-pressed", String(!review && current.mode === "watch"));
  el("human-mode").setAttribute("aria-pressed", String(current.mode === "human"));
  el("manual-mode").setAttribute("aria-pressed", String(current.mode === "external"));
  const external = current.mode === "external";
  el("match-title").textContent = external ? "本席分析模型" : "对阵";
  el("team-a-display").hidden = external && current.seat % 2 !== 0;
  el("team-b-display").hidden = external && current.seat % 2 !== 1;
  if (review) return;
  for (const [id, team, seatsOnTeam] of [
    ["team-a", current.north_south, [0, 2]],
    ["team-b", current.east_west, [1, 3]],
  ]) {
    const ownTeam = current.mode === "human" && seatsOnTeam.includes(current.seat);
    el(id).textContent = ownTeam ? "你 + " + modelLabel(team) : modelLabel(team);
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
  el("scenario-target").textContent = "跳到关键局面（第 " + target + " 步后）";
  const marker = (text, help, handler) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    if (help) button.title = help;
    button.addEventListener("click", handler);
    return button;
  };
  const highlights = el("scenario-highlights");
  highlights.replaceChildren(
    ...metadata.highlights.map(({ ply, label, detail }) =>
      marker("第 " + ply + " 步 · " + label, detail, () => seek(ply)),
    ),
  );
  highlights.hidden = metadata.highlights.length === 0;
  const answer = el("scenario-answer");
  answer.open = false;
  answer.hidden = !metadata.answer && metadata.expected_actions.length === 0;
  const expected = el("scenario-expected");
  expected.replaceChildren(
    ...metadata.expected_actions.map((action) => {
      const [src, dst] = unpack(action);
      const button = marker(
        coordinates(src) + " → " + coordinates(dst),
        "在关键局面预览参考走法",
        () => {
          if (viewedPly !== target) seek(target);
          pinned = pinned === action ? null : action;
          renderBoard();
        },
      );
      button.dataset.action = action;
      button.dataset.label = button.textContent;
      return button;
    }),
  );
  expected.hidden = metadata.expected_actions.length === 0;
}

function quietObservationAt(actual, alpha) {
  return alpha === 1 ? actual : quietLimit * (1 - (1 - actual / quietLimit) ** alpha);
}

function renderQuietCurve(alpha, actual, observed) {
  const plot = el("quiet-curve");
  const width = plot.clientWidth;
  const height = plot.clientHeight;
  if (!width || !height) return;
  const density = window.devicePixelRatio || 1;
  plot.width = Math.round(width * density);
  plot.height = Math.round(height * density);
  const pen = plot.getContext("2d");
  pen.scale(density, density);

  const left = 24,
    right = width - 14,
    bottom = height - 30,
    top = 23;
  const x = (value) => left + (value / quietLimit) * (right - left);
  const y = (value) => bottom - (value / quietLimit) * (bottom - top);
  const segment = (x0, y0, x1, y1) => {
    pen.beginPath();
    pen.moveTo(x0, y0);
    pen.lineTo(x1, y1);
    pen.stroke();
  };

  pen.font = "11px system-ui, sans-serif";
  pen.fillStyle = "#626b64";
  pen.textAlign = "left";
  pen.fillText("模型观测步数", left, 12);
  pen.textAlign = "right";
  pen.fillText(String(quietLimit), left - 5, top + 4);
  pen.fillText("实际无交战步数", right, height - 2);
  pen.textAlign = "center";
  pen.fillText("0", left, bottom + 14);
  pen.fillText(String(quietLimit), right, bottom + 14);

  pen.strokeStyle = "#c9cec4";
  segment(left, top, left, bottom);
  segment(left, bottom, right, bottom);
  pen.strokeStyle = "#858c83";
  pen.setLineDash([4, 4]);
  segment(left, bottom, right, top);
  pen.setLineDash([]);

  // At α=1 the observed curve and the dashed identity line coincide.
  if (alpha !== 1) {
    pen.strokeStyle = "#32746a";
    pen.lineWidth = 2;
    pen.beginPath();
    pen.moveTo(left, bottom);
    for (let count = 1; count <= quietLimit; count++) {
      pen.lineTo(x(count), y(quietObservationAt(count, alpha)));
    }
    pen.stroke();
  }
  const pointX = x(actual),
    pointY = y(observed);
  pen.strokeStyle = "#8da89a";
  pen.lineWidth = 1;
  if (actual > 0) {
    pen.setLineDash([2, 3]);
    segment(left, pointY, pointX, pointY);
    segment(pointX, pointY, pointX, bottom);
    pen.setLineDash([]);
  }
  pen.fillStyle = "#32746a";
  pen.strokeStyle = "#fffdf8";
  pen.beginPath();
  pen.arc(pointX, pointY, 4, 0, 2 * Math.PI);
  pen.fill();
  pen.stroke();
}

function renderSetupQuiet() {
  const alpha = el("setup-quiet-alpha").valueAsNumber;
  const actual = quietLimit / 2;
  const observed = quietObservationAt(actual, alpha);
  el("setup-quiet-alpha-value").value = alpha.toFixed(1);
  el("quiet-example").textContent =
    "实际 " + actual + " 步时，模型观测 " + observed.toFixed(1) + " 步";
  renderQuietCurve(alpha, actual, observed);
}

function policyButton(move, frame) {
  const [src, dst] = unpack(move.action);
  const adoptable = canMove() && current.legal.includes(move.action);
  const button = document.createElement("button");
  button.type = "button";
  button.className = "policy-move";
  button.dataset.action = move.action;
  button.style.setProperty("--mass", percent(move.probability));
  if (adoptable) button.title = current.mode === "external" ? "填写线上战果" : "采纳此走法";
  else button.setAttribute("aria-pressed", String(pinned === move.action));
  button.append(
    span(coordinates(src) + " → " + coordinates(dst)),
    span(roundedPercent(move.probability), "numbers"),
  );
  const showPreview = (action) => {
    if (frames[viewedPly] !== frame) return;
    preview = action;
    renderBoard();
  };
  button.addEventListener("pointerenter", () => showPreview(move.action));
  button.addEventListener("pointerleave", () => showPreview(null));
  button.addEventListener("focus", () => showPreview(move.action));
  button.addEventListener("blur", () => showPreview(null));
  button.addEventListener("click", () => {
    if (frames[viewedPly] !== frame) return;
    if (adoptable) {
      chooseMove(move.action);
      return;
    }
    pinned = pinned === move.action ? null : move.action;
    document.querySelectorAll(".policy-move").forEach((item) => {
      item.setAttribute("aria-pressed", String(Number(item.dataset.action) === pinned));
    });
    renderBoard();
  });
  return button;
}

function renderAnalysis() {
  const frame = frames[viewedPly];
  const result = analyses.get(viewedPly);
  const live = isLive();
  const canAsk = canAskForHints();
  const want = !frame.done && (frame.mode === "watch" || (canAsk && hints));
  el("request-analysis").hidden = !canAsk;
  el("request-analysis").textContent = hints ? "隐藏候选列表" : "显示候选列表";
  const status = el("analysis-status");
  const data = frame.mode !== "watch" && !hints ? undefined : result;
  const available = data && !data.error;
  status.hidden = Boolean(available);
  el("analysis-seat").textContent = available
    ? seats[data.seat] + "方估计"
    : review && !frame.done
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
      button.textContent = button.dataset.label;
      if (move) {
        const probability =
          move.probability > 0 && move.probability < 0.0005 ? "<0.1%" : percent(move.probability);
        button.textContent += " · " + probability + " · 第 " + move.rank + " 位";
      }
    }
  }
  el("policy").hidden = !available;
  el("value-box").hidden = !available || (!data.value && data.expected_value == null);
  if (!available) {
    status.textContent =
      data?.error ||
      (frame.done
        ? "对局已结束。"
        : !live && !review
          ? "这一步没有保存分析。"
          : want
            ? "正在计算…"
            : canAsk
              ? "可以查看当前席位的模型建议。"
              : "轮到你时可查看提示。");
    return;
  }

  const values = data.value;
  el("value-score").textContent =
    data.expected_value == null
      ? ""
      : (data.expected_value > 0 ? "+" : "") + data.expected_value.toFixed(2);
  el("value-bar").hidden = !values;
  el("value-labels").hidden = !values;
  if (values) {
    const tags = ["胜", "和", "负"];
    el("value-labels").replaceChildren(
      ...values.map((value, i) => span(tags[i] + " " + percent(value))),
    );
    [...el("value-bar").children].forEach((bar, i) => {
      bar.style.width = percent(values[i]);
    });
  }
  el("policy-instruction").textContent = canAsk
    ? current.mode === "external"
      ? "点击填写战果"
      : "点击采纳"
    : "策略概率";
  const moves = data.moves.map((move) => policyButton(move, frame));
  el("policy-moves").replaceChildren(...moves.slice(0, displayedCandidateCount));
  el("extra-moves").replaceChildren(...moves.slice(displayedCandidateCount));
  el("more-moves").hidden = moves.length <= displayedCandidateCount;
  const recorded = el("recorded-move");
  recorded.hidden = !data.recorded_move;
  if (data.recorded_move) {
    const { rank } = data.recorded_move;
    recorded.replaceChildren(
      span("棋谱下一手 · 模型第 " + rank + " 选择", "muted"),
      policyButton(data.recorded_move, frame),
    );
  }
}

function render() {
  if (!current) return;
  renderControls();
  renderMatchup();
  renderAnalysis();
  renderBoard();
  renderPiece();
  renderHistory();
}

// 分析请求可能与落子并行，丢弃已经过时的异步响应。
async function analyze() {
  const frame = review ? frames[viewedPly] : current;
  if (
    !frame ||
    frame.done ||
    (!review && !isLive()) ||
    (frame.mode !== "watch" && (!canAskForHints() || (!hints && !moveOverlay)))
  )
    return;
  const { id, ply } = frame;
  const activeReview = review;
  if (analyses.has(ply) || pending.has(frame)) return;
  pending.add(frame);
  let result;
  try {
    result = activeReview
      ? await request("/api/scenarios/" + id + "/analysis", { ply, model: activeReview.model })
      : await request("/api/games/" + id + "/analysis", { ply });
  } catch (exception) {
    result = { error: "分析暂不可用。 " + exception.message };
  } finally {
    pending.delete(frame);
  }
  if (current?.id !== id || frames[ply] !== frame) return;
  // Advancing and analyzing can overlap. Ignore a stale request rejected by the server.
  if (!result.error || activeReview || current.ply === ply) analyses.set(ply, result);
  if (viewedPly === ply) {
    renderAnalysis();
    if (moveOverlay) renderBoard();
  }
}

// 在线对局推进与离线棋谱播放共用时间线，分别调度下一步。
function schedule() {
  clearTimeout(timer);
  if (el("setup").open || el("scenario-picker").open) return;
  if (review) {
    if (playing && viewedPly < current.ply) {
      const delay = 640 * Number(el("speed").value);
      timer = setTimeout(() => seek(viewedPly + 1, false), delay);
    }
    return;
  }
  if (!isLive() || current.done || busy) return;
  const autoplay = current.mode === "watch" && playing;
  if (autoplay || (current.mode === "human" && !canMove())) {
    const delay = autoplay ? 640 * Number(el("speed").value) : 280;
    timer = setTimeout(() => apply("advance"), delay);
  }
}

function resetSelection() {
  selected = inspected = -1;
  preview = pinned = null;
}

function seek(ply, pause = true) {
  if (!current || !frames[ply]) return;
  if (pause || ply === current.ply) playing = false;
  viewedPly = ply;
  resetSelection();
  render();
  schedule();
  analyze();
}

function reportError(message = "") {
  el("report-error").hidden = !message;
  el("report-error").textContent = message;
}

function canBeFlag(cell) {
  const flag = names.length - 1;
  const kind = visibleKind(current, cell);
  return (
    config.board.terrain[cell] === 2 &&
    (kind === flag || (kind < 0 && (visibleSupport(current, cell) & (1 << flag)) !== 0))
  );
}

function renderReportBattle() {
  const [src, dst] = unpack(reportedAction);
  const attacker = current.cells[src][1];
  const defender = current.cells[dst][1];
  const outcome = Number(el("report-outcome").value);
  const attackerLost = outcome === 2 || outcome === 3;
  const defenderLost = outcome === 1 || outcome === 3;
  const capture = el("report-capture");
  const canCapture = defenderLost && canBeFlag(dst);
  const knownFlag = canCapture && visibleKind(current, dst) === names.length - 1;
  el("report-collision").hidden = defender < 0 || outcome === 0;
  el("report-capture-label").hidden = !canCapture;
  capture.disabled = !canCapture || knownFlag;
  capture.checked = canCapture && (knownFlag || capture.checked);

  const flags = el("report-flags");
  const selectedFlags = new Map(
    [...flags.querySelectorAll("select")].map((select) => [Number(select.dataset.seat), select.value]),
  );
  flags.replaceChildren();
  for (const [seat, lost, removedCell] of [
    [attacker, attackerLost, src],
    [defender, defenderLost && !capture.checked, dst],
  ]) {
    if (!lost || seat < 0) continue;
    const candidates = [];
    let alreadyRevealed = false;
    current.cells.forEach(([, owner, , publicKind], cell) => {
      if (owner !== seat || cell === removedCell || !canBeFlag(cell)) return;
      if (publicKind === names.length - 1) alreadyRevealed = true;
      candidates.push(cell);
    });
    if (!candidates.length || alreadyRevealed) continue;
    const label = document.createElement("label");
    const select = document.createElement("select");
    select.dataset.seat = seat;
    select.add(new Option("未亮旗", "-1"));
    for (const cell of candidates) select.add(new Option(coordinates(cell), String(cell)));
    select.value = selectedFlags.get(seat) ?? "-1";
    label.append(seats[seat] + "方亮旗", select);
    flags.append(label);
  }
  for (const input of el("report-eliminations").querySelectorAll("input")) {
    input.disabled = capture.checked && Number(input.value) === defender;
    if (input.disabled) input.checked = false;
  }
}

function openMoveReport(action) {
  reportedAction = action;
  const [src, dst] = unpack(action);
  const collision = current.cells[dst][1] >= 0;
  el("move-report-form").reset();
  el("report-flags").replaceChildren();
  el("report-route").textContent = coordinates(src) + " → " + coordinates(dst);
  el("report-quiet").hidden = collision;
  el("report-outcome-label").hidden = !collision;
  el("report-outcome").disabled = !collision;
  el("report-extra").open = false;
  const fieldset = el("report-eliminations");
  const legend = fieldset.querySelector("legend");
  fieldset.replaceChildren(legend);
  current.alive.forEach((alive, seat) => {
    if (!alive) return;
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = seat;
    label.append(checkbox, seats[seat] + "方");
    fieldset.append(label);
  });
  reportError();
  renderReportBattle();
  el("move-report").showModal();
}

async function apply(path, data = {}) {
  const undo = path === "undo";
  if (
    review ||
    !isLive() ||
    busy ||
    (current.done && !undo) ||
    el("setup").open ||
    el("scenario-picker").open
  )
    return;
  const { id, ply } = current;
  error();
  reportError();
  busy = true;
  clearTimeout(timer);
  renderControls();
  try {
    const state = await request("/api/games/" + id + "/" + path, { ...data, ply });
    if (current.id !== id) return;
    const followed = viewedPly === ply;
    current = state;
    if (undo) {
      // 悔棋后的同一步可能走出不同分支，丢弃原分支的局面和分析。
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
    if (state.done) playing = false;
  } catch (exception) {
    const displayError = el("move-report").open ? reportError : error;
    displayError((undo ? "悔棋失败。 " : "走子失败。 ") + exception.message);
    playing = false;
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
    el("setup-mode").value === "external" &&
    (formationRequest !== null || formation === null);
  el("start").disabled = startingGame || waitingForFormation;
}

function renderFormation() {
  const grid = el("formation-grid");
  const orientation = el("formation-orientation");
  const loading = formationRequest !== null;
  grid.hidden = formation === null;
  orientation.hidden = grid.hidden;
  el("sample-formation").disabled = loading;
  el("import-formation").disabled = loading;
  el("paste-formation").disabled = loading;
  renderStartButton();
  if (!formation) return;

  const seat = Number(el("seat").value);
  const first = 30 * seat;
  // Draw the same cells in screen order as buildBoard. The saved layout uses deployment order.
  const screenCells = Array.from({ length: 30 }, (_, local) => first + local).sort(
    (left, right) => points[left][1] - points[right][1] || points[left][0] - points[right][0],
  );
  const columns = new Set(screenCells.map((cell) => points[cell][0])).size;
  const front = ["下", "左", "上", "右"][seat];
  orientation.textContent = "与分析棋盘同向，前排在" + front + "方。";
  grid.style.setProperty("--formation-columns", columns);
  grid.style.setProperty("--formation-color", seatColors[seat]);
  grid.setAttribute("aria-label", seats[seat] + "方阵型");
  const deployment = config.deployment_cells[seat];
  [...grid.children].forEach((button, position) => {
    const cell = screenCells[position];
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
        [formation[formationSource], formation[index]] = [formation[index], formation[formationSource]];
        formationSource = -1;
        setupError();
      }
      renderFormation();
    });
    el("formation-grid").append(button);
  }
}

function validateFormation(value, seat) {
  const counts = Array(config.kind_counts.length).fill(0);
  if (!Array.isArray(value) || value.length !== config.deployment_cells[seat].length) {
    throw new Error("请填入本席的 25 个棋种编号。");
  }
  for (const kind of value) {
    if (!Number.isInteger(kind) || kind < 0 || kind >= counts.length) {
      throw new Error("棋种编号必须是 0 至 " + (counts.length - 1) + " 的整数。");
    }
    counts[kind]++;
  }
  if (!counts.every((count, kind) => count === config.kind_counts[kind])) {
    throw new Error("棋种数量与本席库存不符。");
  }
  return value;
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
      if (file.size !== 50) throw new Error("QQ 军棋阵型文件应为 50 字节。");
      const bytes = new Uint8Array(await file.arrayBuffer());
      if (formationRequest !== token) return;
      body.jql = btoa(String.fromCharCode(...bytes));
    }
    const result = await request("/api/layouts", body);
    if (formationRequest !== token) return;
    formation = validateFormation(result.layout, seat);
    el("formation-status").textContent = file ? "已导入本席阵型。" : "已抽取本席阵型。";
  } catch (exception) {
    if (formationRequest !== token) return;
    el("formation-status").textContent =
      action + "失败。 " +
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
  el("seat-label").hidden = mode !== "human" && !external;
  el("first-seat-label").hidden = !external;
  el("manual-setup").hidden = !external;
  el("temperature-label").hidden = external;
  const seatTeam = Number(el("seat").value) % 2;
  el("north-south-label").hidden = external && seatTeam !== 0;
  el("east-west-label").hidden = external && seatTeam !== 1;
  el("north-south-caption").textContent = external ? "本席模型" : "北南队模型";
  el("east-west-caption").textContent = external ? "本席模型" : "东西队模型";
  el("quiet-urgency-help").textContent =
    "1.0 使用实际步数。数值越大，模型感到和棋越近。" +
    (external ? "线上终局按实际结果录入。" : "裁判仍按连续 70 步无交战判和。");
  if (external && el("formation-editor").open && formation === null) loadFormation();
  renderStartButton();
}

function openSetup(mode) {
  if (!config) return;
  playing = false;
  clearTimeout(timer);
  el("setup-mode").value = mode;
  el("setup-quiet-alpha").value = current?.quiet_urgency_alpha ?? 1;
  el("direction").value = defaultDirection;
  if (current?.mode === "external") {
    el("seat").value = current.seat;
    el("first-seat").value = current.first;
  }
  formation = formationRequest = null;
  formationSource = -1;
  el("formation-editor").open = mode === "external";
  el("formation-paste").open = false;
  el("formation-json").value = "";
  el("formation-status").textContent = "";
  setupError();
  renderFormation();
  renderSetupMode();
  el("setup").showModal();
  renderSetupQuiet();
  renderControlsIfReady();
}

function renderControlsIfReady() {
  if (current) renderControls();
}

async function createGame(options) {
  const state = await request("/api/games", options);
  review = null;
  current = state;
  frames = [state];
  viewedPly = state.ply;
  resetSelection();
  analyses.clear();
  hints = state.mode === "external" || (state.mode === "human" && moveOverlay);
  playing = false;
  el("more-moves").open = false;
  render();
  analyze();
  schedule();
}

function openScenarioPicker() {
  if (!config?.scenarios?.length) return;
  playing = false;
  clearTimeout(timer);
  el("scenario-picker").showModal();
  renderControlsIfReady();
}

async function loadScenario(id, model) {
  const { metadata, frames: recordedFrames } = await request("/api/scenarios/" + id);
  review = { metadata, model };
  frames = recordedFrames;
  current = frames.at(-1);
  viewedPly = metadata.target_ply;
  resetSelection();
  analyses.clear();
  playing = false;
  el("perspective").value = "actor";
  el("more-moves").open = false;
  renderScenario(metadata);
  render();
  analyze();
}

el("watch-mode").addEventListener("click", () => openSetup("watch"));
el("human-mode").addEventListener("click", () => openSetup("human"));
el("manual-mode").addEventListener("click", () => openSetup("external"));
el("scenario-mode").addEventListener("click", openScenarioPicker);
el("new-game").addEventListener("click", () => openSetup(current?.mode || "watch"));
el("setup-mode").addEventListener("change", () => {
  if (el("setup-mode").value === "external") {
    el("formation-editor").open = true;
  } else if (formationRequest) {
    formationRequest = null;
    el("formation-status").textContent = "";
    renderFormation();
  }
  renderSetupMode();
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
el("close-setup").addEventListener("click", () => el("setup").close());
el("setup").addEventListener("close", () => {
  if (!el("setup").open) formationRequest = null;
  schedule();
});
el("formation-editor").addEventListener("toggle", () => {
  if (
    el("setup").open &&
    el("setup-mode").value === "external" &&
    el("formation-editor").open &&
    formation === null
  ) {
    loadFormation();
  }
  renderStartButton();
});
el("sample-formation").addEventListener("click", () => loadFormation());
el("import-formation").addEventListener("click", () => el("formation-file").click());
el("formation-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file && el("setup").open && el("setup-mode").value === "external") loadFormation(file);
});
el("paste-formation").addEventListener("click", pasteFormation);
el("close-scenario-picker").addEventListener("click", () => el("scenario-picker").close());
el("scenario-picker").addEventListener("close", schedule);
el("scenario-target").addEventListener("click", () => {
  if (review) seek(review.metadata.target_ply);
});
el("scenario-answer").addEventListener("toggle", () => {
  if (review && !el("scenario-answer").open) {
    pinned = preview = null;
    renderBoard();
  }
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
    error("无法打开棋谱。 " + exception.message);
  } finally {
    el("scenario-picker").close();
    button.disabled = false;
  }
});
el("setup-quiet-alpha").addEventListener("input", renderSetupQuiet);
el("setup-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  renderStartButton();
  const start = el("start");
  if (start.disabled) return;
  startingGame = true;
  renderStartButton();
  error();
  setupError();
  try {
    const mode = el("setup-mode").value;
    const options = {
      mode,
      seat: Number(el("seat").value),
      direction: Number(el("direction").value),
      north_south: el("north-south").value,
      east_west: el("east-west").value,
      temperature: mode === "external" ? 1 : Number(el("temperature").value),
      quiet_urgency_alpha: el("setup-quiet-alpha").valueAsNumber,
    };
    if (mode === "external") {
      options.first = Number(el("first-seat").value);
      options.layout = formation;
    }
    await createGame(options);
    el("setup").close();
  } catch (exception) {
    setupError("无法开始对局。 " + exception.message);
  } finally {
    startingGame = false;
    renderStartButton();
  }
});
el("cancel-move-report").addEventListener("click", () => el("move-report").close());
el("move-report").addEventListener("cancel", (event) => {
  if (busy) event.preventDefault();
});
el("report-outcome").addEventListener("change", renderReportBattle);
el("report-capture").addEventListener("change", renderReportBattle);
el("move-report-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !canMove() || current.mode !== "external") return;
  const submit = el("submit-move-report");
  const cancel = el("cancel-move-report");
  submit.disabled = cancel.disabled = true;
  const flagCells = [-1, -1, -1, -1];
  for (const select of el("report-flags").querySelectorAll("select")) {
    flagCells[Number(select.dataset.seat)] = Number(select.value);
  }
  let noMoveEliminated = 0;
  for (const input of el("report-eliminations").querySelectorAll("input:checked")) {
    noMoveEliminated |= 1 << Number(input.value);
  }
  const payload = {
    action: reportedAction,
    outcome: el("report-outcome").disabled ? 0 : Number(el("report-outcome").value),
    flag_cells: flagCells,
    flag_captured: el("report-capture").checked,
    no_move_eliminated: noMoveEliminated,
  };
  if (el("report-winner").value !== "") payload.winner = Number(el("report-winner").value);
  try {
    if (await apply("move", payload)) el("move-report").close();
  } finally {
    submit.disabled = cancel.disabled = false;
  }
});
window.addEventListener("resize", () => {
  if (el("setup").open) renderSetupQuiet();
});
el("move-overlay").addEventListener("change", (event) => {
  moveOverlay = event.target.checked;
  if (!moveOverlay) preview = pinned = null;
  if (moveOverlay && current.mode !== "watch") hints = true;
  if (moveOverlay && analyses.get(viewedPly)?.error) analyses.delete(viewedPly);
  renderControls();
  renderAnalysis();
  renderBoard();
  analyze();
});
el("move-count").addEventListener("input", (event) => {
  moveCount = event.target.valueAsNumber;
  renderBoard();
});
el("request-analysis").addEventListener("click", () => {
  hints = !hints;
  if (!hints) {
    preview = pinned = null;
  } else if (analyses.get(viewedPly)?.error) {
    analyses.delete(viewedPly);
  }
  renderAnalysis();
  renderBoard();
  analyze();
});
el("close-piece").addEventListener("click", () => {
  inspected = -1;
  renderPiece();
});
el("perspective").addEventListener("change", () => {
  renderBoard();
  renderPiece();
});
el("play").addEventListener("click", () => {
  if (review && isLive() && !playing) seek(0);
  playing = !playing;
  renderControls();
  schedule();
});
el("previous").addEventListener("click", () => seek(viewedPly - 1));
el("next").addEventListener("click", () => {
  if (!review && current?.mode === "watch" && isLive()) apply("advance");
  else seek(viewedPly + 1);
});
el("undo").addEventListener("click", () => apply("undo"));
el("return-live").addEventListener("click", () => seek(current.ply));
el("timeline").addEventListener("input", (event) => seek(Number(event.target.value)));
el("speed").addEventListener("change", schedule);

async function init() {
  try {
    config = await request("/api/config");
    buildBoard(config.board);
    if (
      config.external_play === true &&
      Array.isArray(config.deployment_cells) &&
      Array.isArray(config.kind_counts)
    ) {
      const manualOption = el("setup-mode").querySelector('[value="external"]');
      manualOption.hidden = manualOption.disabled = false;
      el("manual-mode").hidden = false;
      buildFormation();
    }
    el("layout-label").textContent = config.layouts;
    for (const side of ["north-south", "east-west", "scenario-model"]) {
      for (const model of config.models) {
        el(side).add(new Option(model.label, model.id));
      }
    }
    const [first, second = first] = config.models;
    el("east-west").value = second.id;
    el("new-game").disabled = false;
    const scenarios = config.scenarios ?? [];
    el("scenario-mode").hidden = scenarios.length === 0;
    for (const { id, title } of scenarios) el("scenario-select").add(new Option(title, id));
    const requested = new URLSearchParams(location.search).get("scenario");
    if (scenarios.some(({ id }) => id === requested)) {
      el("scenario-select").value = requested;
      await loadScenario(requested, first.id);
    } else {
      await createGame({
        mode: "watch",
        seat: 2,
        direction: defaultDirection,
        north_south: first.id,
        east_west: second.id,
        temperature: 1,
      });
    }
  } catch (exception) {
    el("turn").textContent = "无法加载对局";
    el("analysis-status").textContent = "模型暂不可用。";
    error(exception.message);
  }
}
init();
