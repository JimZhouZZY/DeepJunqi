import {
  el,
  span,
  policyPercent,
  request,
  error,
  moveHistory,
  showValue,
  bindCandidateOverlay,
  bindModelPicker,
  candidateButton,
  showCandidates,
} from "./workbench.js";

el("close-setup").onclick = () => el("setup").close();
if (document.documentElement.dataset.ruleset === "two-dark") await startTwoDark();
else await startFourDark();

async function startFourDark() {
  const seats = ["橙", "蓝", "绿", "紫"];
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
  const teams = ["橙绿", "紫蓝"];
  const defaultSeat = 0;
  const defaultDirection = -1;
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
  let hints = false;
  let timer = null;
  const storedFormationKey = "junqi.four-dark.manual-layout.v1";
  let formation = null;
  let formationSource = -1;
  let formationRequest = null;
  let startingGame = false;
  let reportAnchor = -1;
  let reportFlagCells = [];
  const analyses = new Map();
  const pending = new Set();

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
    const fallback = current.mode === "watch" ? defaultSeat : current.seat;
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

    if (!buttons.length) {
      buttons = points.map((_, index) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "cell";
        button.addEventListener("click", () => selectCell(index));
        return button;
      });
      el("cells").replaceChildren(...buttons);
    }
    points.forEach(([x, y], index) => {
      const button = buttons[index];
      button.style.left = (100 * x) / extent + "%";
      button.style.top = (100 * y) / extent + "%";
    });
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
    return (sector(corner) + boardRotation) % 2 ? [nx, y] : [x, ny];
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
    else if (last?.[1] >= 0) {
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
    return canMove() && hasPrivateView(current) && current.turn === current.seat;
  }

  function hasPrivateView(frame) {
    return Boolean(frame.perspectives) || el("perspective").value === String(frame.seat);
  }

  function setupPerspective(frame) {
    const select = el("perspective");
    const multiView = Boolean(frame.perspectives);
    for (const value of ["actor", "referee"]) {
      const option = select.querySelector('[value="' + value + '"]');
      option.hidden = option.disabled = !multiView;
    }
    seats.forEach((color, seat) => {
      const label = multiView ? "" : seat === frame.seat ? " · 我方" : " · 公开";
      select.querySelector('[value="' + seat + '"]').textContent = color + "色" + label;
    });
    select.value = multiView ? "actor" : String(frame.seat);
    el("perspective-label").hidden = false;
  }

  function overlayMoves() {
    if (!el("move-overlay").checked) return [];
    const frame = frames[viewedPly];
    if (frame.done || !hasPrivateView(frame) || (!frame.perspectives && frame.turn !== frame.seat))
      return [];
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
  function visibleKind(frame, index) {
    const [, owner, own, publicKind] = frame.cells[index];
    const choice = el("perspective").value;
    let kind = hasPrivateView(frame) ? own : -1;
    if (frame.perspectives && choice !== "public") {
      const viewer = choice === "actor" ? frame.turn : choice === "referee" ? owner : Number(choice);
      kind = frame.perspectives?.[viewer]?.kinds[index] ?? -1;
    }
    return kind >= 0 ? kind : publicKind;
  }

  function visibleSupport(frame, index) {
    if (!frame.perspectives) return hasPrivateView(frame) ? frame.support[index] : 0;
    const choice = el("perspective").value;
    if (choice === "public" || choice === "referee") return 0;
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
    const sourceMoves = canMove() ? current.legal.filter((id) => !isPassAction(id)) : [];
    const sources = new Set(sourceMoves.map((id) => unpack(id)[0]));
    const destinations = new Set(
      sourceMoves
        .map(unpack)
        .filter(([src]) => src === selected)
        .map(([, dst]) => dst),
    );
    const moves = overlayMoves();
    const analysis = hasPrivateView(frame) ? analyses.get(viewedPly) : undefined;
    const analysisMoves = analysis?.moves ?? [];
    const previewed = preview ?? pinned;
    const candidate = isPassAction(previewed) ? null : previewed;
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
      row.dataset.onBoard = el("move-overlay").checked && index !== -1;
      row.dataset.previewed = action === candidate;
      row.style.setProperty("--move-strength", 100 * (drawn[index]?.opacity ?? 1) + "%");
    }
    el("move-count-value").value =
      el("move-count").valueAsNumber +
      " 条" +
      (moves.length > 0 && moves.length < el("move-count").valueAsNumber
        ? "（本局面 " + moves.length + " 条）"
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
    const playerTurn = canMove();
    const turn = frame.turn;
    const endLabel =
      frame.terminal_reason === "LENGTH_LIMIT"
        ? "和棋"
        : frame.winner >= 0
          ? teams[frame.winner] + "队胜"
          : "和棋";
    document.documentElement.style.setProperty("--actor-color", seatColors[turn] ?? "#7c7569");
    el("advance").hidden = !watching || Boolean(review) || !live || frame.done;
    el("advance").disabled = busy;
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
    resign.hidden = !external || !config.resign_supported || !live || frame.done;
    resign.disabled = resign.hidden || busy;
    el("undo").hidden = !external;
    el("undo").disabled = !external || !live || current.ply === 0 || busy;
    el("supplement-flag").hidden = !external || !live || !current.report_flags?.length;
    el("supplement-result").hidden =
      !external || !live || !current.ply || (current.done && !current.report_retire?.length);
    el("supplement-result").textContent = current.report_retire?.length
      ? current.done
        ? "补录退场"
        : "补录退场或终局"
      : "补录终局";
    el("supplement-flag").disabled = el("supplement-result").disabled = busy;
    el("move-overlay").disabled = false;
    el("board-hint").hidden = watching && !frame.done;
    el("board-hint").textContent = !live
      ? "正在回看"
      : frame.done
        ? endLabel
        : playerTurn
          ? selected < 0
            ? external
              ? "选择行棋方的棋子"
              : "选择己方棋子"
            : "选择高亮落点"
          : "模型正在行棋…";
  }

  function nonMoveLabel(frame, actor) {
    const reason = frame.elimination_reasons[actor];
    if (reason === "RESIGNED") return "投降";
    if (reason === "PASS_LIMIT") return "跳过 · 退场";
    return "跳过";
  }

  function renderHistory() {
    showHistory(current, current.ply, viewedPly, (ply) => {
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
      const move = src < 0 ? nonMoveLabel(frame, actor) : coordinates(src) + " → " + coordinates(dst);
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

  function policyButton(move, frame) {
    const adoptable = canMove() && current.legal.includes(move.action);
    const button = candidateButton(moveLabel(move.action, frame), move.probability);
    button.dataset.action = move.action;
    if (adoptable) {
      button.title =
        current.mode === "external" && !isPassAction(move.action) ? "填写线上战果" : "采纳此走法";
    } else {
      button.setAttribute("aria-pressed", String(pinned === move.action));
    }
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
    el("request-analysis").textContent = hints ? "隐藏分析" : "显示分析";
    const status = el("analysis-status");
    const data = frame.mode === "watch" || (hints && hasPrivateView(frame)) ? result : undefined;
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
        (frame.done
          ? "对局已结束。"
          : !hasPrivateView(frame)
            ? "当前只显示公开信息。切回" + seats[frame.seat] + "色查看我方建议。"
            : !live && !review
              ? "这一步没有保存分析。"
              : want
                ? "正在计算…"
                : canAsk
                  ? "可以查看我方的模型建议。"
                  : "轮到你时可查看提示。");
      return;
    }

    showValue(data.value ? "行棋方队伍胜率" : "局面评分", data.value, data.expected_value);
    showCandidates(data.moves.map((move) => policyButton(move, frame)));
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
    orientBoard();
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
      (frame.mode !== "watch" && (!canAskForHints() || (!hints && !el("move-overlay").checked)))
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
      if (el("move-overlay").checked) renderBoard();
    }
  }

  // 真人回合结束后自动推进模型；观战由用户请求模型生成新走法。
  function schedule() {
    clearTimeout(timer);
    if (el("setup").open || el("scenario-picker").open || review || !isLive() || current.done || busy)
      return;
    if (current.mode === "human" && !canMove()) timer = setTimeout(() => apply("advance"), 280);
  }

  function resetSelection() {
    selected = inspected = -1;
    preview = pinned = null;
  }

  function seek(ply) {
    if (!current || !frames[ply]) return;
    closeMoveReport();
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
    const [left, top] = positions.reduce((best, pos) => (covered(pos) < covered(best) ? pos : best));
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
    if (!options || current !== frame || !canMove() || el("setup").open || el("scenario-picker").open)
      return;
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
    const undo = path === "undo";
    const amend = path === "amend";
    if (
      review ||
      !isLive() ||
      busy ||
      (current.done && !undo && !amend) ||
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

  function ensureFormation() {
    if (formation !== null || formationRequest !== null) return;
    try {
      const saved = localStorage.getItem(storedFormationKey);
      if (saved !== null) formation = validateFormation(JSON.parse(saved), Number(el("seat").value));
    } catch {
      // 无法读取或验证旧阵型时，按通常流程抽取。
    }
    if (formation === null) {
      loadFormation();
      return;
    }
    el("formation-status").textContent = "已恢复上次开局使用的阵型。";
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
    el("manual-setup").hidden = !external;
    el("temperature-label").hidden = external;
    const seatTeam = Number(el("seat").value) % 2;
    el("north-south-label").hidden = external && seatTeam !== 0;
    el("east-west-label").hidden = external && seatTeam !== 1;
    el("north-south-caption").textContent = external ? "我方模型" : "橙绿队模型";
    el("east-west-caption").textContent = external ? "我方模型" : "紫蓝队模型";
    if (external && el("formation-editor").open) ensureFormation();
    renderStartButton();
  }

  function openSetup(mode) {
    if (!config) return;
    closeMoveReport();
    clearTimeout(timer);
    el("setup-mode").value = mode;
    el("direction").value = defaultDirection;
    el("seat").value = current?.mode === mode ? current.seat : defaultSeat;
    el("first-seat").value = defaultSeat;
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
    setupPerspective(state);
    resetSelection();
    analyses.clear();
    hints = state.mode !== "watch";
    el("more-moves").open = false;
    render();
    analyze();
    schedule();
  }

  function openScenarioPicker() {
    if (!config?.scenarios?.length) return;
    closeMoveReport();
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
    setupPerspective(current);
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
  el("setup").addEventListener("close", () => {
    if (!el("setup").open) formationRequest = null;
    schedule();
  });
  el("formation-editor").addEventListener("toggle", () => {
    if (el("setup").open && el("setup-mode").value === "external" && el("formation-editor").open) {
      ensureFormation();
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
        first: Number(el("first-seat").value),
        direction: Number(el("direction").value),
        north_south: el("north-south").value,
        east_west: el("east-west").value,
        temperature: mode === "external" ? 1 : Number(el("temperature").value),
      };
      if (mode === "external") {
        options.layout = formation.slice();
      }
      await createGame(options);
      if (mode === "external") keepFormation(options.layout);
      el("setup").close();
    } catch (exception) {
      setupError("无法开始对局。 " + exception.message);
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
  bindCandidateOverlay(
    false,
    (visible) => {
      if (!visible) preview = pinned = null;
      if (visible && current.mode !== "watch") hints = true;
      if (visible && analyses.get(viewedPly)?.error) analyses.delete(viewedPly);
      renderAnalysis();
      renderBoard();
      analyze();
    },
    renderBoard,
  );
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
    closeMoveReport();
    resetSelection();
    render();
    analyze();
  });
  el("advance").addEventListener("click", () => apply("advance"));
  el("undo").addEventListener("click", () => apply("undo"));
  el("pass").addEventListener("click", () => apply("pass"));
  el("resign").addEventListener("click", chooseResignation);

  try {
    config = await request("/api/config");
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
    function addOption(model) {
      for (const side of ["north-south", "east-west", "scenario-model"]) {
        el(side).add(new Option(model.label, model.id));
      }
    }
    config.models.forEach(addOption);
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
        seat: defaultSeat,
        first: defaultSeat,
        direction: defaultDirection,
        north_south: first.id,
        east_west: second.id,
        temperature: 1,
      });
    }
    bindModelPicker((model) => {
      config.models.push(model);
      addOption(model);
      for (const id of ["north-south", "east-west", "scenario-model"]) el(id).value = model.id;
      openSetup(review ? "watch" : (current?.mode ?? "watch"));
    });
  } catch (exception) {
    el("analysis-status").textContent = "模型暂不可用。";
    error(exception.message);
  }
}

async function startTwoDark() {
  const sideName = (side) => (side === 1 ? "红方" : "黑方");
  const api = (op, data = {}) => request("/api/two-dark/" + op, data);
  const showHistory = moveHistory(seek);
  let evaluations = new WeakMap();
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
    if (busy || mode === "setup" || el("combat-dialog").open) return;
    const ticket = ++navigation;
    try {
      const frame = ply === live.ply ? live : await api("position", { ply });
      if (ticket !== navigation) return;
      state = frame;
      selectedFrom = preview = null;
      render();
    } catch (exception) {
      if (ticket === navigation) error(exception.message);
    }
  }

  async function mutate(op, data = {}) {
    if (busy) throw new Error("请等待当前操作完成。");
    busy = true;
    ++navigation;
    try {
      const frame = await api(op, data);
      live = state = frame;
      selectedFrom = preview = null;
    } finally {
      busy = false;
    }
  }

  function point(index) {
    const col = index % 5,
      row = Math.floor(index / 5);
    return [
      0.5 + (state.my_side === 1 ? col : 4 - col),
      0.5 + (state.my_side === 1 ? 11 - row : row),
    ];
  }

  // 棋盘按本席旋转，按钮、棋格和候选箭头使用同一套坐标。
  function layer(id) {
    const canvas = el(id),
      ctx = canvas.getContext("2d");
    ctx.setTransform(canvas.width / 5, 0, 0, canvas.height / 12, 0, 0);
    ctx.clearRect(0, 0, 5, 12);
    return ctx;
  }

  function drawBoard() {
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
    const buttons = cells.map((cell) => {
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

      const button = document.createElement("button");
      button.type = "button";
      button.className = "cell";
      button.style.left = x * 20 + "%";
      button.style.top = (y / 12) * 100 + "%";
      button.dataset.position = i;
      button.dataset.owner = cell.owner ?? -1;
      button.dataset.concealed = cell.hidden;
      button.dataset.moved = cell.moved;
      button.dataset.selected = i === selectedFrom;
      button.dataset.target =
        mode === "play" &&
        selectedFrom !== null &&
        state.legal_actions.includes(selectedFrom * 60 + i);
      button.textContent = cell.hidden ? "" : cell.label;
      button.title =
        cell.row +
        1 +
        "·" +
        (cell.col + 1) +
        " " +
        cell.terrain_name +
        " " +
        cell.owner_name +
        cell.label;
      button.setAttribute("aria-label", button.title);
      button.onclick = () => cellClick(i);
      return button;
    });
    el("cells").replaceChildren(...buttons);
    drawArrows();
  }

  function drawArrows() {
    const ctx = layer("candidate-map");
    const moves = preview
      ? [preview]
      : el("move-overlay").checked
        ? suggestions.slice(0, el("move-count").valueAsNumber)
        : [];
    for (const move of moves) {
      const [x, y] = point(move.from),
        [u, v] = point(move.to);
      const angle = Math.atan2(v - y, u - x);
      ctx.globalAlpha = preview ? 1 : 0.36 + 0.64 * Math.sqrt(move.probability);
      ctx.strokeStyle = ctx.fillStyle = state.my_side === 1 ? "#aa4d38" : "#394853";
      ctx.lineWidth = 0.055;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(u, v);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(u, v);
      for (const delta of [-0.42, 0.42]) {
        ctx.lineTo(u - 0.24 * Math.cos(angle + delta), v - 0.24 * Math.sin(angle + delta));
      }
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  async function analyze(position) {
    analysisPosition = position;
    suggestions = [];
    preview = null;
    showValue("", null);
    el("policy").hidden = true;
    el("analysis-status").hidden = false;
    const message = !position
      ? "完成布阵后查看。"
      : position.done
        ? "对局结束。"
        : position.current_player !== position.my_side
          ? "轮到己方时可查看候选走法。"
          : position.model_error;
    el("analysis-status").textContent = message || "正在分析…";
    if (message) return;
    try {
      const result =
        evaluations.get(position) || (await api("suggest", { ply: position.ply, count: 10 }));
      if (analysisPosition !== position) return;
      if (!result.available) throw new Error(result.reason);
      evaluations.set(position, result);
      const { win, draw, loss } = result.value;
      showValue(sideName(position.my_side) + "胜率", [win, draw, loss]);
      suggestions = result.suggestions;
      el("policy").hidden = false;
      el("analysis-status").hidden = true;
      showCandidates(
        suggestions.map((move) => {
          const button = candidateButton(moveText(move.from, move.to), move.probability);
          const highlight = (item) => {
            preview = item;
            drawArrows();
          };
          button.onfocus = button.onpointerenter = () => highlight(move);
          button.onblur = button.onpointerleave = () => highlight(null);
          button.onclick = () => highlight(move);
          return button;
        }),
      );
      drawArrows();
    } catch (exception) {
      if (analysisPosition === position) el("analysis-status").textContent = exception.message;
    }
  }

  function render() {
    error();
    const editing = mode === "setup",
      current = state === live;
    const observation = editing ? null : state;
    if (observation !== analysisPosition) analyze(observation);
    el("edit-layout").hidden = !current || !state.setup_editable;
    el("edit-layout").textContent = editing ? "完成布阵" : "编辑布阵";
    el("undo").hidden = !current || !state.ply;
    el("undo").disabled = busy;
    el("board-hint").hidden = false;
    el("board-hint").textContent = editing
      ? "点选两枚己方棋子交换位置"
      : !current
        ? "回看"
        : state.done
          ? state.winner
            ? sideName(state.winner) + "胜"
            : "和棋"
          : state.my_side === state.current_player
            ? "轮到你"
            : "记录对手走法";
    el("team-a").textContent = state.my_side === 1 ? "我方" : "对手";
    el("team-b").textContent = state.my_side === -1 ? "我方" : "对手";
    el("mySide").value = live.my_side;
    el("two-layout").value = live.my_setup;
    showHistory(live, live.ply, state.ply, (ply) => {
      if (!ply) return ["开局"];
      const event = live.history[ply - 1];
      return [sideName(event.actor) + " · " + moveText(event.from, event.to), event.result_name];
    });
    drawBoard();
  }

  async function cellClick(position) {
    error("");
    if (state !== live || state.done || busy) return;
    if (mode === "setup") {
      const cell = state.cells[position];
      const myOwner = state.my_side === 1 ? 0 : 1;
      if (cell.owner !== myOwner || cell.type === null) {
        error("布阵模式只能选择己方棋子。");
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
      const currentOwner = state.current_player === 1 ? 0 : 1;
      const manualOpponent = state.current_player !== state.my_side && cell.owner === currentOwner;
      if (!cell.legal_source && !manualOpponent) {
        error("请选择当前行动方的一枚可移动棋子。");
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
      el("revealType").value = "";
      el("engineerRevealed").checked = false;
      el("attackerMarshal").checked = false;
      el("defenderMarshal").checked = false;
      el("redFlagPosition").value = "";
      el("blackFlagPosition").value = "";
      el("terminal").checked = false;
      el("terminalWinner").value = "attacker";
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
  el("new-game").onclick = () => el("setup").showModal();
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
    try {
      await mutate(op, options);
      mode = "play";
      el("setup").close();
      render();
    } catch (exception) {
      error(exception.message);
      el("setup").close();
    }
  }
  el("undo").onclick = () => change("undo");
  el("mySide").onchange = () => change("set-side", { my_side: +el("mySide").value });
  el("newButton").onclick = () =>
    change("new", {
      my_side: live.my_side,
      seed: live.seed,
      [live.my_side === 1 ? "red_setup" : "black_setup"]: el("two-layout").value,
    });
  el("randomButton").onclick = () =>
    change("new", {
      my_side: live.my_side,
      seed: Math.floor(Math.random() * 1e9),
    });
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
  el("displayScale").onchange = () => {
    const scale = parseInt(el("displayScale").value, 10);
    document.documentElement.style.setProperty("--board-scale", scale / 100);
    localStorage.setItem("deepjunqi-ui-scale", scale);
  };
  el("move-overlay").disabled = false;
  bindCandidateOverlay(true, drawArrows, drawArrows);
  const size = localStorage.getItem("deepjunqi-ui-scale") || "100";
  el("displayScale").value = size + "%";
  el("displayScale").onchange();
  try {
    live = state = await api("position");
    el("team-a-name").textContent = "红方";
    el("team-b-name").textContent = "黑方";
    el("new-game").disabled = false;
    render();
    const config = await request("/api/config");
    const models = el("two-model");
    function addOption(model) {
      models.add(new Option(model.label, model.id));
      el("two-model-label").hidden = false;
    }
    config.two_models.forEach(addOption);
    models.value = config.two_model ?? "";
    function useModel(id) {
      models.value = id;
      config.two_model = id;
      // 保持选中的历史步，按新权重重算当前局面。
      evaluations = new WeakMap();
      const latest = { ...live, model_error: null };
      state = state === live ? latest : { ...state, model_error: null };
      live = latest;
      render();
    }
    bindModelPicker((model) => {
      addOption(model);
      useModel(model.id);
    });
    models.onchange = async () => {
      const id = models.value;
      try {
        await api("select-model", { model: id });
        useModel(id);
      } catch (exception) {
        models.value = config.two_model;
        error(exception.message);
      }
    };
  } catch (exception) {
    error(exception.message);
  }
}
