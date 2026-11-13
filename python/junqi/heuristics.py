"""Observation-only reference policies for the four-dark game."""

from collections import deque
from functools import lru_cache

import numpy as np

from . import CELLS, INVENTORY, KINDS, NO_ACTION, Kind, Terrain, board

HEURISTICS = ("random", "greedy", "tactical", "strategic", "railguard")

# Approximate value of each piece to a team. The flag is valued separately
# from a trading piece because its loss immediately eliminates its seat.
_PIECE_VALUE = np.array([2.5, 1.0, 1.4, 2.0, 2.6, 3.2, 4.0, 5.0, 6.5, 1.0, 4.0, 20.0])
_OWN_KIND = 2
_PUBLIC_KIND = 3
_HAS_MOVED = 4


@lru_cache(maxsize=1)
def _geometry():
    topology = board()
    edges = np.concatenate((topology["rail_edges"], topology["road_edges"]))
    neighbors = [[] for _ in range(CELLS)]
    for src, dst in edges:
        neighbors[src].append(dst)
        neighbors[dst].append(src)
    width = max(map(len, neighbors))
    neighbor_ids = np.full((CELLS, width), CELLS, dtype=np.int16)
    for cell, adjacent in enumerate(neighbors):
        neighbor_ids[cell, :len(adjacent)] = adjacent

    # Count short topological steps to the closest enemy headquarters. The
    # heuristic may treat long rail travel as several such steps.
    targets = np.flatnonzero(topology["terrain"] == Terrain.HEADQUARTERS)
    targets = [cell for cell in targets if cell // 30 % 2]
    distance = np.full(CELLS, 100, dtype=np.int16)
    distance[targets] = 0
    frontier = deque(targets)
    while frontier:
        current = frontier.popleft()
        for adjacent in neighbors[current]:
            if distance[adjacent] > distance[current] + 1:
                distance[adjacent] = distance[current] + 1
                frontier.append(adjacent)
    return neighbor_ids, distance


@lru_cache(maxsize=1)
def _capture_payoff():
    values = np.zeros((KINDS, KINDS), dtype=np.float64)
    for attacker in range(KINDS):
        for defender in range(KINDS):
            if attacker == Kind.BOMB or defender == Kind.BOMB or attacker == defender:
                values[attacker, defender] = _PIECE_VALUE[defender] - _PIECE_VALUE[attacker]
            elif defender == Kind.FLAG or (attacker == Kind.ENGINEER and defender == Kind.MINE):
                values[attacker, defender] = _PIECE_VALUE[defender]
            elif attacker > defender:
                values[attacker, defender] = _PIECE_VALUE[defender]
            else:
                values[attacker, defender] = -_PIECE_VALUE[attacker]
    return values


@lru_cache(maxsize=1)
def _kind_priors():
    # Categories for unknown targets are mobile, possible mine, headquarters,
    # and front-rank stationary. Inventory provides the prior mass.
    priors = np.tile(np.asarray(INVENTORY, dtype=np.float64), (4, 1))
    priors[0, [Kind.MINE, Kind.FLAG]] = 0
    priors[1, Kind.FLAG] = 0
    priors[3, [Kind.MINE, Kind.FLAG, Kind.BOMB]] = 0
    # Headquarters always began occupied, so either the flag or the starting
    # nonflag piece may still be there. A known flag overrides this prior.
    priors[2, Kind.FLAG] = priors[2].sum() - priors[2, Kind.FLAG]
    return priors / priors.sum(axis=1, keepdims=True)


def _capture_values(cells, row, src_kind, dst):
    target = cells[row, dst]
    known = target[:, _PUBLIC_KIND]
    stationary = target[:, _HAS_MOVED] == 0
    in_sector = dst < 120
    local_row = (dst % 30) // 5
    prior = np.zeros(len(dst), dtype=np.int8)
    prior[stationary & in_sector & (local_row >= 4)] = 1
    prior[stationary & in_sector & (local_row == 0)] = 3
    prior[stationary & (target[:, 0] == Terrain.HEADQUARTERS)] = 2
    table = _capture_payoff()
    unknown_payoff = table @ _kind_priors().T
    return np.where(known >= 0, table[src_kind, np.maximum(0, known)], unknown_payoff[src_kind, prior])


@lru_cache(maxsize=1)
def _headquarters_geometry():
    topology = board()
    adjacency, _ = _geometry()
    targets = np.flatnonzero(topology["terrain"] == Terrain.HEADQUARTERS)
    targets = np.array([cell for cell in targets if cell // 30 % 2])
    distance = np.full((len(targets), CELLS), 100, dtype=np.int16)
    for target, distances in zip(targets, distance):
        distances[target] = 0
        queue = deque([target])
        while queue:
            cell = queue.popleft()
            for dst in adjacency[cell]:
                if dst != CELLS and distances[dst] > distances[cell] + 1:
                    distances[dst] = distances[cell] + 1
                    queue.append(dst)
    return targets, distance


def _strategic_scores(observations, row, src, dst, kind, attack):
    cells = observations["cells"]
    occupied_by = cells[:, :, 1]
    adjacent, _ = _geometry()
    targets, distance = _headquarters_geometry()
    target_owner = occupied_by[:, targets]
    matching_owner = target_owner == (targets // 30)
    public_flag = cells[:, targets, _PUBLIC_KIND] == Kind.FLAG
    revealed_owners = np.repeat(public_flag.reshape(len(cells), 2, 2).any(axis=2), 2, axis=1)
    targets_available = matching_owner & (public_flag | ~revealed_owners)
    distances = np.where(targets_available[:, :, None], distance[None], 100).min(axis=1)
    progress = distances[row, src] - distances[row, dst]
    score = 0.26 * progress
    if attack.any():
        trades = _capture_values(cells, row[attack], kind[attack], dst[attack])
        score[attack] += 0.18 + 0.90 * trades

    # Reward support and do not move expensive pieces into an adjacent
    # attack unless the position is protected or the material exchange pays.
    owners = np.pad(occupied_by, ((0, 0), (0, 1)), constant_values=-1)
    near = owners[row[:, None], adjacent[dst]]
    previous_near = owners[row[:, None], adjacent[src]]
    current_enemies = ((near == 1) | (near == 3)).sum(axis=1)
    previous_enemies = ((previous_near == 1) | (previous_near == 3)).sum(axis=1)
    vulnerable = cells[row, dst, 0] != Terrain.CAMP
    previously_vulnerable = cells[row, src, 0] != Terrain.CAMP
    pressure = current_enemies * vulnerable - previous_enemies * previously_vulnerable
    score -= 0.22 * _PIECE_VALUE[kind] * pressure
    score += 0.12 * (near == 2).sum(axis=1) - 0.12 * (previous_near == 2).sum(axis=1)
    for event in observations["history"][:, -8:].transpose(1, 0, 2):
        reversed_move = (event[row, 0] == 0) & (event[row, 1] == dst) & (event[row, 2] == src)
        score -= 0.80 * reversed_move
    return score


@lru_cache(maxsize=1)
def _rail_paths():
    """Build padded ordinary rail rays from public board topology."""
    topology = board()
    coordinates = topology["coordinates"]
    rails = [[] for _ in range(CELLS)]
    for start, end in topology["rail_edges"].tolist():
        rails[start].append(end)
        rails[end].append(start)
    rotations = topology["rotations"]
    turns = set()
    for rotation in rotations:
        for a, b, c in ((9, 4, 30), (4, 30, 35)):
            x, y, z = map(int, (rotation[a], rotation[b], rotation[c]))
            turns.update(((x, y, z), (z, y, x)))

    def extend(path):
        a, b = path[-2:]
        dx, dy = coordinates[b] - coordinates[a]
        valid = []
        for c in rails[b]:
            if c in path:
                continue
            ex, ey = coordinates[c] - coordinates[b]
            if (a, b, c) in turns or (dx * ey == dy * ex and dx * ex + dy * ey > 0):
                valid.extend(extend([*path, c]))
        return valid or [path[1:]]

    paths = [[path for neighbor in rails[cell] for path in extend([cell, neighbor])]
             for cell in range(CELLS)]
    width = max(map(len, paths))
    length = max(len(path) for rays in paths for path in rays)
    padded = np.full((CELLS, width, length), CELLS, dtype=np.int16)
    for cell, rays in enumerate(paths):
        for i, path in enumerate(rays):
            padded[cell, i, :len(path)] = path
    return padded


def _rail_danger(cells, row, src, dst, kind):
    """Estimate retaliation from the first visible blocker on each rail ray."""
    owners = np.pad(cells[:, :, 1], ((0, 0), (0, 1)), constant_values=-1)
    paths = _rail_paths()[dst]
    blocked = (owners[row[:, None, None], paths] >= 0) & (paths != src[:, None, None])
    nearest = np.take_along_axis(paths, blocked.argmax(axis=2)[..., None], axis=2)[..., 0]
    nearest = np.where(blocked.any(axis=2), nearest, CELLS)
    enemy = owners[row[:, None], nearest] % 2 == 1
    enemy &= nearest < CELLS
    origin = cells[row[:, None], nearest.clip(max=CELLS - 1)]
    possible_mobile = origin[:, :, 3] != Kind.MINE
    possible_mobile &= origin[:, :, 3] != Kind.FLAG
    edge_hq = origin[:, :, 0] == Terrain.HEADQUARTERS
    enemy &= possible_mobile & ~edge_hq
    # Beyond immediate movement legality, a stationary piece can also be a
    # mine. Downweight these threats, plus opponents that have already revealed
    # an engineer weaker than our destination piece.
    stationary_rear = (origin[:, :, 4] == 0) & ((nearest % 30) // 5 >= 4)
    weights = np.where(stationary_rear, 0.5, 1.0)
    harmless = (origin[:, :, 3] == Kind.ENGINEER) & (kind[:, None] > Kind.ENGINEER)
    harmless &= kind[:, None] != Kind.BOMB
    weighted = np.where(enemy & ~harmless, weights, 0.0)
    return weighted.max(axis=1) * (cells[row, dst, 0] != Terrain.CAMP)


def _railguard_scores(observations, row, src, dst, kind, attack):
    score = _strategic_scores(observations, row, src, dst, kind, attack)
    cells = observations["cells"]
    danger = _rail_danger(cells, row, src, dst, kind)
    # The moving piece replaces the target. Its source is empty in this
    # approximation, which captures the long rail opened by moving away.
    score -= 0.19 * _PIECE_VALUE[kind] * danger
    return score


def heuristic_scores(name, observations, ids, offsets):
    """Return packed action scores for canonical, acting-seat observations."""
    if name not in ("greedy", "tactical", "strategic", "railguard"):
        raise ValueError(f"no deterministic scores for policy {name!r}")
    cells = observations["cells"]
    row = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    src, dst = np.divmod(ids, CELLS)
    kind = cells[row, src, _OWN_KIND]
    owners = cells[row, dst, 1]
    attack = owners >= 0  # Legal moves cannot capture a friendly piece.
    if name == "strategic":
        return _strategic_scores(observations, row, src, dst, kind, attack)
    if name == "railguard":
        return _railguard_scores(observations, row, src, dst, kind, attack)
    adjacent, distance = _geometry()
    progress = distance[src] - distance[dst]
    score = 0.16 * progress + 0.08 * (cells[row, dst, 0] == Terrain.CAMP)
    if np.any(attack):
        trades = _capture_values(cells, row[attack], kind[attack], dst[attack])
        score[attack] += (0.9 + 0.35 * trades if name == "greedy" else 0.45 + 0.65 * trades)
    if name == "tactical":
        padded = np.pad(cells[:, :, 1], ((0, 0), (0, 1)), constant_values=-1)
        neighbor_owners = padded[row[:, None], adjacent[dst]]
        threatened = (neighbor_owners == 1) | (neighbor_owners == 3)
        protected = cells[row, dst, 0] == Terrain.CAMP
        score -= 0.12 * _PIECE_VALUE[kind] * threatened.sum(axis=1) * ~protected
        score += 0.10 * (neighbor_owners == 2).sum(axis=1)

    # Penalize repeating a recently reversed move, without assuming every
    # previous own move was made by the piece currently at the source.
    for event in observations["history"][:, -8:].transpose(1, 0, 2):
        reversed_move = (event[row, 0] == 0) & (event[row, 1] == dst) & (event[row, 2] == src)
        score -= (0.32 if name == "greedy" else 0.65) * reversed_move
    return score


def choose_heuristic(name, observations, ids, offsets, rng):
    """Choose one action per row. Empty rows receive NO_ACTION."""
    if name not in HEURISTICS:
        raise ValueError(f"unknown heuristic {name!r}")
    counts = np.diff(offsets)
    active = np.flatnonzero(counts)
    actions = np.full(len(counts), NO_ACTION, dtype=np.int32)
    if not active.size:
        return actions
    if name == "random":
        actions[active] = ids[offsets[active] + rng.integers(counts[active])]
        return actions

    scores = heuristic_scores(name, observations, ids, offsets)
    # Compare secondary random keys only among exact score ties.
    ties = rng.random(len(ids))
    best_scores = np.maximum.reduceat(scores, offsets[active])
    repeated_scores = np.repeat(best_scores, counts[active])
    best_ties = np.where(scores == repeated_scores, ties, -1.0)
    for row in active:
        begin, end = offsets[row:row + 2]
        actions[row] = ids[begin + np.argmax(best_ties[begin:end])]
    return actions
