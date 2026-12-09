#include "engine/four_dark/batch.hpp"
#include "engine/four_dark/observation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace junqi;

void require(bool condition, const std::string &description) {
  if (!condition) {
    throw std::runtime_error(description);
  }
}

template <typename Function>
void require_rejected(Function &&function, const std::string &description) {
  try {
    function();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(description);
}

bool contains(const std::vector<Cell> &cells, Cell cell) {
  return std::ranges::find(cells, cell) != cells.end();
}

ActionId id(Cell src, Cell dst) {
  return action_id({src, dst});
}

void board_topology() {
  const auto &board = Board::get();
  std::array<std::bitset<kCells>, kCells> road{}, rail{};
  const auto edge = [](auto &graph, Cell a, Cell b) {
    graph[a].set(b);
    graph[b].set(a);
  };
  const auto camp = [](int local) {
    return local == 6 || local == 8 || local == 12 || local == 16 || local == 18;
  };
  // 从排、列和中央九宫格独立列出邻接关系，不读取生产实现的线路与射线。
  constexpr std::array entrances{
    std::array<Cell, 3>{120, 121, 122}, std::array<Cell, 3>{122, 125, 128},
    std::array<Cell, 3>{128, 127, 126}, std::array<Cell, 3>{126, 123, 120}};
  for (int seat = 0; seat < kSeats; ++seat) {
    for (int row = 0; row < 6; ++row) {
      for (int col = 0; col < 5; ++col) {
        const auto cell = sector_cell(seat, row, col);
        if (row < 5) {
          edge(road, cell, sector_cell(seat, row + 1, col));
        }
        if (col < 4) {
          edge(road, cell, sector_cell(seat, row, col + 1));
        }
        for (int next : {col - 1, col + 1}) {
          if (row < 5 && next >= 0 && next < 5 &&
              (camp(row * 5 + col) || camp((row + 1) * 5 + next))) {
            edge(road, cell, sector_cell(seat, row + 1, next));
          }
        }
        if (col < 4 && (row == 0 || row == 4)) {
          edge(rail, cell, sector_cell(seat, row, col + 1));
        }
        if (row < 4 && (col == 0 || col == 4)) {
          edge(rail, cell, sector_cell(seat, row + 1, col));
        }
      }
    }
    edge(rail, sector_cell(seat, 0, 4), sector_cell((seat + 1) % 4, 0, 0));
    for (int col = 0; col < 3; ++col) {
      edge(rail, sector_cell(seat, 0, 2 * col), entrances[seat][col]);
    }
  }
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      if (row < 2) {
        edge(rail, center_cell(row, col), center_cell(row + 1, col));
      }
      if (col < 2) {
        edge(rail, center_cell(row, col), center_cell(row, col + 1));
      }
    }
  }
  for (Cell src = 0; src < kCells; ++src) {
    const int local = src % 30;
    const auto expected_terrain = src >= 120                   ? Terrain::Center
                                  : camp(local)                ? Terrain::Camp
                                  : local == 26 || local == 28 ? Terrain::Headquarters
                                                               : Terrain::Station;
    require(board.terrain[src] == expected_terrain, "wrong terrain at cell " + std::to_string(src));
    Coordinates expected_coordinates;
    if (src < 120) {
      const int row = local / 5, col = local % 5;
      const std::array<Coordinates, 4> coordinates{
        Coordinates{6 + col, 5 - row}, Coordinates{11 + row, 6 + col},
        Coordinates{10 - col, 11 + row}, Coordinates{5 - row, 10 - col}};
      expected_coordinates = coordinates[src / 30];
    } else {
      expected_coordinates = {6 + 2 * ((src - 120) % 3), 6 + 2 * ((src - 120) / 3)};
    }
    require(board.coordinates[src] == expected_coordinates,
            "reference movement geometry requires correct absolute coordinates");
    for (Cell dst = 0; dst < kCells; ++dst) {
      require(contains(board.rail[src], dst) == rail[src][dst] &&
                contains(board.road[src], dst) == (road[src][dst] && !rail[src][dst]),
              "topology differs from independent grid construction");
    }
  }
  require(kCells == 129, "board must contain 120 home-sector cells and 9 central cells");
  std::size_t road_entries = 0;
  std::size_t rail_entries = 0;
  for (Cell cell = 0; cell < kCells; ++cell) {
    road_entries += board.road[cell].size();
    rail_entries += board.rail[cell].size();
  }
  require(road_entries == 2 * 196 && rail_entries == 2 * 92,
          "board edge totals differ from the frozen rules");
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const auto slots = board.deployment_cells(seat);
    require(slots.size() == 25, "each seat must have 25 deployment cells");
    for (std::size_t index = 0; index < slots.size(); ++index) {
      require(board.rotate(board.deployment_cells(0)[index], seat) == slots[index],
              "deployment slot order must be preserved by board rotation");
    }
  }

  for (Cell src = 0; src < kCells; ++src) {
    require(board.rotate(src, 4) == src, "four rotations must restore cell");
    require(board.rotate(board.rotate(src, 1), -1) == src, "rotation must be invertible");
    for (const auto *graph : {&board.road, &board.rail}) {
      const auto &adjacent = (*graph)[src];
      for (const auto dst : adjacent) {
        require(dst < kCells && src != dst, "invalid topology edge");
        require(contains((*graph)[dst], src), "topology edge is not reciprocal");
        require(contains((*graph)[board.rotate(src, 1)], board.rotate(dst, 1)),
                "topology edge is not rotationally symmetric");
      }
    }
    for (const auto &ray : board.rays[src]) {
      auto prev = src;
      for (auto cell : ray) {
        require(contains(board.rail[prev], cell), "ordinary ray contains a non-rail edge");
        prev = cell;
      }
    }
  }

  require(contains(board.road[0], 6), "diagonal camp entrance is missing");
  require(!contains(board.road[0], 7), "diagonal road connecting non-camp cells");
  require(contains(board.road[26], 21) && board.rail[26].empty(), "headquarters connectivity");
  require(contains(board.road[2], 7) && !contains(board.rail[2], 7), "interior link must be road");
  require(contains(board.rail[4], 30), "quarter-turn corner arc is missing");
  require(contains(board.rail[2], 121) && contains(board.rail[121], 124),
          "front-to-center railway is missing");
}

bool ordinary_continuation(const Board &board, Cell prev, Cell current, Cell next) {
  const auto a = board.coordinates[prev];
  const auto b = board.coordinates[current];
  const auto c = board.coordinates[next];
  const auto dx = b.x - a.x;
  const auto dy = b.y - a.y;
  const auto ex = c.x - b.x;
  const auto ey = c.y - b.y;
  if (dx * ey == dy * ex && dx * ex + dy * ey > 0) {
    return true;
  }
  constexpr std::array corner_triples{
    std::array<Cell, 3>{9, 4, 30},
    std::array<Cell, 3>{4, 30, 35},
  };
  for (const auto &triple : corner_triples) {
    for (int turn = 0; turn < kSeats; ++turn) {
      const auto left = board.rotate(triple[0], turn);
      const auto middle = board.rotate(triple[1], turn);
      const auto right = board.rotate(triple[2], turn);
      if (current == middle &&
          ((prev == left && next == right) || (prev == right && next == left))) {
        return true;
      }
    }
  }
  return false;
}

std::vector<ActionId> reference_actions(const State &state, bool stop_after_first = false) {
  if (state.done) {
    return {};
  }
  const auto &graph = Board::get();
  const auto empty = [&state](Cell cell) { return state.board[cell].seat == kNoSeat; };
  const auto camp = [](Cell cell) {
    const auto local = cell % 30;
    return cell < 120 && (local == 6 || local == 8 || local == 12 || local == 16 || local == 18);
  };
  std::vector<ActionId> result;
  for (Cell src = 0; src < kCells; ++src) {
    const auto mover = state.board[src];
    const auto local = src % 30;
    if (mover.seat != state.turn || mover.kind == Kind::Mine || mover.kind == Kind::Flag ||
        (src < 120 && (local == 26 || local == 28))) {
      continue;
    }
    std::array<bool, kCells> reachable{};
    const auto consider = [&](Cell dst) {
      if (dst != src &&
          (empty(dst) || (!camp(dst) && state.board[dst].seat % 2 != mover.seat % 2))) {
        reachable[dst] = true;
      }
    };
    for (auto dst : graph.road[src]) {
      consider(dst);
    }

    // Traverse the rail graph using the incoming segment. The production engine uses
    // precomputed paths for ordinary pieces, which this oracle deliberately never reads.
    std::queue<std::pair<Cell, Cell>> frontier;
    std::array<std::array<bool, kCells>, kCells> visited{};
    for (auto dst : graph.rail[src]) {
      frontier.emplace(src, dst);
      visited[src][dst] = true;
    }
    while (!frontier.empty()) {
      const auto [prev, current] = frontier.front();
      frontier.pop();
      consider(current);
      if (!empty(current)) {
        continue;
      }
      for (auto next : graph.rail[current]) {
        if (visited[current][next]) {
          continue;
        }
        if (mover.kind == Kind::Engineer || ordinary_continuation(graph, prev, current, next)) {
          frontier.emplace(current, next);
          visited[current][next] = true;
        }
      }
    }
    for (Cell dst = 0; dst < kCells; ++dst) {
      if (reachable[dst]) {
        result.push_back(id(src, dst));
        if (stop_after_first) {
          return result;
        }
      }
    }
  }
  return result;
}

// 独立按棋种含义判断战果，不使用引擎的战果表或枚举大小比较。
Outcome reference_combat(Kind attacker, Kind defender) {
  if (attacker == Kind::Bomb || defender == Kind::Bomb) {
    return Outcome::BothRemoved;
  }
  if (defender == Kind::Flag) {
    return Outcome::AttackerWins;
  }
  if (defender == Kind::Mine) {
    return attacker == Kind::Engineer ? Outcome::AttackerWins : Outcome::DefenderWins;
  }
  constexpr std::array ranks{Kind::Engineer,  Kind::Platoon,  Kind::Company,
                             Kind::Battalion, Kind::Regiment, Kind::Brigade,
                             Kind::Division,  Kind::Army,     Kind::Marshal};
  const auto attack_rank = std::ranges::find(ranks, attacker);
  const auto defense_rank = std::ranges::find(ranks, defender);
  return attack_rank == defense_rank
           ? Outcome::BothRemoved
           : (attack_rank > defense_rank ? Outcome::AttackerWins : Outcome::DefenderWins);
}

// 参考裁判只操作公开 State，独立完成走子、亮旗、清场、计数和轮转。
Event reference_step(State &state, ActionId action, bool last_flag_draw = false) {
  const auto [src, dst] = decode_action(action);
  const auto attacker = state.board[src];
  const auto defender = state.board[dst];
  Event event;
  event.actor = state.turn;
  event.move = {src, dst};
  event.outcome =
    defender.seat == kNoSeat ? Outcome::Quiet : reference_combat(attacker.kind, defender.kind);
  bool engineer = state.known_engineer[src];
  if (attacker.kind == Kind::Engineer) {
    auto ordinary = state;
    ordinary.board[src].kind = Kind::Company;
    engineer |= !std::ranges::binary_search(reference_actions(ordinary), action);
  }

  const auto clear = [&](Cell cell) {
    state.board[cell] = {};
    state.moved[cell] = false;
    state.known_engineer[cell] = false;
    state.capture_counts[cell] = 0;
  };
  const auto attacker_captures = state.capture_counts[src];
  clear(src);
  if (event.outcome == Outcome::Quiet || event.outcome == Outcome::AttackerWins) {
    state.board[dst] = attacker;
    state.moved[dst] = true;
    state.known_engineer[dst] = engineer;
    state.capture_counts[dst] = attacker_captures + (defender.seat != kNoSeat);
  } else if (event.outcome == Outcome::DefenderWins) {
    ++state.capture_counts[dst];
  } else if (event.outcome == Outcome::BothRemoved) {
    clear(dst);
  }

  for (const auto piece : {attacker, defender}) {
    const bool removed =
      piece.seat == attacker.seat
        ? event.outcome == Outcome::DefenderWins || event.outcome == Outcome::BothRemoved
        : event.outcome == Outcome::AttackerWins || event.outcome == Outcome::BothRemoved;
    if (piece.kind == Kind::Marshal && removed) {
      for (Cell cell = 0; cell < kCells; ++cell) {
        if (state.board[cell] == Piece{piece.seat, Kind::Flag}) {
          state.revealed_flags[piece.seat] = event.revealed_flags[piece.seat] = cell;
        }
      }
    }
  }
  const auto eliminate = [&](Seat seat, EliminationReason reason) {
    state.alive[seat] = false;
    state.elimination_reasons[seat] = reason;
    state.revealed_flags[seat] = kNoCell;
    event.eliminated |= 1U << seat;
    for (Cell cell = 0; cell < kCells; ++cell) {
      if (state.board[cell].seat == seat) {
        clear(cell);
      }
    }
  };
  if (defender.kind == Kind::Flag) {
    eliminate(defender.seat, EliminationReason::FlagCaptured);
  }
  ++state.ply;
  state.quiet_plies = event.outcome == Outcome::Quiet ? state.quiet_plies + 1 : 0;

  const auto terminal = [&] {
    std::array<unsigned, 2> live{};
    for (Seat seat = 0; seat < kSeats; ++seat) {
      live[seat % 2] += state.alive[seat];
    }
    if (live[0] && live[1]) {
      return false;
    }
    state.done = true;
    state.turn = kNoSeat;
    state.winner = live[0] ? 0 : (live[1] ? 1 : -1);
    state.terminal_reason = TerminalReason::TeamEliminated;
    return true;
  };
  const bool finished = terminal();
  if (!finished || (last_flag_draw && defender.kind == Kind::Flag)) {
    // 同一次走子造成的退场，要在清除任何无走法席位之前统一判断。
    auto before_eliminations = state;
    before_eliminations.done = false;
    std::array<bool, kSeats> immobile{};
    for (Seat seat = 0; seat < kSeats; ++seat) {
      before_eliminations.turn = seat;
      immobile[seat] = state.alive[seat] && reference_actions(before_eliminations, true).empty();
    }
    const Seat ally = static_cast<Seat>((attacker.seat + kSeats / 2) % kSeats);
    const bool capture_team_mobile = (state.alive[attacker.seat] && !immobile[attacker.seat]) ||
                                     (state.alive[ally] && !immobile[ally]);
    if (!finished || !capture_team_mobile) {
      for (Seat seat = 0; seat < kSeats; ++seat) {
        if (immobile[seat]) {
          eliminate(seat, EliminationReason::NoLegalMove);
        }
      }
    }
  }
  if (!terminal()) {
    if (state.quiet_plies == kQuietLimit) {
      state.done = true;
      state.turn = kNoSeat;
      state.winner = -1;
      state.terminal_reason = TerminalReason::NoCollisionLimit;
    } else {
      Seat next = static_cast<Seat>((attacker.seat + 1) % kSeats);
      while (!state.alive[next]) {
        next = static_cast<Seat>((next + 1) % kSeats);
      }
      state.turn = next;
    }
  }
  event.done = state.done;
  event.winner = state.winner;
  return event;
}

bool reference_placement(Cell local, Kind kind) {
  return kind == Kind::Flag   ? local == 26 || local == 28
         : kind == Kind::Mine ? local >= 20
         : kind == Kind::Bomb ? local >= 5
                              : static_cast<unsigned>(kind) < 9;
}

// 用通用二分图匹配验证剩余棋子能否填入剩余格点，不复用生产实现的容量公式。
std::uint16_t reference_deployment(Seat seat, std::span<const Kind> prefix) {
  constexpr std::array<unsigned, 12> inventory{3, 3, 3, 2, 2, 2, 2, 1, 1, 3, 2, 1};
  std::vector<Cell> cells;
  for (Cell cell = 0; cell < 30; ++cell) {
    if (cell != 6 && cell != 8 && cell != 12 && cell != 16 && cell != 18) {
      cells.push_back(cell);
    }
  }
  auto remaining = inventory;
  for (Kind kind : prefix) {
    --remaining[static_cast<unsigned>(kind)];
  }
  if (prefix.size() == cells.size()) {
    return 0;
  }
  std::uint16_t mask = 0;
  for (unsigned kind = 0; kind < inventory.size(); ++kind) {
    if (!remaining[kind] || !reference_placement(cells[prefix.size()], static_cast<Kind>(kind))) {
      continue;
    }
    --remaining[kind];
    std::vector<Kind> pieces;
    for (unsigned other = 0; other < inventory.size(); ++other) {
      pieces.insert(pieces.end(), remaining[other], static_cast<Kind>(other));
    }
    ++remaining[kind];
    std::array<int, 25> matched;
    matched.fill(-1);
    const auto augment = [&](auto &&self, int piece, std::bitset<25> &visited) -> bool {
      for (std::size_t slot = prefix.size() + 1; slot < cells.size(); ++slot) {
        if (visited[slot] || !reference_placement(cells[slot], pieces[piece])) {
          continue;
        }
        visited[slot] = true;
        if (matched[slot] < 0 || self(self, matched[slot], visited)) {
          matched[slot] = piece;
          return true;
        }
      }
      return false;
    };
    bool feasible = true;
    for (std::size_t piece = 0; piece < pieces.size(); ++piece) {
      std::bitset<25> visited;
      if (!augment(augment, static_cast<int>(piece), visited)) {
        feasible = false;
        break;
      }
    }
    if (feasible) {
      mask |= 1U << kind;
    }
  }
  // 四席部署格点局部顺序相同，参考算法无需读取生产棋盘的格点列表。
  require(seat < kSeats, "invalid seat in deployment reference");
  return mask;
}

State fixture() {
  State state{};
  state.alive.fill(true);
  state.revealed_flags.fill(kNoCell);
  state.turn = 0;
  state.winner = -1;
  // Each sector has an exposed fallback mover and a stationary flag.
  for (Seat seat = 0; seat < kSeats; ++seat) {
    state.board[sector_cell(seat, 5, 1)] = {seat, Kind::Flag};
    state.board[sector_cell(seat, 5, 4)] = {seat, Kind::Platoon};
  }
  return state;
}

void movement_examples() {
  auto state = fixture();
  state.board[24] = {0, Kind::Company};
  auto game = Game::from_position(state);
  require(game.is_legal(id(24, 50)), "ordinary piece must follow a corner arc");
  state.board[30] = {1, Kind::Platoon};
  game = Game::from_position(state);
  require(game.is_legal(id(24, 30)), "rail traversal must permit attack at first blocker");
  require(!game.is_legal(id(24, 50)), "ordinary piece cannot continue through a blocker");

  state = fixture();
  state.board[2] = {0, Kind::Company};
  game = Game::from_position(state);
  require(game.is_legal(id(2, 62)), "ordinary piece should cross the center on a straight rail");
  require(!game.is_legal(id(2, 125)), "ordinary piece must not turn a corner at a junction");
  state.board[2].kind = Kind::Engineer;
  game = Game::from_position(state);
  require(game.is_legal(id(2, 125)), "engineer should turn a rail junction");
  game.step(id(2, 125));
  const auto view = observe(game, 1);
  require(view.cells[125 * kCellFeatures + 5] == 1,
          "engineer-only move must be inferable from public endpoints");

  state = fixture();
  state.board[0] = {0, Kind::Company};
  state.board[6] = {1, Kind::Platoon};
  state.board[28] = {0, Kind::Marshal};
  state.board[20] = {0, Kind::Mine};
  state.board[124] = {2, Kind::Platoon};
  state.board[123] = {0, Kind::Company};
  game = Game::from_position(state);
  require(!game.is_legal(id(0, 6)), "occupied camps must not be attackable");
  require(!game.is_legal(id(28, 23)), "pieces in headquarters must not move");
  require(!game.is_legal(id(20, 21)), "mines must not move");
  require(!game.is_legal(id(123, 124)), "allied pieces must not be attackable");
  require(!game.is_legal(id(26, 21)), "flags must not move");
  require(!game.is_legal(static_cast<ActionId>(29) * kCells + 29), "null move must not be legal");
}

void exhaustive_movement_boundaries() {
  std::size_t compared = 0;
  // 单个阻挡子遍历所有格点与本席、对家、敌方身份，覆盖绕路和首个阻挡终点。
  for (Kind kind : {Kind::Company, Kind::Engineer}) {
    for (Cell src = 0; src < kCells; ++src) {
      const auto check = [&](Cell blocker, Seat owner) {
        State state;
        state.board[src] = {0, kind};
        if (blocker != kNoCell) {
          state.board[blocker] = {owner, Kind::Mine};
        }
        std::bitset<kCells> expected;
        for (auto action : reference_actions(state)) {
          expected.set(decode_action(action).dst);
        }
        const auto actual = movement_destinations(state.board, src, state.board[src]);
        require(actual == expected, "single-blocker movement mismatch at source " +
                                      std::to_string(src) + " blocker " + std::to_string(blocker));
        require(!actual[src], "railway cycles must never permit a null move");
        ++compared;
      };
      check(kNoCell, kNoSeat);
      for (Cell blocker = 0; blocker < kCells; ++blocker) {
        if (blocker != src) {
          for (Seat owner : {0, 1, 2}) {
            check(blocker, owner);
          }
        }
      }
    }
  }
  std::cout << "Movement oracle agreed on " << compared << " empty/single-blocker positions.\n";
}

void exhaustive_combat_boundaries() {
  std::size_t compared = 0;
  for (Seat actor = 0; actor < kSeats; ++actor) {
    const Seat opponent = static_cast<Seat>((actor + 1) % kSeats);
    const Cell src = sector_cell(opponent, 4, 1);
    const Cell dst = sector_cell(opponent, 5, 1);
    for (unsigned attack = 0; attack < kKindCount; ++attack) {
      if (attack == static_cast<unsigned>(Kind::Mine) ||
          attack == static_cast<unsigned>(Kind::Flag)) {
        continue;
      }
      for (unsigned defense = 0; defense < kKindCount; ++defense) {
        auto state = fixture();
        state.turn = actor;
        state.quiet_plies = kQuietLimit - 1;
        state.board[src] = {actor, static_cast<Kind>(attack)};
        state.board[dst] = {opponent, static_cast<Kind>(defense)};
        if (defense != static_cast<unsigned>(Kind::Flag)) {
          state.board[sector_cell(opponent, 5, 3)] = {opponent, Kind::Flag};
        }
        auto game = Game::from_position(state);
        auto expected = game.state();
        const auto event = reference_step(expected, id(src, dst));
        game.step(id(src, dst));
        require(game.state() == expected && game.history().back() == event,
                "combat transition mismatch for attacker " + std::to_string(attack) + " defender " +
                  std::to_string(defense) + " seat " + std::to_string(actor));
        require(
          game.state().quiet_plies == 0 && !game.done(),
          "combat on the last quiet ply must reset quiet count, including a single flag exit");
        for (Seat viewer = 0; viewer < kSeats; ++viewer) {
          for (Cell cell = 0; cell < kCells; ++cell) {
            const auto piece = game.state().board[cell];
            require(piece.seat == kNoSeat ? game.piece_support(viewer)[cell] == 0
                                          : (game.piece_support(viewer)[cell] &
                                             (1U << static_cast<unsigned>(piece.kind))) != 0,
                    "combat inference excluded the surviving true kind");
          }
        }
        ++compared;
      }
    }
  }
  std::cout << "Combat oracle agreed on " << compared << " kind/seat combinations.\n";
}

void combat_examples() {
  struct Collision {
    Kind attacker;
    Kind defender;
    Outcome outcome;
    Seat survivor;
  };
  constexpr std::array examples{
    Collision{Kind::Company, Kind::Platoon, Outcome::AttackerWins, 0},
    Collision{Kind::Platoon, Kind::Company, Outcome::DefenderWins, 1},
    Collision{Kind::Company, Kind::Company, Outcome::BothRemoved, kNoSeat},
    Collision{Kind::Engineer, Kind::Mine, Outcome::AttackerWins, 0},
    Collision{Kind::Army, Kind::Mine, Outcome::DefenderWins, 1},
    Collision{Kind::Bomb, Kind::Mine, Outcome::BothRemoved, kNoSeat},
    Collision{Kind::Marshal, Kind::Bomb, Outcome::BothRemoved, kNoSeat},
    Collision{Kind::Bomb, Kind::Marshal, Outcome::BothRemoved, kNoSeat},
    Collision{Kind::Marshal, Kind::Marshal, Outcome::BothRemoved, kNoSeat},
    Collision{Kind::Marshal, Kind::Mine, Outcome::DefenderWins, 1},
  };
  for (const auto &example : examples) {
    auto state = fixture();
    state.board[124] = {0, example.attacker};
    state.board[125] = {1, example.defender};
    state.quiet_plies = 17;
    auto game = Game::from_position(state);
    game.step(id(124, 125));
    const auto &event = game.history().back();
    require(event.actor == 0 && event.outcome == example.outcome, "wrong collision result");
    require(game.state().board[124].seat == kNoSeat, "collision left mover on source cell");
    require(game.state().board[125].seat == example.survivor, "wrong collision survivor");
    require(game.state().quiet_plies == 0, "combat must reset quiet-move count");
    if (example.attacker == Kind::Marshal) {
      require(event.revealed_flags[0] == 26 && game.state().revealed_flags[0] == 26,
              "loss of a Marshal must reveal the seat's flag");
      require(observe(game, 1).cells[26 * kCellFeatures + 3] ==
                static_cast<std::int16_t>(Kind::Flag),
              "flag must be public after reveal");
    }
    for (Seat owner = 0; owner < kSeats; ++owner) {
      if (event.revealed_flags[owner] == kNoCell) {
        continue;
      }
      for (Seat viewer = 0; viewer < kSeats; ++viewer) {
        for (Cell cell = 0; cell < kCells; ++cell) {
          if (game.state().board[cell].seat == owner) {
            require(
              !(game.piece_support(viewer)[cell] & (1U << static_cast<unsigned>(Kind::Marshal))),
              "Marshal reveal must constrain all pieces for every observer");
          }
        }
      }
    }
  }
}

void termination_examples() {
  auto state = fixture();
  state.board[29] = Piece{};
  state.board[51] = {0, Kind::Bomb};
  auto game = Game::from_position(state);
  game.step(id(51, 56));
  require(!game.done() && game.turn() == 2 && !game.state().alive[0],
          "a first flag capture must continue play after any same-event seat exits");
  require(game.history().back().outcome == Outcome::BothRemoved, "bomb must die taking flag");
  require((game.history().back().eliminated & (1 << 1)) != 0, "flag loss must eliminate its seat");
  require(game.state().elimination_reasons[1] == EliminationReason::FlagCaptured &&
            game.state().terminal_reason == TerminalReason::None,
          "losing one flag must record a seat exit without ending the match");
  require(
    std::ranges::none_of(game.state().board, [](const Piece &piece) { return piece.seat == 1; }),
    "defeated seat must be removed from board");

  state = fixture();
  state.alive[3] = false;
  state.board[29] = Piece{};
  state.board[116] = Piece{};
  state.board[119] = Piece{};
  state.board[51] = {0, Kind::Bomb};
  game = Game::from_position(state);
  game.step(id(51, 56));
  require(game.done() && game.winner() == 0 && game.turn() == kNoSeat,
          "a mobile teammate must preserve the win after the last opposing flag is destroyed");
  require(game.state().terminal_reason == TerminalReason::TeamEliminated &&
            game.state().elimination_reasons[1] == EliminationReason::FlagCaptured &&
            game.state().elimination_reasons[3] == EliminationReason::Unknown,
          "a last-flag win must preserve the respective seat exit reasons");
  require(game.legal_actions().empty(), "terminal game has legal actions");
  require(game.check_action(id(29, 24)) == ActionError::GameFinished,
          "terminal game must explain rejected moves");

  // 本席最后一枚可动棋子夺末旗后，双亡或留在大本营都可能使整队无棋可走。
  state.board[89] = Piece{};
  state.quiet_plies = kQuietLimit - 1;
  for (const auto [kind, outcome] : {std::pair{Kind::Bomb, Outcome::BothRemoved},
                                     std::pair{Kind::Platoon, Outcome::AttackerWins}}) {
    state.board[51] = {0, kind};
    state.capture_counts[51] = 2;
    for (const bool immediate : {false, true}) {
      game = Game::from_position(state, immediate, false);
      game.step(id(51, 56));
      require(game.done() && game.winner() == 0 && game.history().back().eliminated == 0b0010,
              "historical last-flag wins must replay under either no-move timing rule");
      require(kind == Kind::Bomb || game.state().capture_counts[56] == 3,
              "a living flag captor must retain its count when historical rules award a win");

      game = Game::from_position(state, immediate, true);
      auto expected = game.state();
      const auto event = reference_step(expected, id(51, 56), true);
      game.step(id(51, 56));
      require(game.state() == expected && game.history().back() == event,
              "the last-flag terminal state must match the independent oracle");
      require(game.done() && game.winner() == -1 && game.turn() == kNoSeat &&
                game.state().terminal_reason == TerminalReason::TeamEliminated &&
                game.state().quiet_plies == 0 && event.outcome == outcome &&
                event.eliminated == (immediate ? 0b0011 : 0b0111) && event.done &&
                event.winner == -1,
              "the last flag must cause a draw if neither capturing seat can move afterward");
      require(
        game.state().elimination_reasons[0] == EliminationReason::NoLegalMove &&
          game.state().elimination_reasons[1] == EliminationReason::FlagCaptured &&
          game.state().elimination_reasons[2] == EliminationReason::NoLegalMove &&
          std::ranges::none_of(game.state().alive, [](bool alive) { return alive; }) &&
          std::ranges::all_of(game.state().board, [](Piece piece) { return piece == Piece{}; }) &&
          game.state().capture_counts == CaptureCounts{},
        "the draw must clear both immobilized seats and their counts");
    }
  }

  // 对家的余子只能走进旗位，必须按碰撞后的格点占用判断这一走法。
  state.board[50] = {2, Kind::Mine};
  state.board[55] = {2, Kind::Platoon};
  for (const auto [kind, winner] : {std::pair{Kind::Bomb, 0}, std::pair{Kind::Platoon, -1}}) {
    state.board[51] = {0, kind};
    game = Game::from_position(state, true, true);
    game.step(id(51, 56));
    require(game.done() && game.winner() == winner,
            "a teammate's only exit must be evaluated on the settled board");
  }

  state = fixture();
  state.board[59] = {1, Kind::Mine};
  game = Game::from_position(state);
  require(game.turn() == 0 && !game.state().alive[1] &&
            game.state().elimination_reasons[1] == EliminationReason::NoLegalMove &&
            game.ply() == 0 && game.history().empty(),
          "opening must eliminate an immobile seat even before its turn");
  game.step(id(29, 24));
  require(game.turn() == 2 && game.history().back().eliminated == 0,
          "the first move must skip a seat already eliminated in the opening");

  // 无合法走法也可能淘汰敌队最后一席，不一定由吃旗触发终局。
  state.board[119] = {3, Kind::Mine};
  game = Game::from_position(state);
  require(game.done() && game.winner() == 0 && game.turn() == kNoSeat &&
            game.state().terminal_reason == TerminalReason::TeamEliminated &&
            game.state().elimination_reasons[1] == EliminationReason::NoLegalMove &&
            game.state().elimination_reasons[3] == EliminationReason::NoLegalMove &&
            game.ply() == 0 && game.history().empty(),
          "an immobilized team must lose before any opening move");

  state = fixture();
  state.quiet_plies = kQuietLimit - 1;
  game = Game::from_position(state);
  game.step(id(29, 24));
  require(game.done() && game.winner() == -1, "the last quiet ply must cause a draw");
  require(game.state().terminal_reason == TerminalReason::NoCollisionLimit,
          "quiet draw must have a distinct terminal reason");

  // 北席最后一枚活动棋子进入对家大本营，同时堵住南席最后一子的唯一出口。
  state.board[83] = state.board[29];
  state.board[29] = {};
  state.board[84] = {2, Kind::Mine};
  game = Game::from_position(state);
  require(game.state().alive[0] && game.state().alive[2],
          "both allied seats must be able to move before headquarters entry");
  game.step(id(83, 88));
  require(game.done() && game.winner() == 1 && game.ply() == 1 &&
            game.state().quiet_plies == kQuietLimit && game.state().turn == kNoSeat &&
            game.state().terminal_reason == TerminalReason::TeamEliminated &&
            game.state().elimination_reasons[0] == EliminationReason::NoLegalMove &&
            game.state().elimination_reasons[2] == EliminationReason::NoLegalMove &&
            game.history().back().eliminated == ((1U << 0) | (1U << 2)),
          "both allied seats must exit on the same position before a quiet draw");

  state = fixture();
  state.board[29] = {0, Kind::Mine};
  game = Game::from_position(state);
  require(game.turn() == 1 && game.state().elimination_reasons[0] == EliminationReason::NoLegalMove,
          "opening no-move elimination must be recorded without a prior event");
}

void capture_count_examples() {
  auto state = fixture();
  state.board[4] = {0, Kind::Division};
  state.board[30] = {1, Kind::Company};
  state.board[34] = {1, Kind::Company};
  state.capture_counts[4] = 2;
  state.capture_counts[30] = 4;
  state.capture_counts[34] = 1;
  auto game = Game::from_position(state);
  game.step(id(4, 30));
  require(game.state().capture_counts[4] == 0 && game.state().capture_counts[30] == 3,
          "attacking winner must keep its own count and gain one");
  game.step(id(34, 30));
  require(game.state().capture_counts[34] == 0 && game.state().capture_counts[30] == 4,
          "defending winner must gain one without inheriting the attacker's count");
  game.step(id(89, 84));
  game.step(id(119, 114));
  game.step(id(30, 31));
  CaptureCounts expected{};
  expected[31] = 4;
  require(game.state().capture_counts == expected, "a quiet move must transfer the count");
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    require(observe(game, viewer, 0, false).capture_counts == expected,
            "all seats must see the public count without reading history");
    CaptureCounts rotated{};
    rotated[Board::get().rotate(31, -static_cast<int>(viewer))] = 4;
    require(observe(game, viewer, 0, true).capture_counts == rotated,
            "capture counts must rotate with their pieces");
  }

  state.board[4].kind = Kind::Company;
  game = Game::from_position(state);
  game.step(id(4, 30));
  require(game.state().capture_counts[4] == 0 && game.state().capture_counts[30] == 0 &&
            game.state().capture_counts[34] == 1,
          "a double removal must clear both counts and preserve unrelated pieces");

  state = fixture();
  state.board[51] = {0, Kind::Platoon};
  state.capture_counts[51] = 2;
  state.capture_counts[59] = 3;
  game = Game::from_position(state);
  game.step(id(51, 56));
  expected = {};
  expected[56] = 3;
  require(game.state().capture_counts == expected,
          "the direct flag capture credits one piece and the seat clear credits none");
}

void compound_rule_boundaries() {
  // 重复局面不提前判和，严格按实际走子累计到上限；查询不计步。
  auto game = Game::from_position(fixture());
  for (unsigned ply = 0; ply < kQuietLimit; ++ply) {
    const Seat seat = static_cast<Seat>(ply % 4);
    const bool returning = (ply / 4) % 2;
    const auto source = sector_cell(seat, returning ? 4 : 5, 4);
    const auto target = sector_cell(seat, returning ? 5 : 4, 4);
    require(game.turn() == seat && !game.done(), "quiet loop ended or changed turn too early");
    for (int query = 0; query < 3; ++query) {
      require(game.is_legal(id(source, target)), "quiet loop move became illegal");
    }
    game.step(id(source, target));
    require(game.ply() == ply + 1 && game.state().quiet_plies == ply + 1,
            "only executed moves may increase quiet count");
  }
  require(game.done() && game.winner() == -1 &&
            game.state().terminal_reason == TerminalReason::NoCollisionLimit,
          "repeated quiet loop must finish exactly at the quiet limit");

  // 无论本阵、对家还是敌阵，大本营中的可动子力进入后均不可再移出。
  for (Seat home = 0; home < kSeats; ++home) {
    auto state = fixture();
    const auto source = sector_cell(home, 4, 3);
    const auto headquarters = sector_cell(home, 5, 3);
    state.board[source] = {0, Kind::Company};
    game = Game::from_position(state);
    game.step(id(source, headquarters));
    for (int other = 0; other < 3; ++other) {
      game.step(game.legal_actions().front());
    }
    require(game.turn() == 0 && game.state().moved[headquarters] &&
              game.check_action(id(headquarters, source)) == ActionError::HeadquartersExit,
            "headquarters must immobilize an entering piece in every sector");
  }

  auto state = fixture();
  state.board[0] = {0, Kind::Company};
  state.board[7] = {1, Kind::Company};
  game = Game::from_position(state);
  game.step(id(0, 6));
  require(game.check_action(id(7, 6)) == ActionError::CampProtected,
          "a newly occupied camp must immediately protect its occupant");

  // 北席和西席的最后一枚活动棋子同归于尽，两席须在东席接手前退场。
  state = fixture();
  state.board[124] = state.board[29];
  state.board[125] = state.board[119];
  state.board[29] = {};
  state.board[119] = {};
  game = Game::from_position(state);
  auto expected = game.state();
  const auto event = reference_step(expected, id(124, 125));
  game.step(id(124, 125));
  require(game.state() == expected && game.history().back() == event && !game.done() &&
            game.turn() == 1 && game.ply() == 1 && game.history().size() == 1 &&
            game.state().quiet_plies == 0 && event.eliminated == ((1U << 0) | (1U << 3)) &&
            game.state().elimination_reasons[0] == EliminationReason::NoLegalMove &&
            game.state().elimination_reasons[3] == EliminationReason::NoLegalMove,
          "last mobile losses must eliminate the mover and out-of-turn defender in one event");
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    const auto &support = game.piece_support(viewer);
    require(support[26] == 0 && support[116] == 0,
            "immediately eliminated seats must lose all identity candidates");
  }

  // 对家已退场时，两队最后一枚活动棋子同归于尽，两队同时退场。
  state.alive[1] = state.alive[2] = false;
  for (Cell cell : {56, 59, 86, 89}) {
    state.board[cell] = {};
  }
  game = Game::from_position(state);
  game.step(id(124, 125));
  require(game.done() && game.winner() == -1 && game.turn() == kNoSeat &&
            game.state().terminal_reason == TerminalReason::TeamEliminated &&
            game.history().back().eliminated == ((1U << 0) | (1U << 3)),
          "simultaneous loss of both teams must finish the game as a team-elimination draw");

  // 司令双亡后，该席可能同一步无棋可走：历史保留亮旗，盘面清除已退场军旗。
  state = fixture();
  state.board[50] = {0, Kind::Bomb};
  state.board[55] = {1, Kind::Marshal};
  state.moved.set(55);
  state.board[59] = {};
  game = Game::from_position(state);
  game.step(id(50, 55));
  require(game.history().back().revealed_flags[1] == 56 &&
            game.history().back().eliminated == (1U << 1) &&
            game.state().revealed_flags[1] == kNoCell &&
            game.state().elimination_reasons[1] == EliminationReason::NoLegalMove,
          "Marshal reveal and immediate no-move exit must both be recorded correctly");
  for (Cell cell = 0; cell < kCells; ++cell) {
    if (cell >= 30 && cell < 60) {
      require(!game.state().known_engineer[cell] && !game.state().moved[cell],
              "seat cleanup retained public piece flags");
    }
  }
}

void illegal_action_reasons() {
  auto state = fixture();
  state.board[0] = {0, Kind::Company};
  state.board[6] = {1, Kind::Platoon};
  state.board[28] = {0, Kind::Marshal};
  state.board[20] = {0, Kind::Mine};
  state.board[123] = {0, Kind::Company};
  state.board[124] = {2, Kind::Platoon};
  auto game = Game::from_position(state);
  const std::array examples{std::pair{kNoAction, ActionError::OutOfRange},
                            std::pair{ActionId{kCells * kCells}, ActionError::OutOfRange},
                            std::pair{ActionId{29 * kCells + 29}, ActionError::SameSquare},
                            std::pair{id(5, 0), ActionError::EmptySource},
                            std::pair{id(59, 54), ActionError::NotYourTurn},
                            std::pair{id(20, 21), ActionError::ImmobilePiece},
                            std::pair{id(26, 21), ActionError::ImmobilePiece},
                            std::pair{id(28, 23), ActionError::HeadquartersExit},
                            std::pair{id(123, 124), ActionError::AlliedDestination},
                            std::pair{id(0, 6), ActionError::CampProtected},
                            std::pair{id(0, 7), ActionError::Unreachable},
                            std::pair{id(29, 24), ActionError::None}};
  for (const auto &[action, reason] : examples) {
    require(game.check_action(action) == reason, "wrong action diagnostic");
    require(game.is_legal(action) == (reason == ActionError::None),
            "diagnostics and execution legality must agree");
    if (reason != ActionError::None) {
      const auto before = game.state();
      require_rejected([&] { game.step(action); }, "illegal action was accepted");
      require(game.state() == before && game.history().empty(),
              "diagnostic failure must not advance any state");
    }
  }

  state = fixture();
  state.board[2] = {0, Kind::Company};
  game = Game::from_position(state);
  require(game.check_action(id(2, 125)) == ActionError::Unreachable,
          "ordinary railway turns must be rejected by the shared movement rules");
  state.board[2].kind = Kind::Engineer;
  game = Game::from_position(state);
  require(game.check_action(id(2, 125)) == ActionError::None,
          "engineer turns must remain legal in diagnostics");
  state.board[121] = {1, Kind::Company};
  state.board[1] = {2, Kind::Platoon};
  state.board[3] = {2, Kind::Company};
  game = Game::from_position(state);
  require(game.check_action(id(2, 62)) == ActionError::Unreachable,
          "blocked railway must remain unreachable even for an engineer");
}

void deployment_and_ids() {
  constexpr std::array<std::uint8_t, 12> inventory{3, 3, 3, 2, 2, 2, 2, 1, 1, 3, 2, 1};
  require(kInventory == inventory && kLayoutSize == 25, "piece inventory differs from JJ rules");
  std::mt19937_64 rng(920117);
  for (int iteration = 0; iteration < 24; ++iteration) {
    Layouts layouts;
    for (Seat seat = 0; seat < kSeats; ++seat) {
      auto &layout = layouts[seat];
      for (std::size_t slot = 0; slot < layout.size(); ++slot) {
        const auto mask = deployment_mask(seat, std::span<const Kind>(layout).first(slot));
        std::vector<Kind> choices;
        for (std::size_t kind = 0; kind < kKindCount; ++kind) {
          if ((mask & (std::uint16_t{1} << kind)) != 0) {
            choices.push_back(static_cast<Kind>(kind));
          }
        }
        require(!choices.empty(), "valid sequential placement reached a dead end");
        layout[slot] = choices[rng() % choices.size()];
      }
    }
    const Game game(layouts);
    require(!game.done(), "masked full layout should create a live game");
  }

  constexpr auto flag_bit = std::uint16_t{1} << static_cast<unsigned>(Kind::Flag);
  std::size_t prefix_checks = 0;
  for (std::uint64_t seed = 0; seed < 24; ++seed) {
    const auto layouts = random_layouts(seed);
    for (Seat seat = 0; seat < kSeats; ++seat) {
      auto prefix = std::span<const Kind>(layouts[seat]).first(0);
      for (const auto piece : layouts[seat]) {
        const auto mask = deployment_mask(seat, prefix);
        require(mask == reference_deployment(seat, prefix),
                "deployment mask differs from independent matching oracle");
        ++prefix_checks;
        require((mask & (std::uint16_t{1} << static_cast<unsigned>(piece))) != 0,
                "valid full layout must be reachable using deployment masks");
        prefix = std::span<const Kind>(layouts[seat]).first(prefix.size() + 1);
      }
      require(deployment_mask(seat, prefix) == 0, "complete layout must have an empty mask");
    }
  }
  const auto slots = Board::get().deployment_cells(0);
  const auto last_flag_slot = std::ranges::find(slots, 28);
  auto layout = random_layouts(281)[0];
  if (const auto first_flag = std::ranges::find(layout, Kind::Flag);
      first_flag - layout.begin() != last_flag_slot - slots.begin()) {
    std::swap(*first_flag, layout[static_cast<std::size_t>(last_flag_slot - slots.begin())]);
  }
  const auto forced_prefix =
    std::span<const Kind>(layout).first(static_cast<std::size_t>(last_flag_slot - slots.begin()));
  require(deployment_mask(0, forced_prefix) == flag_bit,
          "final flag slot must not accept a locally legal but infeasible placement");
  auto invalid = random_layouts(281);
  invalid[0][0] = Kind::Flag;
  require_rejected([&] { const Game game(invalid); }, "invalid deployment was accepted");

  // 保持库存不变，交换每种棋子到每个布阵位置，单独检查部署位置限制。
  std::size_t placements = 0;
  const auto base = random_layouts(87621);
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const auto cells = Board::get().deployment_cells(seat);
    for (std::size_t slot = 0; slot < kLayoutSize; ++slot) {
      for (unsigned kind = 0; kind < kKindCount; ++kind) {
        auto layouts = base;
        const auto other = static_cast<std::size_t>(
          std::ranges::find(layouts[seat], static_cast<Kind>(kind)) - layouts[seat].begin());
        std::swap(layouts[seat][slot], layouts[seat][other]);
        const bool legal = reference_placement(cells[slot] % 30, layouts[seat][slot]) &&
                           reference_placement(cells[other] % 30, layouts[seat][other]);
        if (legal) {
          const Game game(layouts);
          require(!game.done(), "legal deployment swap unexpectedly finished a game");
        } else {
          require_rejected([&] { const Game game(layouts); }, "illegal deployment swap accepted");
        }
        ++placements;
      }
    }
    // 位置合法但库存错误的输入也必须拒绝，不能只校验特殊棋子的位置。
    for (unsigned kind = 0; kind < kKindCount; ++kind) {
      auto layouts = base;
      for (std::size_t slot = 0; slot < kLayoutSize; ++slot) {
        if (layouts[seat][slot] != static_cast<Kind>(kind) &&
            reference_placement(cells[slot] % 30, static_cast<Kind>(kind))) {
          layouts[seat][slot] = static_cast<Kind>(kind);
          break;
        }
      }
      require_rejected([&] { const Game game(layouts); }, "wrong inventory accepted");
    }
  }
  for (Kind kind : {Kind::Unknown, static_cast<Kind>(255)}) {
    auto layouts = base;
    layouts[0][0] = kind;
    require_rejected([&] { const Game game(layouts); }, "invalid kind caused unchecked indexing");
  }
  const std::array<Kind, 4> too_many_engineers{Kind::Engineer, Kind::Engineer, Kind::Engineer,
                                               Kind::Engineer};
  require_rejected([&] { deployment_mask(0, too_many_engineers); }, "prefix exceeds inventory");
  const std::array<Kind, 26> too_long{};
  require_rejected([&] { deployment_mask(0, too_long); }, "oversized prefix accepted");
  require_rejected([&] { deployment_mask(kNoSeat, {}); }, "invalid deployment seat accepted");
  std::cout << "Deployment oracle checked " << placements << " swaps and " << prefix_checks
            << " prefix masks with independent matching.\n";

  for (Cell src = 0; src < kCells; ++src) {
    for (Cell dst = 0; dst < kCells; ++dst) {
      if (src == dst) {
        continue;
      }
      const auto action = id(src, dst);
      const auto decoded = decode_action(action);
      require(decoded.src == src && decoded.dst == dst, "action ID must round trip");
      require(transform_action(transform_action(action, 1), -1) == action,
              "rotating action and rotating back must round trip");
    }
  }
}

void hidden_information() {
  auto left = fixture();
  left.board[30] = {1, Kind::Marshal};
  left.board[31] = {1, Kind::Army};
  left.board[60] = {2, Kind::Company};
  left.board[61] = {2, Kind::Battalion};
  left.board[0] = {0, Kind::Platoon};
  auto right = left;
  std::swap(right.board[30], right.board[31]);
  std::swap(right.board[60], right.board[61]);
  auto a = Game::from_position(left);
  auto b = Game::from_position(right);
  const auto check_view = [&] {
    require(observe(a, 0, 4) == observe(b, 0, 4), "absolute view exposed hidden kind");
    require(observe(a, 0, 4, true) == observe(b, 0, 4, true), "canonical view exposed hidden kind");
  };
  check_view();
  require(a.legal_actions() == b.legal_actions(), "action list exposed hidden rank");
  for (const auto action : {id(0, 6), id(30, 35), id(60, 66), id(119, 114)}) {
    a.step(action);
    b.step(action);
    check_view();
  }
  require(a.turn() == 0 && b.turn() == 0, "unexpected seat after four moves");
  require(a.history() == b.history() && a.legal_actions() == b.legal_actions(),
          "visible actions and events must be independent of unrevealed identities");

  const auto flat = observe(a, 1, 2, false);
  const auto rotated = observe(a, 1, 2, true);
  require(flat.global[0] == 1 && rotated.global[0] == 0, "canonical view must be self-relative");
  require(flat.global[1] == 0 && rotated.global[1] == 3, "canonical turn mapping is wrong");
  require(flat.global[10] == 2 && flat.history.size() == 2 * kEventFeatures,
          "observation must cap history at requested event count");
  const auto canonical_cell = Board::get().rotate(35, -1);
  require(rotated.cells[canonical_cell * kCellFeatures + 1] == 0,
          "owner must be expressed relative to the viewer");
  require(rotated.cells[canonical_cell * kCellFeatures + 2] ==
            static_cast<std::int16_t>(Kind::Marshal),
          "own kind missing in canonical view");
  require(observe(a, 1, 0).history.empty(), "zero history request must return empty history");

  auto combat_left = fixture();
  combat_left.board[124] = {0, Kind::Engineer};
  combat_left.board[125] = {1, Kind::Company};
  auto combat_right = combat_left;
  combat_right.board[125].kind = Kind::Army;
  auto loss_a = Game::from_position(combat_left);
  auto loss_b = Game::from_position(combat_right);
  loss_a.step(id(124, 125));
  loss_b.step(id(124, 125));
  require(observe(loss_a, 0) == observe(loss_b, 0),
          "identical public collision outcome exposed the defending rank");
}

void identity_inventory() {
  const auto bit = [](Kind kind) { return std::uint16_t(1U << static_cast<unsigned>(kind)); };

  // 库存满额可以连续确定其他身份，直到候选集不再变化。
  PieceSupport support{};
  const std::array<Cell, 5> cells{30, 31, 32, 33, 34};
  support[30] = support[31] = bit(Kind::Bomb);
  support[32] = bit(Kind::Bomb) | bit(Kind::Marshal);
  support[33] = bit(Kind::Marshal) | bit(Kind::Army);
  support[34] = bit(Kind::Army) | bit(Kind::Company);
  constrain_inventory(support, cells);
  require(support[32] == bit(Kind::Marshal) && support[33] == bit(Kind::Army) &&
            support[34] == bit(Kind::Company),
          "inventory deductions must reach a fixed point");
  support[34] = bit(Kind::Bomb);
  require_rejected([&] { constrain_inventory(support, cells); },
                   "inventory contradiction must be rejected");

  // Two unresolved pieces can jointly occupy both one-copy ranks.
  const auto leaders = std::uint16_t(bit(Kind::Marshal) | bit(Kind::Army));
  support[30] = support[31] = leaders;
  support[32] = leaders | bit(Kind::Company);
  support[33] = leaders | bit(Kind::Engineer) | bit(Kind::Bomb);
  support[34] = bit(Kind::Platoon);
  constrain_inventory(support, cells);
  require(support[30] == leaders && support[31] == leaders && support[32] == bit(Kind::Company) &&
            support[33] == (bit(Kind::Engineer) | bit(Kind::Bomb)),
          "a saturated pair must remove both ranks from candidates outside that pair");

  auto state = fixture();
  state.board[4] = {0, Kind::Platoon};
  for (Cell cell : {35, 40, 45}) {
    state.board[cell] = {1, Kind::Engineer};
  }
  for (Cell cell : {35, 40}) {
    state.known_engineer.set(cell);
    state.moved.set(cell);
  }
  state.board[54] = {1, Kind::Mine};
  auto game = Game::from_position(state);
  require(game.piece_support(0)[54] & bit(Kind::Engineer),
          "two known engineers must leave the third identity possible");
  game.step(id(4, 35));
  auto branch = game;
  require(game.piece_support(0)[54] & bit(Kind::Engineer),
          "one known casualty and one live engineer leave one possible engineer");
  game.step(id(45, 52));
  branch.step(id(45, 52));
  require(!(game.piece_support(0)[54] & bit(Kind::Engineer)),
          "known dead and live engineers together must exhaust the stock");
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    require(observe(game, viewer, 0) == observe(branch, viewer, 0),
            "copy must retain observer-specific casualty counts");
  }

  // 只改变已阵亡暗子的真实等级，同样的公开战果不得暴露其身份。
  auto left = fixture();
  left.board[4] = {0, Kind::Company};
  left.board[35] = {1, Kind::Mine};
  auto right = left;
  right.board[4].kind = Kind::Battalion;
  auto a = Game::from_position(left);
  auto b = Game::from_position(right);
  a.step(id(4, 35));
  b.step(id(4, 35));
  for (Seat viewer : {1, 2, 3}) {
    require(observe(a, viewer) == observe(b, viewer),
            "unknown casualty must not decrement its hidden true kind");
  }

  // 从公开亮旗的中盘开始，也应立即排除同席所有司令候选。
  state = fixture();
  state.revealed_flags[1] = 56;
  game = Game::from_position(state);
  require(!(game.piece_support(0)[59] & bit(Kind::Marshal)),
          "fixture must reconstruct public Marshal death");
}

void certain_identity_deductions() {
  const auto bit = [](Kind kind) { return std::uint16_t(1U << static_cast<unsigned>(kind)); };
  const auto &board = Board::get();

  // 唯一军旗候选是本席推断，不能变成公开亮旗；逐席检查绝对和 canonical 编码。
  for (Seat owner = 0; owner < kSeats; ++owner) {
    auto state = fixture();
    state.turn = owner;
    const Cell available_engineer = sector_cell(owner, 0, 0);
    state.board[available_engineer] = {owner, Kind::Engineer};
    state.moved.set(available_engineer);
    state.known_engineer.set(available_engineer);
    auto game = Game::from_position(state);
    const Cell flag = sector_cell(owner, 5, 1);
    for (Seat viewer = 0; viewer < kSeats; ++viewer) {
      if (viewer != owner) {
        require(!std::has_single_bit(game.piece_support(viewer)[flag]),
                "two possible flags must remain ambiguous");
      }
    }
    game.step(id(sector_cell(owner, 5, 4), sector_cell(owner, 4, 4)));
    for (Seat viewer = 0; viewer < kSeats; ++viewer) {
      require(game.piece_support(viewer)[flag] == bit(Kind::Flag),
              "the only remaining flag candidate must be certain");
      const auto view = observe(game, viewer, 0, true);
      const Cell canonical = board.rotate(flag, -int(viewer));
      require(view.piece_support[canonical] == bit(Kind::Flag) &&
                view.cells[canonical * kCellFeatures + 3] == -1,
              "inferred flag must stay private in canonical observations");
    }
    require(game.state().revealed_flags[owner] == kNoCell &&
              game.history().back().revealed_flags[owner] == kNoCell,
            "identity deduction must not emit a flag reveal");
  }

  // 未知战损可能占用其他棋种的库存，不能把唯一军长候选直接确定为军长。
  PieceSupport support{};
  const std::array<Cell, 1> cells{30};
  support[30] = bit(Kind::Army) | bit(Kind::Company);
  constrain_inventory(support, cells);
  require(support[30] == (bit(Kind::Army) | bit(Kind::Company)),
          "an inventory upper bound must not become an exact live count");

  // 司令双亡和普通等大双亡不证明炸弹；只亮一旗才证明另一枚阵亡棋子是炸弹。
  for (bool enemy_attacks : {false, true}) {
    for (Kind enemy : {Kind::Bomb, Kind::Marshal, Kind::Company}) {
      auto state = fixture();
      const Kind own = enemy == Kind::Company ? Kind::Company : Kind::Marshal;
      state.turn = enemy_attacks ? 1 : 0;
      state.board[124] = {state.turn, enemy_attacks ? enemy : own};
      state.board[125] = {static_cast<Seat>(1 - state.turn), enemy_attacks ? own : enemy};
      state.board[0] = {1, Kind::Bomb};
      state.board[1] = {0, Kind::Mine};
      state.board[54] = {1, Kind::Platoon};
      auto game = Game::from_position(state);
      game.step(id(124, 125));
      const auto &event = game.history().back();
      require(event.outcome == Outcome::BothRemoved &&
                (event.revealed_flags[0] != kNoCell) == (own == Kind::Marshal) &&
                (event.revealed_flags[1] != kNoCell) == (enemy == Kind::Marshal),
              "fixture must distinguish one, two and zero flag reveals");
      require(game.piece_support(0)[54] & bit(Kind::Bomb),
              "one known bomb casualty must leave the other bomb possible");

      // 第二枚炸弹撞本席地雷，可由本席确定；旁观席不能借用该地雷的私有等级。
      if (enemy_attacks) {
        game.step(id(89, 84));
        game.step(id(119, 114));
        game.step(id(29, 24));
      }
      auto branch = game;
      game.step(id(0, 1));
      branch.step(id(0, 1));
      require(bool(game.piece_support(0)[54] & bit(Kind::Bomb)) == (enemy != Kind::Bomb),
              "only two proven bomb casualties may exhaust the bomb inventory");
      require(game.piece_support(2)[54] & bit(Kind::Bomb),
              "a teammate's private mine identity must not leak to the observer");
      for (Seat viewer = 0; viewer < kSeats; ++viewer) {
        require(observe(game, viewer, 0) == observe(branch, viewer, 0),
                "branches must preserve deductions and known casualties");
      }
    }
  }
}

void public_capture_and_turn_deductions() {
  const auto bit = [](Kind kind) { return std::uint16_t(1U << static_cast<unsigned>(kind)); };

  // A bomb hitting the observer's own mine is known privately. Another bomb taking an
  // unrevealed flag is public evidence even though both pieces disappear in the collision.
  auto state = fixture();
  state.turn = 1;
  state.board[80] = {1, Kind::Bomb};
  state.board[81] = {2, Kind::Mine};
  state.board[21] = {1, Kind::Bomb};
  state.board[28] = {0, Kind::Company};
  auto game = Game::from_position(state);
  for (const auto move : {Move{80, 81}, Move{89, 84}, Move{119, 114}, Move{29, 24}}) {
    game.step(action_id(move));
  }
  require(game.piece_support(2)[26] != bit(Kind::Flag) &&
            (game.piece_support(2)[26] & bit(Kind::Flag)),
          "the attacked headquarters must be an unrevealed, ambiguous flag candidate");
  require(game.remaining_inventory(2)[1][unsigned(Kind::Bomb)] == 1 &&
            (game.piece_support(2)[59] & bit(Kind::Bomb)),
          "the observer should know only the first bomb died before flag capture");
  game.step(id(21, 26));
  const auto &event = game.history().back();
  require(event.outcome == Outcome::BothRemoved && event.eliminated == 1 &&
            game.state().elimination_reasons[0] == EliminationReason::FlagCaptured,
          "the second bomb must take the unrevealed flag");
  require(game.remaining_inventory(2)[1][unsigned(Kind::Bomb)] == 0 &&
            !(game.piece_support(2)[59] & bit(Kind::Bomb)) &&
            game.remaining_inventory(3)[1][unsigned(Kind::Bomb)] == 1,
          "flag capture must exhaust the observer's bombs without leaking the private mine");

  state = fixture();
  game = Game::from_position(state);
  require(game.turn() == 0 && !(game.piece_support(1)[29] & bit(Kind::Mine)),
          "the turn identifies the only geometrically possible mover as movable");

  state.board[24] = {0, Kind::Mine};
  const auto mover_at_29 = Game::from_position(state);
  std::swap(state.board[24].kind, state.board[29].kind);
  const auto mover_at_24 = Game::from_position(state);
  require((mover_at_29.piece_support(1)[29] & bit(Kind::Mine)) &&
            (mover_at_29.piece_support(1)[24] & bit(Kind::Mine)) &&
            observe(mover_at_29, 1) == observe(mover_at_24, 1),
          "public turn must leave multiple possible movers ambiguous regardless of private ranks");
}

void seeded_oracle_and_replay() {
  std::mt19937_64 rng(210927);
  std::size_t compared = 0;
  constexpr int game_count = 128;
  for (int iteration = 0; iteration < game_count; ++iteration) {
    const auto seed = rng();
    const auto first = static_cast<Seat>(iteration % kSeats);
    auto game = Game::random(seed, first);
    const auto layouts = game.layouts();
    std::vector<ActionId> moves;
    while (!game.done()) {
      for (Seat viewer = 0; viewer < kSeats; ++viewer) {
        const auto &support = game.piece_support(viewer);
        for (Cell cell = 0; cell < kCells; ++cell) {
          const auto [owner, kind] = game.state().board[cell];
          if (owner == kNoSeat) {
            require(support[cell] == 0, "empty square retained piece support");
          } else {
            const auto actual_kind = 1U << static_cast<unsigned>(kind);
            require((support[cell] & actual_kind) != 0, "piece support lost true kind");
            if (owner == viewer) {
              require(support[cell] == actual_kind, "own piece support must be exact");
            }
          }
        }
      }
      const auto actual = game.legal_actions();
      const auto reference = reference_actions(game.state());
      require(actual == reference, "legal actions differ from reference at game " +
                                     std::to_string(iteration) + " ply " +
                                     std::to_string(game.ply()));
      if (iteration < kSeats && game.ply() == 0) {
        for (ActionId action = 0; action < kCells * kCells; ++action) {
          require((game.check_action(action) == ActionError::None) ==
                    std::ranges::binary_search(actual, action),
                  "diagnostic legality must agree for every encoded action and first seat");
        }
      }
      ++compared;
      require(!actual.empty(), "live game must expose at least one legal action");
      const auto action = actual[rng() % actual.size()];
      require(game.is_legal(action), "enumerated move failed is_legal");
      auto expected = game.state();
      const auto event = reference_step(expected, action);
      game.step(action);
      require(game.state() == expected && game.history().back() == event,
              "state transition differs from reference at game " + std::to_string(iteration) +
                " ply " + std::to_string(game.ply()));
      moves.push_back(action);
      require(moves.size() < 8000, "random game did not terminate");
    }
    Game replay(layouts, first);
    for (const auto action : moves) {
      replay.step(action);
    }
    require(replay.history() == game.history() && replay.winner() == game.winner(),
            "identical layouts and actions must replay to identical events and outcome");
    require(replay.state().terminal_reason == game.state().terminal_reason &&
              replay.state().elimination_reasons == game.state().elimination_reasons,
            "replay must reproduce all termination causes");
    for (Seat seat = 0; seat < kSeats; ++seat) {
      require(observe(replay, seat, 16, true) == observe(game, seat, 16, true),
              "replay must reproduce each seat's terminal observation");
    }
  }
  require(compared > 100, "reference comparison must cover many visited positions");
  std::cout << "Reference agreed on " << compared << " positions across " << game_count
            << " complete games.\n";
}

void reported_move_options() {
  auto layout = random_layouts(27)[0];
  std::swap(layout[4], *std::ranges::find(layout, Kind::Marshal));
  const Cell own_flag =
    Board::get().deployment_cells(0)[std::ranges::find(layout, Kind::Flag) - layout.begin()];
  auto game = Game::reported_game(layout, 0, 0, 1);
  const auto initial = observe(game, 0, 8, false);
  const auto inventory = game.remaining_inventory(0);
  const auto action = id(4, 30);
  const auto options = game.reported_move_options(action);
  require(
    options ==
      std::vector<ReportedMoveOption>{
        {Outcome::AttackerWins, false},
        {Outcome::BothRemoved, false, {own_flag, 56, kNoCell, kNoCell}},
        {Outcome::BothRemoved, false, {own_flag, 58, kNoCell, kNoCell}},
      },
    "a front-row opponent can lose to the known marshal or remove both and reveal both flags");
  require(game.history().empty() && observe(game, 0, 8, false) == initial &&
            game.remaining_inventory(0) == inventory,
          "querying report options must preserve the game and candidate evidence");
  require(game.reported_move_options(id(30, 4)).empty(),
          "out-of-turn preview must offer no options");

  std::vector<Seat> immobile{0};
  constexpr std::array<Cell, kSeats> no_reveals{kNoCell, kNoCell, kNoCell, kNoCell};
  require_rejected(
    [&] {
      game.report_step(action, Outcome::BothRemoved, no_reveals, false, 0, std::nullopt, &immobile);
    },
    "a missing marshal reveal must not be accepted");
  require(game.history().empty() && immobile == std::vector<Seat>{0},
          "a rejected report must leave the game and the retirement options untouched");

  const auto &accepted = options.back();
  game.report_step(action, accepted.outcome, accepted.flag_cells, accepted.flag_captured, 0,
                   std::nullopt, &immobile);
  require(game.ply() == 1 && game.history().back().revealed_flags == accepted.flag_cells,
          "a previewed branch must commit exactly once");
  require(immobile.empty(), "known legal moves must rule out every opening retirement");
}

void reported_pass() {
  const auto layouts = random_layouts(27);
  auto regular = Game(layouts);
  require_rejected([&] { regular.report_pass(); }, "ordinary games must not accept a pass");
  require(regular.ply() == 0 && regular.history().empty(), "rejecting a pass must be atomic");

  auto game = Game::reported_game(layouts[0], 0, 1, -1);
  const auto before = game.state();
  const auto support = game.piece_support(0);
  const auto inventory = game.remaining_inventory(0);
  std::vector<Seat> immobile{0};
  game.report_pass(0, std::nullopt, &immobile);
  auto expected = before;
  expected.turn = 0;
  expected.ply = 1;
  require(game.state() == expected && game.piece_support(0) == support &&
            game.remaining_inventory(0) == inventory && immobile.empty(),
          "a standalone pass must only advance the turn and ply");
  require(game.history() == std::vector<Event>{{1, {kNoCell, kNoCell}, Outcome::Quiet}},
          "a pass needs a public event with no origin or destination");
  constexpr std::array<std::int16_t, kEventFeatures> absolute{1, -1, -1, 0, -1, -1, -1, -1, 0, -1};
  auto canonical = absolute;
  canonical[0] = 0;
  require(std::ranges::equal(observe(game, 1, 1, false).history, absolute) &&
            std::ranges::equal(observe(game, 1, 1, true).history, canonical),
          "both OBS views must preserve the missing pass endpoints");

  auto quiet_game = game;
  const auto actions = quiet_game.reported_actions();
  const auto quiet = std::ranges::find_if(actions, [&](ActionId action) {
    return quiet_game.state().board[decode_action(action).dst].seat == kNoSeat;
  });
  require(quiet != actions.end(), "an opening must offer an empty destination");
  constexpr std::array<Cell, kSeats> no_reveals{kNoCell, kNoCell, kNoCell, kNoCell};
  quiet_game.report_step(*quiet, Outcome::Quiet, no_reveals, false, 0);
  quiet_game.report_pass();
  const auto view = observe(quiet_game, 0, 3, true);
  const auto probabilities = position_probabilities(view.cells, view.piece_support);
  const auto position = public_position(view.cells, probabilities, view.history);
  require(position.own_positions.size() == 1 && position.own_positions[0] == position.tokens,
          "a later pass must preserve earlier quiet positions used by the policy");

  const auto settled = game.state();
  const auto enemy_seats = (1U << 1) | (1U << 3);
  require_rejected([&] { game.report_pass(enemy_seats, -1, &immobile); },
                   "a conflicting winner must reject the full pass report");
  require(game.state() == settled && game.history().size() == 1 && immobile.empty(),
          "rejecting a pass report must keep the game and retirement candidates unchanged");
  game.report_pass(1U << 3);
  require(game.turn() == 2 && game.ply() == 2 && game.history().back().eliminated == (1U << 3),
          "a reported pass advances past an explicitly eliminated seat");

  for (unsigned ply = game.ply(); ply < kQuietLimit; ++ply) {
    game.report_pass();
  }
  // 跳过不是走子，不计入连续无碰撞步数。
  require(!game.done() && game.ply() == kQuietLimit && game.state().quiet_plies == 0,
          "external pass records must not advance the quiet count");
  game.report_pass(0, -1);
  require(game.done() && game.winner() == -1 && game.history().back().done &&
            game.state().terminal_reason == TerminalReason::Reported,
          "an explicit draw can conclude a pass report");
  require_rejected([&] { game.report_pass(); }, "concluded games must not accept a pass");
}

void reported_resignation() {
  const auto layouts = random_layouts(27);
  auto regular = Game(layouts);
  require_rejected([&] { regular.report_resign(0); }, "ordinary games must not accept resignation");

  auto game = Game::reported_game(layouts[0], 0, 0, -1);
  const auto actions = game.reported_actions();
  const auto quiet = std::ranges::find_if(actions, [&](ActionId action) {
    return game.state().board[decode_action(action).dst].seat == kNoSeat;
  });
  require(quiet != actions.end(), "an opening must offer an empty destination");
  constexpr std::array<Cell, kSeats> no_reveals{kNoCell, kNoCell, kNoCell, kNoCell};
  game.report_step(*quiet, Outcome::Quiet, no_reveals, false, 0);

  std::vector<Seat> immobile{0};
  game.report_resign(1, 0, std::nullopt, &immobile);
  require(game.turn() == 3 && !game.done() && game.ply() == 2 && game.state().quiet_plies == 1 &&
            immobile.empty(),
          "out-of-turn resignation must preserve the living turn and quiet count");
  require(!game.state().alive[1] &&
            game.state().elimination_reasons[1] == EliminationReason::Resigned &&
            std::ranges::none_of(game.state().board, [](Piece piece) { return piece.seat == 1; }),
          "resignation must remove all of that seat's pieces with its own reason");
  const Event expected{1, {kNoCell, kNoCell}, Outcome::Quiet, no_reveals, 1U << 1};
  require(game.history().back() == expected, "resignation must record the seat and its removal");
  const auto view = observe(game, 0, 2, true);
  constexpr std::array<std::int16_t, kEventFeatures> record{1, -1, -1, 0, -1, -1, -1, -1, 2, -1};
  require(std::ranges::equal(std::span(view.history).last(kEventFeatures), record),
          "OBS must preserve the missing endpoints and removal mask");
  const auto probabilities = position_probabilities(view.cells, view.piece_support);
  require(public_position(view.cells, probabilities, view.history).own_positions.empty(),
          "quiet repetition history must stop at a resignation");

  const auto before = game.state();
  require_rejected([&] { game.report_resign(kNoSeat); }, "an invalid seat must be rejected");
  require_rejected([&] { game.report_resign(1); }, "an eliminated seat must be rejected");
  require_rejected([&] { game.report_resign(3, 1U << 3); },
                   "the resigning seat cannot also retire for no legal move");
  require_rejected([&] { game.report_resign(3, 0, 1, &immobile); },
                   "a conflicting reported winner must be rejected");
  require(game.state() == before && game.history().size() == 2 && immobile.empty(),
          "rejecting a resignation must keep the game and retirement candidates unchanged");
  game.report_resign(3);
  require(game.done() && game.winner() == 0 && game.ply() == 3 && game.state().quiet_plies == 1 &&
            game.history().back().done && game.history().back().winner == 0,
          "resignation of the last teammate must settle the winner without an extra turn");
  require_rejected([&] { game.report_resign(0); }, "concluded games must not accept resignation");

  auto advance = Game::reported_game(layouts[0], 0, 0, -1);
  advance.report_resign(3);
  advance.report_resign(0);
  require(advance.turn() == 2 && !advance.done() && advance.state().quiet_plies == 0,
          "a current player's resignation must advance past dead seats in the game direction");
}

void pass_rules() {
  auto state = fixture();
  state.turn = 2;
  state.board[84] = {2, Kind::Mine};
  state.board[88] = {0, Kind::Platoon};
  const auto legacy = Game::from_position(state);
  require(!legacy.state().alive[2] && !legacy.is_legal(kPassAction),
          "legacy rules must still remove a temporarily blocked seat");
  auto game = Game::from_position(state, true, true, true);
  require(game.turn() == 2 && game.legal_actions() == std::vector<ActionId>{kPassAction},
          "blocking the only mobile piece must leave a pass as the sole legal action");
  game.step(kPassAction);
  require(game.turn() == 3 && game.ply() == 1 && game.state().quiet_plies == 0 &&
            game.state().board == state.board && game.pass_remaining()[2] == 4,
          "a pass must use one quota without counting as a quiet move or moving a piece");
  const auto view = observe(game, 3, 2, true);
  require(view.pass_history == std::vector<std::int8_t>{-1, 3} &&
            view.pass_remaining == PassRemaining{5, 5, 5, 4} &&
            view.history[kEventFeatures + 1] == -1 && view.history[kEventFeatures + 2] == -1 &&
            view.history[kEventFeatures + 3] == int(Outcome::Quiet) &&
            transform_action(kPassAction, 3) == kPassAction,
          "pass quota and actor must rotate independently of pass coordinates and action ID");

  // QQ 只在走子后检查被攻击席和出手席。被堵住而没有参与碰撞的席位留在局内，只能跳过。
  state.board[88] = {2, Kind::Mine};
  game = Game::from_position(state, true, false, true);
  require(game.state().alive[2] && game.legal_actions() == std::vector<ActionId>{kPassAction},
          "a seat blocked outside a collision must stay in and pass");

  // 出手席撞死最后一枚能动的棋子后，余子被自己的地雷堵死，当即退场。
  state.board[sector_cell(2, 0, 0)] = {2, Kind::Platoon};
  state.board[sector_cell(2, 1, 0)] = {3, Kind::Company};
  game = Game::from_position(state, true, false, true);
  game.step(id(sector_cell(2, 0, 0), sector_cell(2, 1, 0)));
  require(!game.done() && !game.state().alive[2] && game.turn() == 3 &&
            game.history().back().outcome == Outcome::DefenderWins &&
            game.history().back().eliminated == (1U << 2) &&
            game.state().elimination_reasons[2] == EliminationReason::NoLegalMove &&
            std::ranges::none_of(game.state().board, [](Piece piece) { return piece.seat == 2; }),
          "a mover left with no way out must retire and clear its pieces");

  // 被攻击席同样在这一手后检查；敌子占着的相邻兵站仍算出路。
  state.turn = 3;
  state.board[sector_cell(2, 0, 0)] = {2, Kind::Platoon};
  state.board[sector_cell(2, 1, 0)] = {3, Kind::Company};
  game = Game::from_position(state, true, false, true);
  game.step(id(sector_cell(2, 1, 0), sector_cell(2, 0, 0)));
  require(!game.state().alive[2] && game.history().back().eliminated == (1U << 2) &&
            game.state().elimination_reasons[2] == EliminationReason::NoLegalMove,
          "a defender left with no way out must retire after the collision");
  state.board[88] = {1, Kind::Platoon};
  game = Game::from_position(state, true, false, true);
  game.step(id(sector_cell(2, 1, 0), sector_cell(2, 0, 0)));
  require(game.state().alive[2] && game.history().back().eliminated == 0,
          "an adjacent station held by an enemy must count as a way out");

  state = fixture();
  state.alive[2] = false;
  state.board[86] = {};
  state.board[89] = {};
  state.pass_remaining[0] = 1;
  state.quiet_plies = kQuietLimit - 1;
  game = Game::from_position(state, true, true, true);
  game.step(kPassAction);
  require(game.done() && game.winner() == 1 && game.ply() == 1 &&
            game.state().quiet_plies == kQuietLimit - 1 && game.pass_remaining()[0] == 0 &&
            game.history().back().passed && game.history().back().eliminated == 1 &&
            game.state().elimination_reasons[0] == EliminationReason::PassLimit,
          "a fifth pass must settle team elimination without advancing the quiet count");

  state = fixture();
  state.alive[3] = false;
  state.board[29] = {};
  state.board[89] = {};
  state.board[116] = {};
  state.board[119] = {};
  state.board[50] = {2, Kind::Mine};
  state.board[55] = {2, Kind::Platoon};
  state.board[51] = {0, Kind::Platoon};
  // QQ 夺下最后一面军旗即获胜，不再检查夺旗方能否继续行棋。
  game = Game::from_position(state, true, false, true);
  game.step(id(51, 56));
  require(game.done() && game.winner() == 0 && game.state().alive[0] && game.state().alive[2] &&
            game.history().back().eliminated == (1U << 1),
          "capturing the last flag must win even if neither captor can move afterward");
  // 旧的末旗判和选项沿用同一套出路判定：队友占着的兵站不算出路。
  game = Game::from_position(state, true, true, true);
  game.step(id(51, 56));
  require(game.done() && game.winner() == -1,
          "the legacy last-flag draw must treat a teammate's station as blocked");

  auto reported = Game::reported_game(random_layouts(27)[0], 0, 0, -1, true);
  for (int action = 0; action < 17; ++action) {
    reported.report_pass();
  }
  require(reported.ply() == 17 && !reported.state().alive[0] && reported.turn() == 3 &&
            reported.pass_remaining() == PassRemaining{0, 1, 1, 1} &&
            reported.state().elimination_reasons[0] == EliminationReason::PassLimit &&
            observe(reported, 0, 1).pass_history == std::vector<std::int8_t>{0},
          "the fifth publicly recorded pass must remove the seat and retain its explicit actor");
}

void batch_isolation() {
  Batch batch(4, 3621);
  const auto legal = batch.legal_actions();
  require(legal.offsets.size() == 5 && legal.offsets.front() == 0 &&
            static_cast<std::size_t>(legal.offsets.back()) == legal.ids.size(),
          "malformed ragged batch offsets");
  std::array<ActionId, 4> moves{};
  for (std::size_t index = 0; index < moves.size(); ++index) {
    const auto first = legal.ids.begin() + legal.offsets[index];
    const auto last = legal.ids.begin() + legal.offsets[index + 1];
    require(first != last, "new game must have legal moves");
    require(std::vector<ActionId>(first, last) == batch.games()[index].legal_actions(),
            "batched and individual legal moves differ");
    moves[index] = *first;
  }

  auto malformed = moves;
  malformed.back() = kNoAction;
  require_rejected([&] { batch.step(malformed); }, "batch accepted an invalid final action");
  require(std::ranges::all_of(batch.games(), [](const Game &game) { return game.ply() == 0; }),
          "malformed batch step partially advanced games");

  const std::array<std::size_t, 3> selection{1, 1, 3};
  auto branches = batch.fork(selection);
  const auto branch_legal = branches.games()[0].legal_actions();
  require(branch_legal.size() > 1, "branch fixture must have distinct legal continuations");
  const std::array continuations{branch_legal[0], branch_legal[1], moves[3]};
  branches.step(continuations);
  require(branches.games()[0].history() != branches.games()[1].history(),
          "duplicate source indices must branch independently");
  require(batch.games()[1].ply() == 0 && batch.games()[3].ply() == 0,
          "branch mutated its source games");
  batch.step(moves);
  require(std::ranges::all_of(batch.games(), [](const Game &game) { return game.ply() == 1; }),
          "batch failed to advance each live game once");
  std::array<Layouts, 4> invalid_layouts;
  for (std::size_t index = 0; index < invalid_layouts.size(); ++index) {
    invalid_layouts[index] = batch.games()[index].layouts();
  }
  invalid_layouts.back()[0][0] = Kind::Flag;
  require_rejected([&] { batch.reset(invalid_layouts); }, "batch accepted an invalid layout");
  require(std::ranges::all_of(batch.games(), [](const Game &game) { return game.ply() == 1; }),
          "malformed batch reset partially replaced games");

  batch.reset_at(2, 999, 3);
  require(batch.games()[2].ply() == 0 && batch.games()[2].turn() == 3 &&
            batch.games()[1].ply() == 1 && batch.games()[3].ply() == 1,
          "reset_at must affect exactly the selected environment");
}

} // namespace

int main() {
  try {
    std::cout << std::unitbuf;
    board_topology();
    movement_examples();
    exhaustive_movement_boundaries();
    combat_examples();
    exhaustive_combat_boundaries();
    termination_examples();
    capture_count_examples();
    compound_rule_boundaries();
    illegal_action_reasons();
    deployment_and_ids();
    hidden_information();
    identity_inventory();
    certain_identity_deductions();
    public_capture_and_turn_deductions();
    seeded_oracle_and_replay();
    reported_move_options();
    reported_pass();
    reported_resignation();
    pass_rules();
    batch_isolation();
    std::cout << "All native Junqi validation checks passed.\n";
  } catch (const std::exception &error) {
    std::cerr << "Validation failed: " << error.what() << '\n';
    return 1;
  }
}
