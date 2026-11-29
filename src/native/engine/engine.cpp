#include "junqi/engine.hpp"
#include "junqi/support_rules.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace junqi {
namespace {

constexpr auto kind_index(Kind kind) {
  return static_cast<std::size_t>(kind);
}

bool valid_cell(Cell cell) {
  return cell < kCells;
}

bool valid_seat(Seat seat) {
  return seat < kSeats;
}

constexpr bool movable(Kind kind) {
  return kind_index(kind) <= kind_index(Kind::Marshal) || kind == Kind::Bomb;
}

bool same_team(Seat a, Seat b) {
  return (a % 2) == (b % 2);
}

bool can_enter(const Board &board, std::span<const Piece, kCells> position, Seat seat,
               Cell target) {
  const auto owner = position[target].seat;
  return owner == kNoSeat || (!same_team(owner, seat) && board.terrain[target] != Terrain::Camp);
}

Cell first_open_neighbor(const Board &board, std::span<const Piece, kCells> position, Cell source,
                         Seat seat) {
  if (board.terrain[source] == Terrain::Headquarters) {
    return kNoCell;
  }
  // 公路和铁路的任意合法路径都从一个可直接进入的相邻格开始。
  for (Cell target : board.road[source]) {
    if (can_enter(board, position, seat, target)) {
      return target;
    }
  }
  for (Cell target : board.rail[source]) {
    if (can_enter(board, position, seat, target)) {
      return target;
    }
  }
  return kNoCell;
}

Cell first_step_from(const Board &board, std::span<const Piece, kCells> position, Cell source) {
  const auto [seat, kind] = position[source];
  return movable(kind) ? first_open_neighbor(board, position, source, seat) : kNoCell;
}

bool allowed_at(Cell cell, Kind kind) {
  const unsigned row = (cell % 30) / 5;
  switch (kind) {
  case Kind::Flag:
    return Board::get().terrain[cell] == Terrain::Headquarters;
  case Kind::Mine:
    return row >= 4;
  case Kind::Bomb:
    return row != 0;
  default:
    return kind_index(kind) < kKindCount;
  }
}

// 完整布阵和逐格布阵共用校验，返回尚未使用的库存。
auto deployment_remaining(Seat seat, std::span<const Kind> prefix) {
  if (!valid_seat(seat) || prefix.size() > kLayoutSize) {
    throw std::invalid_argument("invalid deployment seat or prefix length");
  }
  auto remaining = kInventory;
  const auto cells = Board::get().deployment_cells(seat);
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    const auto kind = prefix[i];
    if (!allowed_at(cells[i], kind) || remaining[kind_index(kind)] == 0) {
      throw std::invalid_argument("illegal layout or incorrect inventory");
    }
    --remaining[kind_index(kind)];
  }
  return remaining;
}

// 军旗预留一个大本营后，用地雷、炸弹及两者并集的容量判断剩余布阵是否可完成。
bool can_complete(std::span<const Cell> cells,
                  const std::array<std::uint8_t, kKindCount> &remaining) {
  unsigned mines = 0, bombs = 0, either = 0;
  bool flag_slot = false;
  for (const Cell cell : cells) {
    const bool mine = allowed_at(cell, Kind::Mine);
    const bool bomb = allowed_at(cell, Kind::Bomb);
    mines += mine;
    bombs += bomb;
    either += mine || bomb;
    flag_slot |= allowed_at(cell, Kind::Flag);
  }
  const unsigned flag = remaining[kind_index(Kind::Flag)];
  if (flag != 0 && !flag_slot) {
    return false;
  }
  // 两个大本营都在后排；军旗占位同时减少地雷和炸弹的可用容量。
  return mines >= remaining[kind_index(Kind::Mine)] + flag &&
         bombs >= remaining[kind_index(Kind::Bomb)] + flag &&
         either >= remaining[kind_index(Kind::Mine)] + remaining[kind_index(Kind::Bomb)] + flag;
}

constexpr std::uint16_t kind_bit(Kind kind) {
  return static_cast<std::uint16_t>(1U << kind_index(kind));
}

constexpr std::size_t kSupportCount = 1U << kKindCount;
constexpr auto kAllKinds = static_cast<std::uint16_t>(kSupportCount - 1);
constexpr auto kMovableKinds =
  static_cast<std::uint16_t>(kAllKinds & ~(kind_bit(Kind::Mine) | kind_bit(Kind::Flag)));
static_assert(kAllKinds == support_rules::all_kinds && kind_bit(Kind::Flag) == support_rules::flag_bit);

// 按公开战果查询双方兼容身份；阵亡棋子也可由本席信息推断为确定棋种。
constexpr auto combat_support(Outcome outcome, bool attacker) {
  std::array<std::uint16_t, kSupportCount> result{};
  for (std::size_t i = 0; i < kKindCount; ++i) {
    const auto other = static_cast<Kind>(i);
    for (std::size_t j = 0; j < kKindCount; ++j) {
      const auto candidate = static_cast<Kind>(j);
      if ((attacker ? combat_outcome(candidate, other) : combat_outcome(other, candidate)) ==
          outcome) {
        result[std::size_t{1} << i] |= kind_bit(candidate);
      }
    }
  }
  for (std::size_t mask = 1; mask < kSupportCount; ++mask) {
    const auto bit = std::size_t{1} << std::countr_zero(mask);
    result[mask] |= result[mask ^ bit] | result[bit];
  }
  return result;
}

constexpr std::array kAttackerSupport{combat_support(Outcome::AttackerWins, true),
                                      combat_support(Outcome::DefenderWins, true),
                                      combat_support(Outcome::BothRemoved, true)};
constexpr std::array kDefenderSupport{combat_support(Outcome::AttackerWins, false),
                                      combat_support(Outcome::DefenderWins, false),
                                      combat_support(Outcome::BothRemoved, false)};

// 开局候选只取决于格点的部署限制，按棋盘缓存供所有对局共享。
std::uint16_t placement_support(Cell cell) {
  static const auto support = [] {
    PieceSupport result{};
    for (Cell cell = 0; cell < kCells; ++cell) {
      for (std::size_t index = 0; index < kKindCount; ++index) {
        const auto kind = static_cast<Kind>(index);
        if (allowed_at(cell, kind)) {
          result[cell] |= kind_bit(kind);
        }
      }
    }
    return result;
  }();
  return support[cell];
}

std::uint64_t sample_below(std::mt19937_64 &rng, std::uint64_t bound) {
  // 拒绝余数偏置，保持固定种子在各平台上的抽样序列一致。
  const auto threshold = (std::uint64_t{0} - bound) % bound;
  auto value = rng();
  while (value < threshold) {
    value = rng();
  }
  return value % bound;
}

} // namespace

std::string_view reason_code(TerminalReason reason) {
  constexpr std::array<std::string_view, 3> names{"NONE", "TEAM_ELIMINATED", "NO_COLLISION_LIMIT"};
  return names.at(static_cast<std::size_t>(reason));
}

std::string_view reason_code(EliminationReason reason) {
  constexpr std::array<std::string_view, 4> names{"NONE", "FLAG_CAPTURED", "NO_LEGAL_MOVE",
                                                  "UNKNOWN"};
  return names.at(static_cast<std::size_t>(reason));
}

std::string_view reason_code(ActionError reason) {
  constexpr std::array<std::string_view, 11> names{"OK",
                                                   "GAME_FINISHED",
                                                   "ACTION_OUT_OF_RANGE",
                                                   "SAME_SQUARE",
                                                   "EMPTY_SOURCE",
                                                   "NOT_YOUR_TURN",
                                                   "IMMOBILE_PIECE",
                                                   "HEADQUARTERS_EXIT",
                                                   "ALLIED_DESTINATION",
                                                   "CAMP_PROTECTED",
                                                   "UNREACHABLE"};
  return names.at(static_cast<std::size_t>(reason));
}

void constrain_inventory(PieceSupport &support, std::span<const Cell> cells,
                         const std::array<std::uint8_t, kKindCount> &remaining) {
  if (!support_rules::constrain_inventory(support.data(), cells.data(), cells.size(),
                                          remaining.data())) {
    throw std::invalid_argument("identity candidates contradict the seat inventory");
  }
}

ActionId action_id(Move move) {
  if (!valid_cell(move.src) || !valid_cell(move.dst) || move.src == move.dst) {
    throw std::invalid_argument("invalid move coordinates");
  }
  return static_cast<ActionId>(move.src) * kCells + move.dst;
}

Move decode_action(ActionId id) {
  if (id < 0 || id >= kCells * kCells || id / kCells == id % kCells) {
    throw std::invalid_argument("invalid action ID");
  }
  return {static_cast<Cell>(id / kCells), static_cast<Cell>(id % kCells)};
}

ActionId transform_action(ActionId id, int quarter_turns) {
  const auto move = decode_action(id);
  const auto &board = Board::get();
  return action_id({board.rotate(move.src, quarter_turns), board.rotate(move.dst, quarter_turns)});
}

std::uint16_t deployment_mask(Seat seat, std::span<const Kind> prefix) {
  auto remaining = deployment_remaining(seat, prefix);
  const std::span<const Cell> cells{Board::get().deployment_cells(seat)};
  if (!can_complete(cells.subspan(prefix.size()), remaining)) {
    throw std::invalid_argument("deployment prefix cannot be completed");
  }
  if (prefix.size() == cells.size()) {
    return 0;
  }

  std::uint16_t mask = 0;
  for (std::size_t i = 0; i < kKindCount; ++i) {
    if (remaining[i] == 0 || !allowed_at(cells[prefix.size()], static_cast<Kind>(i))) {
      continue;
    }
    --remaining[i];
    if (can_complete(cells.subspan(prefix.size() + 1), remaining)) {
      mask |= static_cast<std::uint16_t>(1U << i);
    }
    ++remaining[i];
  }
  return mask;
}

Layouts random_layouts(std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  Layouts layouts{};
  // 先安放位置受限的军旗、地雷和炸弹，再将普通子力洗牌填入空位。
  const std::span<const Cell> cells{Board::get().deployment_cells(0)};
  for (auto &layout : layouts) {
    layout.fill(Kind::Unknown);
    for (const Kind kind : {Kind::Flag, Kind::Mine, Kind::Bomb}) {
      for (unsigned copy = 0; copy < kInventory[kind_index(kind)]; ++copy) {
        std::array<std::size_t, kLayoutSize> choices{};
        std::size_t count = 0;
        for (std::size_t i = 0; i < cells.size(); ++i) {
          if (layout[i] == Kind::Unknown && allowed_at(cells[i], kind)) {
            choices[count++] = i;
          }
        }
        layout[choices[sample_below(rng, count)]] = kind;
      }
    }
    std::array<Kind, 19> ranks{};
    auto next = ranks.begin();
    for (std::size_t i = 0; i <= kind_index(Kind::Marshal); ++i) {
      next = std::fill_n(next, kInventory[i], static_cast<Kind>(i));
    }
    for (std::size_t n = ranks.size(); n > 1; --n) {
      std::swap(ranks[n - 1], ranks[sample_below(rng, n)]);
    }
    next = ranks.begin();
    for (auto &kind : layout) {
      if (kind == Kind::Unknown) {
        kind = *next++;
      }
    }
  }
  return layouts;
}

// 每席只拥有自己的真实等级；其他席位从合法部署候选开始推断。
Game::Game(const Layouts &layouts, Seat first, bool immediate_no_move_elimination)
    : layouts_(layouts), first_(first),
      immediate_no_move_elimination_(immediate_no_move_elimination) {
  if (!valid_seat(first)) {
    throw std::invalid_argument("invalid first seat");
  }
  for (Seat seat = 0; seat < kSeats; ++seat) {
    deployment_remaining(seat, layouts[seat]);
    const auto cells = Board::get().deployment_cells(seat);
    for (std::size_t i = 0; i < cells.size(); ++i) {
      const auto cell = cells[i];
      const auto kind = layouts[seat][i];
      state_.board[cell] = {seat, kind};
      const auto public_support = placement_support(cell);
      for (auto &support : support_) {
        support[cell] = public_support;
      }
      support_[seat][cell] = kind_bit(kind);
    }
  }
  for (Seat seat = 0; seat < kSeats; ++seat) {
    propagate_support(seat);
  }
  Event opening;
  settle_turn(first, opening);
}

Game Game::random(std::uint64_t seed, Seat first) {
  return Game(random_layouts(seed), first);
}

Game Game::from_position(const State &state) {
  if (!valid_seat(state.turn) || state.done || state.winner != -1 ||
      state.terminal_reason != TerminalReason::None || state.quiet_plies >= kQuietLimit ||
      state.ply >= static_cast<unsigned>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument("fixture must be an unfinished position");
  }
  for (std::size_t cell = 0; cell < state.board.size(); ++cell) {
    const auto [seat, kind] = state.board[cell];
    const bool valid =
      seat == kNoSeat
        ? kind == Kind::Unknown && !state.moved[cell] && !state.known_engineer[cell]
        : valid_seat(seat) && state.alive[seat] && kind_index(kind) < kKindCount &&
            (!state.known_engineer[cell] || (kind == Kind::Engineer && state.moved[cell]));
    if (!valid) {
      throw std::invalid_argument("invalid piece or public facts in fixture");
    }
  }
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const Cell cell = state.revealed_flags[seat];
    if (cell != kNoCell && (!valid_cell(cell) || state.board[cell] != Piece{seat, Kind::Flag})) {
      throw std::invalid_argument("invalid revealed flag in fixture");
    }
  }
  Game game;
  for (auto &layout : game.layouts_) {
    layout.fill(Kind::Unknown);
  }
  game.state_ = state;
  game.first_ = state.turn;
  // 中盘用例没有开局历史，只恢复输入中明确给出的公开事实。
  for (Cell cell = 0; cell < kCells; ++cell) {
    const auto [owner, kind] = state.board[cell];
    if (owner == kNoSeat) {
      continue;
    }
    auto public_support = kAllKinds;
    if (state.revealed_flags[owner] == cell) {
      public_support = kind_bit(Kind::Flag);
    } else if (state.known_engineer[cell]) {
      public_support = kind_bit(Kind::Engineer);
    }
    for (Seat viewer = 0; viewer < kSeats; ++viewer) {
      game.support_[viewer][cell] = viewer == owner ? kind_bit(kind) : public_support;
    }
  }
  for (Seat seat = 0; seat < kSeats; ++seat) {
    if (state.alive[seat] && state.elimination_reasons[seat] != EliminationReason::None) {
      throw std::invalid_argument("live seat cannot have an elimination reason");
    }
    if (!state.alive[seat] && state.elimination_reasons[seat] == EliminationReason::None) {
      game.state_.elimination_reasons[seat] = EliminationReason::Unknown;
    }
    if (state.revealed_flags[seat] != kNoCell) {
      for (auto &remaining : game.remaining_) {
        remaining[seat][kind_index(Kind::Marshal)] = 0;
      }
    }
    game.propagate_support(seat);
  }
  Event opening;
  game.settle_turn(state.turn, opening);
  return game;
}

std::bitset<kCells> movement_destinations(std::span<const Piece, kCells> position, Cell source,
                                          Piece piece, bool use_engineer) {
  const auto &topology = Board::get();
  std::bitset<kCells> result;
  if (!movable(piece.kind) || topology.terrain[source] == Terrain::Headquarters) {
    return result;
  }

  auto mark = [&](Cell cell) {
    // 所有占位都阻挡铁路；只有营外敌子可以作为可攻击的终点。
    const Seat owner = position[cell].seat;
    if (owner == kNoSeat) {
      result.set(cell);
      return true;
    }
    if (!same_team(owner, piece.seat) && topology.terrain[cell] != Terrain::Camp) {
      result.set(cell);
    }
    return false;
  };

  for (const Cell cell : topology.road[source]) {
    mark(cell);
  }
  if (use_engineer && piece.kind == Kind::Engineer) {
    // 工兵搜索连通铁路，普通子力沿棋盘预先定义的直线及弧线射线前进。
    std::array<Cell, kCells> queue{};
    std::bitset<kCells> visited;
    std::size_t end = 1;
    queue[0] = source;
    visited.set(source);
    for (std::size_t i = 0; i < end; ++i) {
      for (const Cell cell : topology.rail[queue[i]]) {
        if (!visited[cell]) {
          visited.set(cell);
          if (mark(cell)) {
            queue[end++] = cell;
          }
        }
      }
    }
  } else {
    for (const auto &ray : topology.rays[source]) {
      for (const Cell cell : ray) {
        if (!mark(cell)) {
          break;
        }
      }
    }
  }
  return result;
}

std::bitset<kCells> Game::destinations(Cell source, bool use_engineer) const {
  return movement_destinations(state_.board, source, state_.board[source], use_engineer);
}

void Game::update_turn_support(Seat seat) {
  const Cell witness = move_witnesses_[seat].src;
  // 该合法首步的棋子已被所有观察席确定为可动时，轮转不再收紧候选。
  if (witness != kNoCell && std::ranges::all_of(support_, [&](const auto &support) {
        const auto mask = support[witness];
        return mask != 0 && (mask & ~kMovableKinds) == 0;
      })) {
    return;
  }
  const auto &board = Board::get();
  std::array<Cell, kSeats> candidates;
  candidates.fill(kNoCell);
  std::bitset<kSeats> multiple(1U << seat);
  for (Cell src = 0; src < kCells; ++src) {
    if (state_.board[src].seat != seat ||
        first_open_neighbor(board, state_.board, src, seat) == kNoCell) {
      continue;
    }
    for (Seat viewer = 0; viewer < kSeats; ++viewer) {
      if (!multiple[viewer] && (support_[viewer][src] & kMovableKinds)) {
        multiple[viewer] = candidates[viewer] != kNoCell;
        candidates[viewer] = src;
      }
    }
    if (multiple.all()) {
      return;
    }
  }

  // 轮到该席本身证明存在走法。只在本观察席能定位唯一来源时收紧候选。
  bool changed = false;
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    if (!multiple[viewer] && candidates[viewer] != kNoCell) {
      auto &mask = support_[viewer][candidates[viewer]];
      changed |= (mask & ~kMovableKinds) != 0;
      mask &= kMovableKinds;
    }
  }
  if (changed) {
    propagate_support(seat);
  }
}

void Game::legal_actions(std::vector<ActionId> &output) const {
  output.clear();
  if (done()) {
    return;
  }
  for (Cell src = 0; src < kCells; ++src) {
    if (state_.board[src].seat != turn()) {
      continue;
    }
    const auto targets = destinations(src, true);
    if (targets.none()) {
      continue;
    }
    for (Cell dst = 0; dst < kCells; ++dst) {
      if (targets[dst]) {
        output.push_back(static_cast<ActionId>(src) * kCells + dst);
      }
    }
  }
}

std::vector<ActionId> Game::legal_actions() const {
  std::vector<ActionId> result;
  legal_actions(result);
  return result;
}

bool Game::is_legal(ActionId id) const {
  return check_action(id) == ActionError::None;
}

// 可达性只计算一次；合法路径直接返回，失败时补充易理解的原因。
ActionError Game::check_action(ActionId id) const {
  if (done()) {
    return ActionError::GameFinished;
  }
  if (id < 0 || id >= kCells * kCells) {
    return ActionError::OutOfRange;
  }
  const auto src = static_cast<Cell>(id / kCells);
  const auto dst = static_cast<Cell>(id % kCells);
  if (src == dst) {
    return ActionError::SameSquare;
  }
  const auto piece = state_.board[src];
  if (piece.seat == kNoSeat) {
    return ActionError::EmptySource;
  }
  if (piece.seat != turn()) {
    return ActionError::NotYourTurn;
  }
  if (destinations(src, true)[dst]) {
    return ActionError::None;
  }
  if (!movable(piece.kind)) {
    return ActionError::ImmobilePiece;
  }
  const auto &terrain = Board::get().terrain;
  if (terrain[src] == Terrain::Headquarters) {
    return ActionError::HeadquartersExit;
  }
  const auto owner = state_.board[dst].seat;
  if (owner != kNoSeat && same_team(owner, piece.seat)) {
    return ActionError::AlliedDestination;
  }
  if (owner != kNoSeat && terrain[dst] == Terrain::Camp) {
    return ActionError::CampProtected;
  }
  return ActionError::Unreachable;
}

void Game::step(ActionId id) {
  if (const auto reason = check_action(id); reason != ActionError::None) {
    throw std::invalid_argument("illegal action: " + std::string(reason_code(reason)));
  }
  apply(decode_action(id));
}

// 淘汰原因属于席位；队友仍在场时，比赛继续进行。
void Game::eliminate(Seat seat, EliminationReason reason, Event &event) {
  state_.alive[seat] = false;
  state_.elimination_reasons[seat] = reason;
  state_.revealed_flags[seat] = kNoCell;
  event.eliminated |= static_cast<std::uint8_t>(1U << seat);
  for (Cell cell = 0; cell < kCells; ++cell) {
    if (state_.board[cell].seat == seat) {
      state_.board[cell] = {};
      state_.moved.reset(cell);
      state_.known_engineer.reset(cell);
      for (auto &support : support_) {
        support[cell] = 0;
      }
    }
  }
}

// 统一设置终局状态，避免不同结束分支遗漏回合、胜者或原因。
void Game::finish(TerminalReason reason, int winner) {
  state_.done = true;
  state_.turn = kNoSeat;
  state_.winner = winner;
  state_.terminal_reason = reason;
}

bool Game::finish_if_eliminated() {
  const bool even = state_.alive[0] || state_.alive[2];
  const bool odd = state_.alive[1] || state_.alive[3];
  if (even && odd) {
    return false;
  }
  finish(TerminalReason::TeamEliminated, even == odd ? -1 : (even ? 0 : 1));
  return true;
}

bool Game::remember_legal_move(Seat seat) {
  const auto &board = Board::get();
  for (Cell src = 0; src < kCells; ++src) {
    if (state_.board[src].seat == seat) {
      const Cell dst = first_step_from(board, state_.board, src);
      if (dst != kNoCell) {
        move_witnesses_[seat] = {src, dst};
        return true;
      }
    }
  }
  return false;
}

void Game::eliminate_immobile_seats(Event &event) {
  const auto &board = Board::get();
  const auto [source, target] = event.move;
  std::bitset<kSeats> immobile;
  for (Seat seat = 0; seat < kSeats; ++seat) {
    if (!state_.alive[seat]) {
      continue;
    }
    auto &witness = move_witnesses_[seat];
    if (witness.src != kNoCell) {
      // 腾空别的格点不能使已知的合法首步失效。只检查被走子触及的证明。
      if (witness.src != source && witness.src != target &&
          (witness.dst != target || can_enter(board, state_.board, seat, target))) {
        continue;
      }
      const Cell current = witness.src == source ? target : witness.src;
      if (state_.board[current].seat == seat) {
        const Cell next = first_step_from(board, state_.board, current);
        if (next != kNoCell) {
          witness = {current, next};
          continue;
        }
      }
      witness = {};
    }
    immobile.set(seat);
  }
  for (Cell src = 0; src < kCells && immobile.any(); ++src) {
    const Seat seat = state_.board[src].seat;
    if (seat == kNoSeat || !immobile[seat]) {
      continue;
    }
    if (const Cell dst = first_step_from(board, state_.board, src); dst != kNoCell) {
      move_witnesses_[seat] = {src, dst};
      immobile.reset(seat);
    }
  }
  // 统一用清除前的盘面判定，再同时退场，避免清子顺序影响结果。
  for (Seat seat = 0; seat < kSeats; ++seat) {
    if (immobile[seat]) {
      eliminate(seat, EliminationReason::NoLegalMove, event);
    }
  }
}

void Game::advance(Seat candidate, Event &event) {
  for (;;) {
    if (state_.alive[candidate]) {
      if (immediate_no_move_elimination_ || remember_legal_move(candidate)) {
        state_.turn = candidate;
        update_turn_support(candidate);
        return;
      }
      // 旧棋谱按记录当时的轮转规则重放。
      eliminate(candidate, EliminationReason::NoLegalMove, event);
      if (finish_if_eliminated()) {
        return;
      }
    }
    candidate = static_cast<Seat>((candidate + 1) % kSeats);
  }
}

void Game::settle_turn(Seat candidate, Event &event) {
  if (finish_if_eliminated()) {
    return;
  }
  if (immediate_no_move_elimination_) {
    eliminate_immobile_seats(event);
    if (finish_if_eliminated()) {
      return;
    }
  }
  if (state_.quiet_plies == kQuietLimit) {
    finish(TerminalReason::NoCollisionLimit);
  } else {
    advance(candidate, event);
  }
}

// 各席独立更新身份候选，结合本席已知棋种与公开战斗结果。
void Game::propagate_support(Seat owner) {
  std::array<Cell, kCells> cells{};
  std::size_t count = 0;
  for (Cell cell = 0; cell < kCells; ++cell) {
    if (state_.board[cell].seat == owner) {
      cells[count++] = cell;
    }
  }
  const auto occupied = std::span<const Cell>(cells).first(count);
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    if (!support_rules::propagate_inventory(support_[viewer].data(), occupied.data(), occupied.size(),
                                            remaining_[viewer][owner].data(), state_.alive[owner])) {
      throw std::invalid_argument("identity candidates contradict the seat inventory");
    }
  }
}

void Game::update_piece_support(const Event &event, bool engineer_move, Seat defender_owner) {
  const auto [src, dst] = event.move;
  const auto movement = engineer_move ? kind_bit(Kind::Engineer) : kMovableKinds;
  // 阵亡司令必亮旗；未亮旗同样是公开证据，但不能用来排除存活司令。
  const auto casualty_support = [&](Seat owner, bool removed) {
    if (!removed) {
      return kAllKinds;
    }
    return event.revealed_flags[owner] != kNoCell
             ? kind_bit(Kind::Marshal)
             : std::uint16_t(kAllKinds & ~kind_bit(Kind::Marshal));
  };
  bool inventory_changed = event.outcome != Outcome::Quiet;
  for (Seat viewer = 0; viewer < kSeats; ++viewer) {
    auto &support = support_[viewer];
    auto attacker = static_cast<std::uint16_t>(support[src] & movement);
    auto defender = support[dst];
    inventory_changed |= attacker != support[src];
    if (event.outcome != Outcome::Quiet) {
      // 此处尚未轮转，事件中的退场只可能来自本次夺旗。
      const bool flag_captured = event.eliminated & (1U << defender_owner);
      defender &= flag_captured ? kind_bit(Kind::Flag)
                                : std::uint16_t(kAllKinds & ~kind_bit(Kind::Flag));
      attacker &= casualty_support(event.actor, event.outcome != Outcome::AttackerWins);
      defender &= casualty_support(defender_owner, event.outcome != Outcome::DefenderWins);
      const auto outcome = static_cast<unsigned>(event.outcome) - 1;
      const auto compatible_attacker =
        std::uint16_t(attacker & kAttackerSupport[outcome][defender]);
      defender &= kDefenderSupport[outcome][attacker];
      attacker = compatible_attacker;
      const auto record_casualty = [&](Seat owner, std::uint16_t mask) {
        if (std::has_single_bit(mask)) {
          auto &count = remaining_[viewer][owner][std::countr_zero(mask)];
          if (count == 0) {
            throw std::invalid_argument("known casualties exceed the seat inventory");
          }
          --count;
        }
      };
      if (event.outcome != Outcome::AttackerWins) {
        record_casualty(event.actor, attacker);
      }
      if (event.outcome != Outcome::DefenderWins) {
        record_casualty(defender_owner, defender);
      }
    }
    support[src] = 0;
    switch (event.outcome) {
    case Outcome::Quiet:
    case Outcome::AttackerWins:
      support[dst] = attacker;
      break;
    case Outcome::DefenderWins:
      support[dst] = defender;
      break;
    case Outcome::BothRemoved:
      support[dst] = 0;
      break;
    }
    for (const auto flag : event.revealed_flags) {
      if (flag != kNoCell) {
        support[flag] = kind_bit(Kind::Flag);
      }
    }
  }
  // 候选减少或发生战损时传播，其余静默移动只搬运候选。
  if (inventory_changed) {
    propagate_support(event.actor);
    if (defender_owner != kNoSeat) {
      propagate_support(defender_owner);
    }
  }
}

// 按战斗、亮旗、淘汰、静默判和、轮转的固定顺序推进裁判。
void Game::apply(Move move) {
  const auto [src, dst] = move;
  const Piece attacker = state_.board[src];
  const Piece defender = state_.board[dst];
  auto &event = history_.emplace_back();
  event.actor = attacker.seat;
  event.move = move;
  event.outcome =
    defender.seat == kNoSeat ? Outcome::Quiet : combat_outcome(attacker.kind, defender.kind);

  const bool reveal_engineer = attacker.kind == Kind::Engineer &&
                               (state_.known_engineer[src] || !destinations(src, false)[dst]);
  state_.board[src] = {};
  state_.moved.reset(src);
  state_.known_engineer.reset(src);
  if (event.outcome == Outcome::Quiet || event.outcome == Outcome::AttackerWins) {
    state_.board[dst] = attacker;
    state_.moved.set(dst);
    state_.known_engineer.set(dst, reveal_engineer);
  } else if (event.outcome == Outcome::BothRemoved) {
    state_.board[dst] = {};
    state_.moved.reset(dst);
    state_.known_engineer.reset(dst);
  }

  auto reveal_flag = [&](Seat seat) {
    for (Cell cell = 0; cell < kCells; ++cell) {
      if (state_.board[cell] == Piece{seat, Kind::Flag}) {
        state_.revealed_flags[seat] = cell;
        event.revealed_flags[seat] = cell;
        break;
      }
    }
  };
  if (attacker.kind == Kind::Marshal &&
      (event.outcome == Outcome::BothRemoved || event.outcome == Outcome::DefenderWins)) {
    reveal_flag(attacker.seat);
  }
  if (defender.kind == Kind::Marshal &&
      (event.outcome == Outcome::BothRemoved || event.outcome == Outcome::AttackerWins)) {
    reveal_flag(defender.seat);
  }
  if (defender.kind == Kind::Flag) {
    // 先记录夺旗退场，避免把已经被夺的军旗重新推断到另一座大本营。
    eliminate(defender.seat, EliminationReason::FlagCaptured, event);
  }
  // 普通子力无法到达的合法终点才足以证明工兵身份；不读取对手的隐藏等级。
  update_piece_support(event, reveal_engineer, defender.seat);

  ++state_.ply;
  state_.quiet_plies = event.outcome == Outcome::Quiet ? state_.quiet_plies + 1 : 0;
  settle_turn(static_cast<Seat>((attacker.seat + 1) % kSeats), event);
  event.done = done();
  event.winner = winner();
}

} // namespace junqi
