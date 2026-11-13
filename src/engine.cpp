#include "junqi/engine.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <random>
#include <stdexcept>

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

bool allowed_at(Cell cell, Kind kind) {
    const unsigned row = (cell % 30) / 5;
    switch (kind) {
        case Kind::Flag: return Board::get().terrain[cell] == Terrain::Headquarters;
        case Kind::Mine: return row >= 4;
        case Kind::Bomb: return row != 0;
        default: return kind_index(kind) < kKindCount;
    }
}

void validate_layout(const Layout& layout, Seat seat) {
    auto remaining = kInventory;
    const auto cells = Board::get().deployment_cells(seat);
    for (std::size_t i = 0; i < layout.size(); ++i) {
        const auto kind = layout[i];
        if (!allowed_at(cells[i], kind) || remaining[kind_index(kind)] == 0) {
            throw std::invalid_argument("illegal layout or incorrect inventory");
        }
        --remaining[kind_index(kind)];
    }
}

// Only Flag, Mine and Bomb have restricted placement. After reserving the
// flag, feasibility for the other two depends on their individual and joint
// capacities. All remaining pieces may fill any slot.
bool can_complete(std::span<const Cell> cells,
                  const std::array<std::uint8_t, kKindCount>& remaining) {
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
    // Both headquarters are in the rear row and can hold either restricted kind.
    return mines >= remaining[kind_index(Kind::Mine)] + flag
        && bombs >= remaining[kind_index(Kind::Bomb)] + flag
        && either >= remaining[kind_index(Kind::Mine)] + remaining[kind_index(Kind::Bomb)] + flag;
}

constexpr Outcome combat(Kind attacker, Kind defender) {
    if (attacker == Kind::Bomb || defender == Kind::Bomb) {
        return Outcome::BothRemoved;
    }
    if (defender == Kind::Flag || (defender == Kind::Mine && attacker == Kind::Engineer)) {
        return Outcome::AttackerWins;
    }
    if (attacker == defender) {
        return Outcome::BothRemoved;
    }
    return attacker > defender ? Outcome::AttackerWins : Outcome::DefenderWins;
}

constexpr std::uint16_t kind_bit(Kind kind) {
    return static_cast<std::uint16_t>(1U << kind_index(kind));
}

constexpr std::size_t kSupportCount = 1U << kKindCount;
constexpr auto kAllKinds = static_cast<std::uint16_t>(kSupportCount - 1);
constexpr auto kMovableKinds = static_cast<std::uint16_t>(
    kAllKinds & ~(kind_bit(Kind::Mine) | kind_bit(Kind::Flag)));

// For each possible mask of the removed piece, cache the compatible kinds
// of the survivor. The caller then intersects with the survivor's own mask.
constexpr auto combat_support(bool attacker_survives) {
    std::array<std::uint16_t, kSupportCount> result{};
    for (std::size_t i = 0; i < kKindCount; ++i) {
        const auto removed = static_cast<Kind>(i);
        for (std::size_t j = 0; j < kKindCount; ++j) {
            const auto survivor = static_cast<Kind>(j);
            if (attacker_survives ? combat(survivor, removed) == Outcome::AttackerWins
                                  : combat(removed, survivor) == Outcome::DefenderWins) {
                result[1U << i] |= kind_bit(survivor);
            }
        }
    }
    for (std::size_t mask = 1; mask < kSupportCount; ++mask) {
        const auto bit = std::size_t{1} << std::countr_zero(mask);
        result[mask] |= result[mask ^ bit] | result[bit];
    }
    return result;
}

constexpr auto kAttackSurvival = combat_support(true);
constexpr auto kDefenseSurvival = combat_support(false);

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

std::uint64_t sample_below(std::mt19937_64& rng, std::uint64_t bound) {
    const auto threshold = (std::uint64_t{0} - bound) % bound;
    auto value = rng();
    while (value < threshold) {
        value = rng();
    }
    return value % bound;
}

}  // namespace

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
    const auto& board = Board::get();
    return action_id({board.rotate(move.src, quarter_turns), board.rotate(move.dst, quarter_turns)});
}

std::uint16_t deployment_mask(Seat seat, std::span<const Kind> prefix) {
    if (!valid_seat(seat) || prefix.size() > kLayoutSize) {
        throw std::invalid_argument("invalid deployment seat or prefix length");
    }
    const std::span<const Cell> cells{Board::get().deployment_cells(seat)};
    auto remaining = kInventory;
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const Kind kind = prefix[i];
        if (!allowed_at(cells[i], kind) || remaining[kind_index(kind)] == 0) {
            throw std::invalid_argument("invalid deployment prefix");
        }
        --remaining[kind_index(kind)];
    }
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
    // Choose the flag, mines and bombs in constraint order. Shuffle the
    // remaining ranks into the empty slots. This is a sampler, not a policy.
    const std::span<const Cell> cells{Board::get().deployment_cells(0)};
    for (auto& layout : layouts) {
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
        for (auto& kind : layout) {
            if (kind == Kind::Unknown) {
                kind = *next++;
            }
        }
    }
    return layouts;
}

Game::Game(const Layouts& layouts, Seat first) : layouts_(layouts), first_(first) {
    if (!valid_seat(first)) {
        throw std::invalid_argument("invalid first seat");
    }
    for (Seat seat = 0; seat < kSeats; ++seat) {
        validate_layout(layouts[seat], seat);
        const auto cells = Board::get().deployment_cells(seat);
        for (std::size_t i = 0; i < cells.size(); ++i) {
            const auto cell = cells[i];
            const auto kind = layouts[seat][i];
            state_.board[cell] = {seat, kind};
            const auto public_support = placement_support(cell);
            for (auto& support : support_) {
                support[cell] = public_support;
            }
            support_[seat][cell] = kind_bit(kind);
        }
    }
    Event opening;
    advance(first, opening);
}

Game Game::random(std::uint64_t seed, Seat first) {
    return Game(random_layouts(seed), first);
}

Game Game::from_position(const State& state) {
    if (!valid_seat(state.turn) || state.done || state.winner != -1
        || state.quiet_plies >= kQuietLimit
        || state.ply >= static_cast<unsigned>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("fixture must be an unfinished position");
    }
    for (std::size_t cell = 0; cell < state.board.size(); ++cell) {
        const auto [seat, kind] = state.board[cell];
        const bool valid = seat == kNoSeat
            ? kind == Kind::Unknown && !state.moved[cell] && !state.known_engineer[cell]
            : valid_seat(seat) && state.alive[seat] && kind_index(kind) < kKindCount
                && (!state.known_engineer[cell] || (kind == Kind::Engineer && state.moved[cell]));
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
    for (auto& layout : game.layouts_) {
        layout.fill(Kind::Unknown);
    }
    game.state_ = state;
    game.first_ = state.turn;
    // A fixture may begin after arbitrary movement. Only reconstruct facts
    // present in the supplied position; there is no initial deployment log.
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
    Event opening;
    game.advance(state.turn, opening);
    return game;
}

std::bitset<kCells> Game::destinations(Cell source, bool use_engineer) const {
    const auto& topology = Board::get();
    const Piece piece = state_.board[source];
    std::bitset<kCells> result;
    if (!movable(piece.kind) || topology.terrain[source] == Terrain::Headquarters) {
        return result;
    }

    auto mark = [&](Cell cell) {
        const Seat owner = state_.board[cell].seat;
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
        for (const auto& ray : topology.rays[source]) {
            for (const Cell cell : ray) {
                if (!mark(cell)) {
                    break;
                }
            }
        }
    }
    return result;
}

bool Game::has_move(Seat seat) const {
    for (Cell src = 0; src < kCells; ++src) {
        if (state_.board[src].seat == seat && destinations(src, true).any()) {
            return true;
        }
    }
    return false;
}

void Game::legal_actions(std::vector<ActionId>& output) const {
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
    if (done() || id < 0 || id >= kCells * kCells) {
        return false;
    }
    const auto src = static_cast<Cell>(id / kCells);
    const auto dst = static_cast<Cell>(id % kCells);
    return src != dst && state_.board[src].seat == turn() && destinations(src, true)[dst];
}

void Game::step(ActionId id) {
    if (!is_legal(id)) {
        throw std::invalid_argument("illegal action for the active seat");
    }
    apply(decode_action(id));
}

void Game::eliminate(Seat seat, Event& event) {
    state_.alive[seat] = false;
    state_.revealed_flags[seat] = kNoCell;
    event.eliminated |= static_cast<std::uint8_t>(1U << seat);
    for (Cell cell = 0; cell < kCells; ++cell) {
        if (state_.board[cell].seat == seat) {
            state_.board[cell] = {};
            state_.moved.reset(cell);
            state_.known_engineer.reset(cell);
            for (auto& support : support_) {
                support[cell] = 0;
            }
        }
    }
}

bool Game::finish_if_eliminated() {
    const bool even = state_.alive[0] || state_.alive[2];
    const bool odd = state_.alive[1] || state_.alive[3];
    if (even && odd) {
        return false;
    }
    state_.done = true;
    state_.turn = kNoSeat;
    state_.winner = even == odd ? -1 : (even ? 0 : 1);
    return true;
}

void Game::advance(Seat candidate, Event& event) {
    while (!finish_if_eliminated()) {
        if (state_.alive[candidate]) {
            if (has_move(candidate)) {
                state_.turn = candidate;
                return;
            }
            eliminate(candidate, event);
        }
        candidate = static_cast<Seat>((candidate + 1) % kSeats);
    }
}

void Game::update_piece_support(const Event& event, bool engineer_move) {
    const auto [src, dst] = event.move;
    const auto movement = engineer_move ? kind_bit(Kind::Engineer) : kMovableKinds;
    const auto disclosed_casualty = std::ranges::any_of(event.revealed_flags, [](Cell cell) {
        return cell != kNoCell;
    }) ? kind_bit(Kind::Marshal) : kAllKinds;
    for (auto& support : support_) {
        const auto attacker = static_cast<std::uint16_t>(support[src] & movement);
        const auto defender = support[dst];
        support[src] = 0;
        switch (event.outcome) {
            case Outcome::Quiet:
                support[dst] = attacker;
                break;
            case Outcome::AttackerWins:
                support[dst] = attacker & kAttackSurvival[defender & disclosed_casualty];
                break;
            case Outcome::DefenderWins:
                support[dst] = defender & kDefenseSurvival[attacker & disclosed_casualty];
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
}

void Game::apply(Move move) {
    const auto [src, dst] = move;
    const Piece attacker = state_.board[src];
    const Piece defender = state_.board[dst];
    Event event;
    event.actor = attacker.seat;
    event.move = move;
    event.outcome = defender.seat == kNoSeat ? Outcome::Quiet : combat(attacker.kind, defender.kind);
    history_.push_back(event);
    auto& recorded = history_.back();

    const bool reveal_engineer = attacker.kind == Kind::Engineer
        && (state_.known_engineer[src] || !destinations(src, false)[dst]);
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
                recorded.revealed_flags[seat] = cell;
                break;
            }
        }
    };
    if (attacker.kind == Kind::Marshal
        && (event.outcome == Outcome::BothRemoved || event.outcome == Outcome::DefenderWins)) {
        reveal_flag(attacker.seat);
    }
    if (defender.kind == Kind::Marshal
        && (event.outcome == Outcome::BothRemoved || event.outcome == Outcome::AttackerWins)) {
        reveal_flag(defender.seat);
    }
    // The engineer test uses the public movement geometry and occupied cells.
    // A legal move beyond ordinary reach proves that the mover was an engineer.
    update_piece_support(recorded, reveal_engineer);
    if (defender.kind == Kind::Flag) {
        eliminate(defender.seat, recorded);
    }

    ++state_.ply;
    state_.quiet_plies = event.outcome == Outcome::Quiet ? state_.quiet_plies + 1 : 0;
    if (!finish_if_eliminated()) {
        if (state_.quiet_plies == kQuietLimit) {
            state_.done = true;
            state_.turn = kNoSeat;
        } else {
            advance(static_cast<Seat>((attacker.seat + 1) % kSeats), recorded);
        }
    }
    recorded.done = done();
    recorded.winner = winner();
}

}  // namespace junqi
