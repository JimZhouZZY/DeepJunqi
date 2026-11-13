#include "junqi/batch.hpp"
#include "junqi/observation.hpp"

#include <algorithm>
#include <array>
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

void require(bool condition, const std::string& description) {
    if (!condition) {
        throw std::runtime_error(description);
    }
}

template <typename Function>
void require_rejected(Function&& function, const std::string& description) {
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(description);
}

bool contains(const std::vector<Cell>& cells, Cell cell) {
    return std::ranges::find(cells, cell) != cells.end();
}

ActionId id(Cell src, Cell dst) {
    return action_id({src, dst});
}

void board_topology() {
    const auto& board = Board::get();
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
        for (const auto* graph : {&board.road, &board.rail}) {
            const auto& adjacent = (*graph)[src];
            for (const auto dst : adjacent) {
                require(dst < kCells && src != dst, "invalid topology edge");
                require(contains((*graph)[dst], src), "topology edge is not reciprocal");
                require(contains((*graph)[board.rotate(src, 1)], board.rotate(dst, 1)),
                        "topology edge is not rotationally symmetric");
            }
        }
        for (const auto& ray : board.rays[src]) {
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

bool ordinary_continuation(const Board& board, Cell prev, Cell current, Cell next) {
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
    for (const auto& triple : corner_triples) {
        for (int turn = 0; turn < kSeats; ++turn) {
            const auto left = board.rotate(triple[0], turn);
            const auto middle = board.rotate(triple[1], turn);
            const auto right = board.rotate(triple[2], turn);
            if (current == middle && ((prev == left && next == right) ||
                                      (prev == right && next == left))) {
                return true;
            }
        }
    }
    return false;
}

std::vector<ActionId> reference_actions(const State& state) {
    if (state.done) {
        return {};
    }
    const auto& graph = Board::get();
    const auto empty = [&state](Cell cell) { return state.board[cell].seat == kNoSeat; };
    const auto camp = [](Cell cell) {
        const auto local = cell % 30;
        return cell < 120 && (local == 6 || local == 8 || local == 12 ||
                              local == 16 || local == 18);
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
            if (dst != src && (empty(dst) || (!camp(dst) &&
                    state.board[dst].seat % 2 != mover.seat % 2))) {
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
                if (mover.kind == Kind::Engineer ||
                        ordinary_continuation(graph, prev, current, next)) {
                    frontier.emplace(current, next);
                    visited[current][next] = true;
                }
            }
        }
        for (Cell dst = 0; dst < kCells; ++dst) {
            if (reachable[dst]) {
                result.push_back(id(src, dst));
            }
        }
    }
    return result;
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
    };
    for (const auto& example : examples) {
        auto state = fixture();
        state.board[124] = {0, example.attacker};
        state.board[125] = {1, example.defender};
        state.quiet_plies = 17;
        auto game = Game::from_position(state);
        game.step(id(124, 125));
        const auto& event = game.history().back();
        require(event.actor == 0 && event.outcome == example.outcome, "wrong collision result");
        require(game.state().board[124].seat == kNoSeat, "collision left mover on source cell");
        require(game.state().board[125].seat == example.survivor, "wrong collision survivor");
        require(game.state().quiet_plies == 0, "combat must reset quiet-move count");
        if (example.attacker == Kind::Marshal) {
            require(event.revealed_flags[0] == 26 && game.state().revealed_flags[0] == 26,
                    "loss of a Marshal must reveal the seat's flag");
            require(observe(game, 1).cells[26 * kCellFeatures + 3] ==
                        static_cast<std::int16_t>(Kind::Flag), "flag must be public after reveal");
        }
    }
}

void termination_examples() {
    auto state = fixture();
    state.board[51] = {0, Kind::Bomb};
    auto game = Game::from_position(state);
    game.step(id(51, 56));
    require(!game.done() && game.turn() == 2, "defeated seat must be skipped, its teammate plays");
    require(game.history().back().outcome == Outcome::BothRemoved, "bomb must die taking flag");
    require((game.history().back().eliminated & (1 << 1)) != 0, "flag loss must eliminate its seat");
    require(std::ranges::none_of(game.state().board, [](const Piece& piece) {
        return piece.seat == 1;
    }), "defeated seat must be removed from board");

    state = fixture();
    state.alive[3] = false;
    state.board[116] = Piece{};
    state.board[119] = Piece{};
    state.board[51] = {0, Kind::Bomb};
    game = Game::from_position(state);
    game.step(id(51, 56));
    require(game.done() && game.winner() == 0 && game.turn() == kNoSeat,
            "destroying the last opposing flag must win for team 0");
    require(game.legal_actions().empty(), "terminal game has legal actions");

    state = fixture();
    state.board[59] = {1, Kind::Mine};
    game = Game::from_position(state);
    game.step(id(29, 24));
    require(game.turn() == 2 && !game.state().alive[1], "next seat without a move must be skipped");
    require((game.history().back().eliminated & (1 << 1)) != 0,
            "no-move elimination must be recorded");

    state = fixture();
    state.quiet_plies = 69;
    game = Game::from_position(state);
    game.step(id(29, 24));
    require(game.done() && game.winner() == -1, "70th quiet ply must cause a draw");
}

void deployment_and_ids() {
    std::mt19937_64 rng(920117);
    for (int iteration = 0; iteration < 24; ++iteration) {
        Layouts layouts;
        for (Seat seat = 0; seat < kSeats; ++seat) {
            auto& layout = layouts[seat];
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
    for (std::uint64_t seed = 0; seed < 24; ++seed) {
        const auto layouts = random_layouts(seed);
        for (Seat seat = 0; seat < kSeats; ++seat) {
            auto prefix = std::span<const Kind>(layouts[seat]).first(0);
            for (const auto piece : layouts[seat]) {
                const auto mask = deployment_mask(seat, prefix);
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
    const auto forced_prefix = std::span<const Kind>(layout).first(
        static_cast<std::size_t>(last_flag_slot - slots.begin()));
    require(deployment_mask(0, forced_prefix) == flag_bit,
            "final flag slot must not accept a locally legal but infeasible placement");
    auto invalid = random_layouts(281);
    invalid[0][0] = Kind::Flag;
    require_rejected([&] { const Game game(invalid); }, "invalid deployment was accepted");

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
        require(observe(a, 0, 4, true) == observe(b, 0, 4, true),
                "canonical view exposed hidden kind");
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
                static_cast<std::int16_t>(Kind::Marshal), "own kind missing in canonical view");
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

void seeded_oracle_and_replay() {
    std::mt19937_64 rng(210927);
    std::size_t compared = 0;
    constexpr int game_count = 24;
    for (int iteration = 0; iteration < game_count; ++iteration) {
        const auto seed = rng();
        const auto first = static_cast<Seat>(iteration % kSeats);
        auto game = Game::random(seed, first);
        const auto layouts = game.layouts();
        std::vector<ActionId> moves;
        while (!game.done()) {
            for (Seat viewer = 0; viewer < kSeats; ++viewer) {
                const auto& support = game.piece_support(viewer);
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
            require(actual == reference,
                    "legal actions differ from reference at game " + std::to_string(iteration) +
                    " ply " + std::to_string(game.ply()));
            ++compared;
            require(!actual.empty(), "live game must expose at least one legal action");
            const auto action = actual[rng() % actual.size()];
            require(game.is_legal(action), "enumerated move failed is_legal");
            game.step(action);
            moves.push_back(action);
            require(moves.size() < 8000, "random game did not terminate");
        }
        Game replay(layouts, first);
        for (const auto action : moves) {
            replay.step(action);
        }
        require(replay.history() == game.history() && replay.winner() == game.winner(),
                "identical layouts and actions must replay to identical events and outcome");
        for (Seat seat = 0; seat < kSeats; ++seat) {
            require(observe(replay, seat, 16, true) == observe(game, seat, 16, true),
                    "replay must reproduce each seat's terminal observation");
        }
    }
    require(compared > 100, "reference comparison must cover many visited positions");
    std::cout << "Reference agreed on " << compared << " positions across "
              << game_count << " complete games.\n";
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
    require(std::ranges::all_of(batch.games(), [](const Game& game) { return game.ply() == 0; }),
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
    require(std::ranges::all_of(batch.games(), [](const Game& game) { return game.ply() == 1; }),
            "batch failed to advance each live game once");
    std::array<Layouts, 4> invalid_layouts;
    for (std::size_t index = 0; index < invalid_layouts.size(); ++index) {
        invalid_layouts[index] = batch.games()[index].layouts();
    }
    invalid_layouts.back()[0][0] = Kind::Flag;
    require_rejected([&] { batch.reset(invalid_layouts); }, "batch accepted an invalid layout");
    require(std::ranges::all_of(batch.games(), [](const Game& game) { return game.ply() == 1; }),
            "malformed batch reset partially replaced games");

    batch.reset_at(2, 999, 3);
    require(batch.games()[2].ply() == 0 && batch.games()[2].turn() == 3 &&
                batch.games()[1].ply() == 1 && batch.games()[3].ply() == 1,
            "reset_at must affect exactly the selected environment");
}

}  // namespace

int main() {
    try {
        board_topology();
        movement_examples();
        combat_examples();
        termination_examples();
        deployment_and_ids();
        hidden_information();
        seeded_oracle_and_replay();
        batch_isolation();
        std::cout << "All native Junqi validation checks passed.\n";
    } catch (const std::exception& error) {
        std::cerr << "Validation failed: " << error.what() << '\n';
        return 1;
    }
}
