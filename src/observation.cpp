#include "junqi/observation.hpp"

#include <algorithm>
#include <stdexcept>

namespace junqi {

PlayerView player_view(const Game& game, Seat viewer) {
    if (viewer >= kSeats) {
        throw std::invalid_argument("invalid observer seat");
    }

    const auto& state = game.state();
    const auto& support = game.piece_support(viewer);
    PlayerView result{{}, game.history(), viewer, state.turn, game.first(),
                      state.ply, state.quiet_plies, state.done, state.winner, state.alive};
    for (Cell cell = 0; cell < kCells; ++cell) {
        const auto [owner, kind] = state.board[cell];
        if (owner == kNoSeat) {
            continue;
        }
        auto& visible = result.board[cell];
        visible.owner = owner;
        visible.has_moved = state.moved[cell];
        visible.known_engineer = state.known_engineer[cell];
        visible.piece_support = support[cell];
        if (owner == viewer) {
            visible.own_kind = static_cast<int>(kind);
        }
        if (state.revealed_flags[owner] == cell) {
            visible.public_kind = static_cast<int>(Kind::Flag);
        } else if (visible.known_engineer) {
            visible.public_kind = static_cast<int>(Kind::Engineer);
        }
    }
    return result;
}

Observation observe(const PlayerView& view, std::size_t history_limit, bool canonical) {
    if (view.viewer >= kSeats || history_limit > kMaxHistory) {
        throw std::invalid_argument("invalid observer or history limit");
    }
    const auto& topology = Board::get();
    const int rotation = canonical ? -view.viewer : 0;
    auto seat = [rotation](int value) {
        return value >= 0 && value < kSeats ? (value + rotation + kSeats) % kSeats : -1;
    };
    auto cell = [&](Cell value) {
        return value < kCells ? static_cast<int>(topology.rotate(value, rotation)) : -1;
    };
    auto team = [rotation](int value) {
        return value < 0 ? -1 : (value + rotation + kSeats) % 2;
    };

    Observation result;
    for (Cell original = 0; original < kCells; ++original) {
        const int index = cell(original);
        const auto& visible = view.board[original];
        const auto coords = topology.coordinates[index];
        const std::array<std::int16_t, kCellFeatures> row{
            static_cast<std::int16_t>(topology.terrain[index]),
            static_cast<std::int16_t>(seat(visible.owner)),
            static_cast<std::int16_t>(visible.own_kind),
            static_cast<std::int16_t>(visible.public_kind),
            static_cast<std::int16_t>(visible.owner < 0 ? -1 : visible.has_moved),
            static_cast<std::int16_t>(visible.owner < 0 ? -1 : visible.known_engineer),
            static_cast<std::int16_t>(coords.x),
            static_cast<std::int16_t>(coords.y),
        };
        std::copy(row.begin(), row.end(), result.cells.begin() + index * kCellFeatures);
        result.piece_support[index] = visible.piece_support;
    }

    const auto count = std::min(history_limit, view.events.size());
    result.history.assign(history_limit * kEventFeatures, -1);
    auto output = result.history.begin() + (history_limit - count) * kEventFeatures;
    for (const auto& event : view.events.last(count)) {
        output[0] = static_cast<std::int16_t>(seat(event.actor));
        output[1] = static_cast<std::int16_t>(cell(event.move.src));
        output[2] = static_cast<std::int16_t>(cell(event.move.dst));
        output[3] = static_cast<std::int16_t>(event.outcome);
        unsigned eliminated = 0;
        for (Seat s = 0; s < kSeats; ++s) {
            const auto rotated = seat(s);
            output[4 + rotated] = static_cast<std::int16_t>(cell(event.revealed_flags[s]));
            eliminated |= ((event.eliminated >> s) & 1U) << rotated;
        }
        output[8] = static_cast<std::int16_t>(eliminated);
        output[9] = static_cast<std::int16_t>(team(event.winner));
        output += kEventFeatures;
    }

    result.global = {
        seat(view.viewer), seat(view.turn), static_cast<std::int32_t>(view.ply),
        static_cast<std::int32_t>(view.quiet_plies), view.done, team(view.winner),
        0, 0, 0, 0, static_cast<std::int32_t>(count), seat(view.first),
    };
    for (Seat s = 0; s < kSeats; ++s) {
        result.global[6 + seat(s)] = view.alive[s];
    }
    return result;
}

Observation observe(const Game& game, Seat viewer, std::size_t history_limit, bool canonical) {
    return observe(player_view(game, viewer), history_limit, canonical);
}

}  // namespace junqi
