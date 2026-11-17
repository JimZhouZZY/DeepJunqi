#pragma once

#include "device.cuh"
#include "legal.cuh"

namespace step_detail {

inline constexpr int engineer = 0;
inline constexpr int marshal = 8;
inline constexpr int mine = 9;
inline constexpr int bomb = 10;
inline constexpr int flag = 11;
inline constexpr int unknown = 12;
inline constexpr int headquarters = 2;
inline constexpr int quiet_limit = 70;

enum Result { quiet, attacker_wins, defender_wins, both_removed };

__device__ constexpr unsigned short kind_bit(int kind) { return 1u << kind; }

inline constexpr unsigned short ranks = (1u << (marshal + 1)) - 1;
inline constexpr unsigned short all_kinds = (1u << unknown) - 1;
inline constexpr unsigned short movable = ranks | (1u << bomb);

__device__ inline Result combat(int attacker, int defender) {
    if (attacker == bomb || defender == bomb) return both_removed;
    if (defender == flag || (defender == mine && attacker == engineer)) return attacker_wins;
    if (attacker == defender) return both_removed;
    return attacker > defender ? attacker_wins : defender_wins;
}

// A regular survivor outranks at least one regular casualty exactly when
// it outranks the lowest kind in the casualty mask. Bombs never survive.
__device__ inline unsigned stronger_ranks(unsigned removed) {
    const unsigned removed_ranks = removed & ranks;
    if (removed_ranks == 0) return 0;
    const unsigned lowest_bit = removed_ranks & (0u - removed_ranks);
    return ranks & ~((lowest_bit << 1) - 1u);
}

__device__ inline unsigned attack_survival(unsigned defender) {
    if (defender & kind_bit(flag)) return ranks;
    return stronger_ranks(defender) | ((defender & kind_bit(mine)) ? kind_bit(engineer) : 0);
}

__device__ inline unsigned defense_survival(unsigned attacker) {
    // Movement has already excluded flags and mines from the attacker mask.
    return stronger_ranks(attacker) |
        ((attacker & (ranks & ~kind_bit(engineer))) ? kind_bit(mine) : 0);
}

__device__ inline void clear_piece(DeviceGame& game, int cell) {
    game.owner[cell] = no_cell;
    game.kind[cell] = unknown;
    game.moved[cell] = 0;
    game.known_engineer[cell] = 0;
}

__device__ inline void eliminate(DeviceGame& game, int seat, DeviceEvent& event) {
    game.alive[seat] = 0;
    game.revealed_flags[seat] = no_cell;
    event.eliminated |= 1u << seat;
    for (int cell = 0; cell < cells; ++cell) {
        if (game.owner[cell] != seat) continue;
        clear_piece(game, cell);
        for (int viewer = 0; viewer < seats; ++viewer) game.support[viewer][cell] = 0;
    }
}

__device__ inline bool finish_if_eliminated(DeviceGame& game) {
    const bool even_alive = game.alive[0] || game.alive[2];
    const bool odd_alive = game.alive[1] || game.alive[3];
    if (even_alive && odd_alive) return false;
    game.done = 1;
    game.turn = no_cell;
    game.winner = even_alive == odd_alive ? -1 : (even_alive ? 0 : 1);
    return true;
}

__device__ inline void reveal_flag(DeviceGame& game, int seat, DeviceEvent& event) {
    for (int cell = 0; cell < cells; ++cell) {
        if (game.owner[cell] == seat && game.kind[cell] == flag) {
            game.revealed_flags[seat] = cell;
            event.revealed_flags[seat] = cell;
            return;
        }
    }
}

__device__ inline void update_support(DeviceGame& game, const DeviceEvent& event, bool engineer_move) {
    const unsigned movement = engineer_move ? kind_bit(engineer) : movable;
    unsigned casualty = all_kinds;
    for (int seat = 0; seat < seats; ++seat) {
        if (event.revealed_flags[seat] != no_cell) casualty = kind_bit(marshal);
    }
    for (int viewer = 0; viewer < seats; ++viewer) {
        auto* support = game.support[viewer];
        const unsigned attacker = support[event.src] & movement;
        const unsigned defender = support[event.dst];
        support[event.src] = 0;
        switch (event.outcome) {
            case quiet:
                support[event.dst] = attacker;
                break;
            case attacker_wins:
                support[event.dst] = attacker & attack_survival(defender & casualty);
                break;
            case defender_wins:
                support[event.dst] = defender & defense_survival(attacker & casualty);
                break;
            case both_removed:
                support[event.dst] = 0;
                break;
        }
        for (int seat = 0; seat < seats; ++seat) {
            const int revealed = event.revealed_flags[seat];
            if (revealed != no_cell) support[revealed] = kind_bit(flag);
        }
    }
}

}  // namespace step_detail

__device__ constexpr unsigned short step_kind_bit(int kind) {
    return step_detail::kind_bit(kind);
}

__device__ inline unsigned short placement_support(const DeviceBoard& board, int cell) {
    using namespace step_detail;
    const int row = (cell % 30) / 5;
    unsigned support = ranks;
    if (row != 0) support |= kind_bit(bomb);
    if (row >= 4) support |= kind_bit(mine);
    if (board.terrain[cell] == headquarters) support |= kind_bit(flag);
    return support;
}

__device__ inline void advance_turn(DeviceGame& game, const DeviceBoard& board,
                                    int candidate, DeviceEvent& event) {
    while (!step_detail::finish_if_eliminated(game)) {
        if (game.alive[candidate]) {
            if (has_move(game, board, candidate)) {
                game.turn = candidate;
                return;
            }
            step_detail::eliminate(game, candidate, event);
        }
        candidate = (candidate + 1) % seats;
    }
}

// The caller validates legality before applying the action.
__device__ inline void apply_move(DeviceGame& game, const DeviceBoard& board, int source, int target) {
    using namespace step_detail;
    const int attacker = game.kind[source];
    const int attacker_seat = game.owner[source];
    const int defender = game.kind[target];
    const int defender_seat = game.owner[target];
    const Result result = defender_seat == no_cell ? quiet : combat(attacker, defender);
    auto& event = game.events[game.ply % history_capacity];
    event.actor = attacker_seat;
    event.src = source;
    event.dst = target;
    event.outcome = result;
    event.eliminated = 0;
    for (int seat = 0; seat < seats; ++seat) event.revealed_flags[seat] = no_cell;

    const bool reveal_engineer = attacker == engineer &&
        (game.known_engineer[source] || !can_move_to(game, board, attacker_seat, source, target, false));
    clear_piece(game, source);
    if (result == quiet || result == attacker_wins) {
        game.owner[target] = attacker_seat;
        game.kind[target] = attacker;
        game.moved[target] = 1;
        game.known_engineer[target] = reveal_engineer;
    } else if (result == both_removed) {
        clear_piece(game, target);
    }

    if (attacker == marshal && (result == both_removed || result == defender_wins)) {
        reveal_flag(game, attacker_seat, event);
    }
    if (defender == marshal && (result == both_removed || result == attacker_wins)) {
        reveal_flag(game, defender_seat, event);
    }
    update_support(game, event, reveal_engineer);
    if (defender == flag) eliminate(game, defender_seat, event);

    ++game.ply;
    game.quiet_plies = result == quiet ? game.quiet_plies + 1 : 0;
    if (!finish_if_eliminated(game)) {
        if (game.quiet_plies == quiet_limit) {
            game.done = 1;
            game.turn = no_cell;
        } else {
            advance_turn(game, board, (attacker_seat + 1) % seats, event);
        }
    }
    event.winner = game.winner;
}
