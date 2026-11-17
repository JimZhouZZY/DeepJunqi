#pragma once

#include "device.cuh"

struct LegalTargets {
    static constexpr int word_count = (cells + 31) / 32;
    unsigned words[word_count]{};

    __device__ bool contains(int cell) const {
        return (words[cell / 32] & (1u << (cell % 32))) != 0;
    }

    __device__ void insert(int cell) {
        words[cell / 32] |= 1u << (cell % 32);
    }
};

namespace legal_detail {

inline constexpr int engineer = 0;
inline constexpr int marshal = 8;
inline constexpr int bomb = 10;
inline constexpr int camp = 1;
inline constexpr int headquarters = 2;

__device__ inline bool movable_source(const DeviceGame& game, const DeviceBoard& board,
                                      int seat, int source) {
    const int kind = game.kind[source];
    return game.owner[source] == seat && board.terrain[source] != headquarters &&
           (kind <= marshal || kind == bomb);
}

__device__ inline bool allowed_destination(const DeviceGame& game, const DeviceBoard& board,
                                           int seat, int destination) {
    const int owner = game.owner[destination];
    return owner == no_cell || (((owner ^ seat) & 1) && board.terrain[destination] != camp);
}

}  // namespace legal_detail

// Source indexing is absolute; output destinations can optionally be rotated.
// The current turn does not constrain probes for a given seat.
__device__ inline LegalTargets legal_targets(const DeviceGame& game, const DeviceBoard& board,
                                             int seat, int source, bool use_engineer = true,
                                             const unsigned char* output_rotation = nullptr) {
    LegalTargets targets;
    if (seat < 0 || seat >= seats || source < 0 || source >= cells ||
        !legal_detail::movable_source(game, board, seat, source)) {
        return targets;
    }

    for (int edge = board.road_offsets[source]; edge < board.road_offsets[source + 1]; ++edge) {
        const int destination = board.road[edge];
        if (legal_detail::allowed_destination(game, board, seat, destination)) {
            targets.insert(output_rotation == nullptr ? destination : output_rotation[destination]);
        }
    }
    if (use_engineer && game.kind[source] == legal_detail::engineer) {
        unsigned char queue[cells];
        LegalTargets visited;
        queue[0] = static_cast<unsigned char>(source);
        visited.insert(source);
        int end = 1;
        for (int index = 0; index < end; ++index) {
            const int cell = queue[index];
            for (int edge = board.rail_offsets[cell]; edge < board.rail_offsets[cell + 1]; ++edge) {
                const int destination = board.rail[edge];
                if (visited.contains(destination)) {
                    continue;
                }
                visited.insert(destination);
                if (legal_detail::allowed_destination(game, board, seat, destination)) {
                    targets.insert(output_rotation == nullptr ? destination : output_rotation[destination]);
                }
                // Engineers may turn on rail, but never traverse an occupied cell.
                if (game.owner[destination] == no_cell) {
                    queue[end++] = static_cast<unsigned char>(destination);
                }
            }
        }
    } else {
        for (int ray = board.source_ray_offsets[source]; ray < board.source_ray_offsets[source + 1]; ++ray) {
            for (int edge = board.ray_offsets[ray]; edge < board.ray_offsets[ray + 1]; ++edge) {
                const int destination = board.ray_cells[edge];
                if (legal_detail::allowed_destination(game, board, seat, destination)) {
                    targets.insert(output_rotation == nullptr ? destination : output_rotation[destination]);
                }
                if (game.owner[destination] != no_cell) {
                    break;
                }
            }
        }
    }
    return targets;
}

__device__ inline bool can_move_to(const DeviceGame& game, const DeviceBoard& board, int seat,
                                   int source, int destination, bool use_engineer = true) {
    return destination >= 0 && destination < cells && source != destination &&
           legal_targets(game, board, seat, source, use_engineer).contains(destination);
}

__device__ inline bool has_move(const DeviceGame& game, const DeviceBoard& board, int seat) {
    if (seat < 0 || seat >= seats) {
        return false;
    }
    for (int source = 0; source < cells; ++source) {
        if (!legal_detail::movable_source(game, board, seat, source)) {
            continue;
        }
        for (int edge = board.road_offsets[source]; edge < board.road_offsets[source + 1]; ++edge) {
            if (legal_detail::allowed_destination(game, board, seat, board.road[edge])) {
                return true;
            }
        }
        // Each rail neighbor is the first cell of a ray. Every legal long
        // movement starts with a legal one-edge movement.
        for (int edge = board.rail_offsets[source]; edge < board.rail_offsets[source + 1]; ++edge) {
            if (legal_detail::allowed_destination(game, board, seat, board.rail[edge])) {
                return true;
            }
        }
    }
    return false;
}
