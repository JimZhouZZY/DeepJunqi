#pragma once

struct LegalTargets {
  static constexpr int word_count = (cells + 31) / 32;
  unsigned words[word_count]{};

  __device__ bool contains(int cell) const { return (words[cell / 32] & (1u << (cell % 32))) != 0; }

  __device__ void insert(int cell) { words[cell / 32] |= 1u << (cell % 32); }
};

namespace legal_detail {

inline constexpr int engineer = 0;
inline constexpr int marshal = 8;
inline constexpr int bomb = 10;

__device__ inline bool movable_source(const DeviceGame &game, const DeviceBoard &board, int seat,
                                      int source) {
  const int kind = game.kind[source];
  return game.owner[source] == seat && board.terrain[source] != headquarters &&
         (kind <= marshal || kind == bomb);
}

__device__ inline bool allowed_destination(const DeviceGame &game, const DeviceBoard &board,
                                           int seat, int destination,
                                           bool ignore_teammate = false) {
  const int owner = game.owner[destination];
  return owner == no_cell || (ignore_teammate && owner == (seat + seats / 2) % seats) ||
         (((owner ^ seat) & 1) && board.terrain[destination] != camp);
}

// 一条合法铁路走法必有合法首步。是否存在走法只取决于相邻格，不需要棋种真值。
__device__ inline bool has_open_neighbor(const DeviceGame &game, const DeviceBoard &board, int seat,
                                         int source, bool ignore_teammate = false) {
  if (game.owner[source] != seat || board.terrain[source] == headquarters) {
    return false;
  }
  for (int edge = board.road_offsets[source]; edge < board.road_offsets[source + 1]; ++edge) {
    if (allowed_destination(game, board, seat, board.road[edge], ignore_teammate)) {
      return true;
    }
  }
  for (int edge = board.rail_offsets[source]; edge < board.rail_offsets[source + 1]; ++edge) {
    if (allowed_destination(game, board, seat, board.rail[edge], ignore_teammate)) {
      return true;
    }
  }
  return false;
}

template <class Game>
__device__ inline bool restricted_source(const Game &game, int seat, int source) {
  if constexpr (seats == 2) {
    return game.repetition_mode == 1 && game.trails[seat].latest == source &&
           game.trails[seat].oldest != no_cell;
  }
  return false;
}

template <class Game>
__device__ inline bool restricted_destination(const Game &game, int seat, int source,
                                               int destination) {
  if constexpr (seats == 2)
    return game.trails[seat].blocks(source, destination);
  return false;
}

} // namespace legal_detail

// 起点用绝对格号，落点可旋转到指定视角。查询可以指定任一席位。
__device__ inline LegalTargets legal_targets(const DeviceGame &game, const DeviceBoard &board,
                                             int seat, int source, bool use_engineer = true,
                                             const unsigned char *output_rotation = nullptr) {
  LegalTargets targets;
  if (seat < 0 || seat >= seats || source < 0 || source >= cells ||
      !legal_detail::movable_source(game, board, seat, source)) {
    return targets;
  }

  const bool restricted = legal_detail::restricted_source(game, seat, source);
  for (int edge = board.road_offsets[source]; edge < board.road_offsets[source + 1]; ++edge) {
    const int destination = board.road[edge];
    if (legal_detail::allowed_destination(game, board, seat, destination) &&
        (!restricted || !legal_detail::restricted_destination(game, seat, source, destination))) {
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
        if (legal_detail::allowed_destination(game, board, seat, destination) &&
            (!restricted || !legal_detail::restricted_destination(game, seat, source, destination))) {
          targets.insert(output_rotation == nullptr ? destination : output_rotation[destination]);
        }
        // 工兵可在铁路转弯，搜索路径遇到有子的格位即停止扩展。
        if (game.owner[destination] == no_cell) {
          queue[end++] = static_cast<unsigned char>(destination);
        }
      }
    }
  } else {
    for (int ray = board.source_ray_offsets[source]; ray < board.source_ray_offsets[source + 1];
         ++ray) {
      for (int edge = board.ray_offsets[ray]; edge < board.ray_offsets[ray + 1]; ++edge) {
        const int destination = board.ray_cells[edge];
        if (legal_detail::allowed_destination(game, board, seat, destination) &&
            (!restricted || !legal_detail::restricted_destination(game, seat, source, destination))) {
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

__device__ inline bool can_move_to(const DeviceGame &game, const DeviceBoard &board, int seat,
                                   int source, int destination, bool use_engineer = true) {
  return destination >= 0 && destination < cells && source != destination &&
         legal_targets(game, board, seat, source, use_engineer).contains(destination);
}

__device__ inline bool has_move(const DeviceGame &game, const DeviceBoard &board, int seat) {
  if (seat < 0 || seat >= seats) {
    return false;
  }
  for (int source = 0; source < cells; ++source) {
    if (!legal_detail::movable_source(game, board, seat, source) ||
        !legal_detail::has_open_neighbor(game, board, seat, source))
      continue;
    if (!legal_detail::restricted_source(game, seat, source))
      return true;
    const auto targets = legal_targets(game, board, seat, source);
    for (const auto word : targets.words)
      if (word != 0)
        return true;
  }
  return false;
}
