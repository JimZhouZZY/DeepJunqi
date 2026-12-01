#include "device.cuh"
#include "step.cuh"

#include <cstddef>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

namespace {

constexpr int threads = 128;

__device__ int relative_seat(int seat, int viewer) {
  return seat < seats ? (seat + seats - viewer) % seats : -1;
}

__device__ int relative_team(int team, int viewer) {
  return team < 0 ? -1 : (team + viewer) % 2;
}

__device__ int relative_cell(int cell, const unsigned char *rotation) {
  return cell == no_cell ? -1 : rotation[cell];
}

__device__ void initialize_game(DeviceGame &game, const DeviceBoard &board,
                                const unsigned char *layouts, int layout_index, int first) {
  // The host zero-initializes the state allocation before the first launch.
  game.first = first;
  game.turn = game.first;
  game.winner = -1;
  game.done = 0;
  game.ply = 0;
  game.quiet_plies = 0;
  game.repetition_size = 0;
  for (int cell = 0; cell < cells; ++cell) {
    game.owner[cell] = no_cell;
    game.kind[cell] = 12;
    game.moved[cell] = 0;
    game.known_engineer[cell] = 0;
    for (int viewer = 0; viewer < seats; ++viewer)
      game.support[viewer][cell] = 0;
  }
  for (int seat = 0; seat < seats; ++seat) {
    game.alive[seat] = 1;
    game.revealed_flags[seat] = no_cell;
    for (int viewer = 0; viewer < seats; ++viewer)
      for (int kind = 0; kind < step_detail::unknown; ++kind)
        game.remaining[viewer][seat][kind] = step_detail::inventory_count(kind);
    for (int slot = 0; slot < 25; ++slot) {
      const int cell = board.deployment[seat][slot];
      const int kind = layouts[(layout_index * seats + seat) * 25 + slot];
      game.owner[cell] = seat;
      game.kind[cell] = kind;
      const auto visible = placement_support(board, cell);
      for (int viewer = 0; viewer < seats; ++viewer) {
        game.support[viewer][cell] = viewer == seat ? step_kind_bit(kind) : visible;
      }
    }
  }
  for (int owner = 0; owner < seats; ++owner) step_detail::propagate_support(game, owner);
  DeviceEvent opening{};
  advance_turn(game, board, game.first, opening);
  game.repetition_size = 0;
  if (!game.done) step_detail::repetition_count(game, step_detail::state_key(game));
}

__global__ void initialize(DeviceGame *games, const DeviceBoard *topology,
                           const unsigned char *layouts, const unsigned char *first, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  initialize_game(games[index], *topology, layouts, index, first[index]);
}

__global__ void reset_at(DeviceGame *games, const DeviceBoard *topology,
                         const unsigned char *layouts, const unsigned char *first,
                         const int *indices, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  const int game_index = indices[index];
  initialize_game(games[game_index], *topology, layouts, index, first[index]);
}

__device__ void observe_cell(const DeviceGame &game, const DeviceBoard &board, int viewer, int cell,
                             short *features, int *support) {
  const int absolute = board.rotation[viewer][cell];
  const int owner = game.owner[absolute];
  const bool empty = owner == no_cell;
  short *row = features + cell * 8;
  row[0] = board.terrain[cell];
  row[1] = relative_seat(owner, viewer);
  row[2] = owner == viewer ? game.kind[absolute] : -1;
  row[3] = !empty && game.revealed_flags[owner] == absolute
             ? 11
             : (!empty && game.known_engineer[absolute] ? 0 : -1);
  row[4] = empty ? -1 : game.moved[absolute];
  row[5] = empty ? -1 : game.known_engineer[absolute];
  row[6] = board.x[cell];
  row[7] = board.y[cell];
  support[cell] = empty ? 0 : game.support[viewer][absolute];
}

__device__ void observe_event(const DeviceGame &game, const unsigned char *rotation, int viewer,
                              int count, int slot, int limit, short *history) {
  short *row = history + slot * 10;
  if (slot < limit - count) {
    for (int field = 0; field < 10; ++field)
      row[field] = -1;
    return;
  }
  const DeviceEvent &event = game.events[(game.ply - limit + slot) % history_capacity];
  row[0] = relative_seat(event.actor, viewer);
  row[1] = relative_cell(event.src, rotation);
  row[2] = relative_cell(event.dst, rotation);
  row[3] = event.outcome;
  int eliminated = 0;
  for (int seat = 0; seat < seats; ++seat) {
    const int rotated = relative_seat(seat, viewer);
    row[4 + rotated] = relative_cell(event.revealed_flags[seat], rotation);
    eliminated |= ((event.eliminated >> seat) & 1) << rotated;
  }
  row[8] = eliminated;
  row[9] = relative_team(event.winner, viewer);
}

// 观测按指定 viewer 旋转；合法动作始终按当前行动席旋转。
__global__ void read_positions(const DeviceGame *games, const DeviceBoard *topology, int limit,
                               int width, int requested_viewer, short *features, short *history,
                               int *global, int *support, int *legal, int *counts, int *errors) {
  using Scan = cub::BlockScan<int, threads>;
  __shared__ Scan::TempStorage scratch;

  const int index = blockIdx.x;
  const DeviceGame &game = games[index];
  const DeviceBoard &board = *topology;
  const int lane = threadIdx.x;
  const int acting = game.done ? game.first : game.turn;
  const int viewer = requested_viewer < 0 ? acting : requested_viewer;
  const int count = game.ply < limit ? game.ply : limit;
  const auto *rotation = board.rotation[(seats - viewer) % seats];

  if (lane < cells) {
    observe_cell(game, board, viewer, lane, features + index * cells * 8,
                 support + index * cells);
  }
  if (lane == 0) {
    int *state = global + index * 12;
    state[0] = 0;
    state[1] = relative_seat(game.turn, viewer);
    state[2] = game.ply;
    state[3] = game.quiet_plies;
    state[4] = game.done;
    state[5] = relative_team(game.winner, viewer);
    for (int seat = 0; seat < seats; ++seat) {
      state[6 + relative_seat(seat, viewer)] = game.alive[seat];
    }
    state[10] = count;
    state[11] = relative_seat(game.first, viewer);
  }
  if (lane < limit) {
    observe_event(game, rotation, viewer, count, lane, limit, history + index * limit * 10);
  }

  const auto *legal_rotation = board.rotation[(seats - acting) % seats];
  LegalTargets targets;
  if (!game.done && lane < cells) {
    targets =
      legal_targets(game, board, acting, board.rotation[acting][lane], true, legal_rotation);
  }

  int size = 0;
  for (int word = 0; word < LegalTargets::word_count; ++word) {
    size += __popc(targets.words[word]);
  }
  int offset, total;
  Scan(scratch).ExclusiveSum(size, offset, total);
  if (lane == 0) {
    counts[index] = total;
    if (total > width)
      atomicOr(errors, 1);
  }
  int *actions = legal + index * width;
  for (int i = total + lane; i < width; i += threads)
    actions[i] = -1;
  if (lane < cells) {
    for (int word = 0; word < LegalTargets::word_count; ++word) {
      for (unsigned bits = targets.words[word]; bits; bits &= bits - 1) {
        const int destination = 32 * word + __ffs(static_cast<int>(bits)) - 1;
        if (offset < width) actions[offset] = lane * cells + destination;
        ++offset;
      }
    }
  }
}

__global__ void step_positions(DeviceGame *games, const DeviceBoard *topology, const int *actions,
                               int count, int *errors) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  DeviceGame &game = games[index];
  const DeviceBoard &board = *topology;
  const int action = actions[index];
  if (game.done && action == -1)
    return;
  if (game.done || action < 0 || action >= cells * cells) {
    atomicOr(errors, 2);
    return;
  }
  const auto *rotation = board.rotation[game.turn];
  const int src = rotation[action / cells];
  const int dst = rotation[action % cells];
  if (!can_move_to(game, board, game.turn, src, dst)) {
    atomicOr(errors, 2);
    return;
  }
  apply_move(game, board, src, dst);
}

} // namespace

extern "C" std::size_t junqi_two_cuda_state_size() {
  return sizeof(DeviceGame);
}
extern "C" std::size_t junqi_two_cuda_board_size() {
  return sizeof(DeviceBoard);
}

extern "C" int junqi_two_cuda_initialize(DeviceGame *games, const DeviceBoard *topology,
                                     const unsigned char *layouts, const unsigned char *first,
                                     int count, cudaStream_t stream) {
  initialize<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, count);
  return cudaGetLastError();
}

extern "C" int junqi_two_cuda_reset_at(DeviceGame *games, const DeviceBoard *topology,
                                        const unsigned char *layouts, const unsigned char *first,
                                        const int *indices, int count, cudaStream_t stream) {
  reset_at<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, indices, count);
  return cudaGetLastError();
}

extern "C" int junqi_two_cuda_read(const DeviceGame *games, const DeviceBoard *topology, int count,
                               int limit, int width, int viewer, short *features, short *history,
                               int *global, int *support, int *legal, int *counts, int *errors,
                               cudaStream_t stream) {
  read_positions<<<count, threads, 0, stream>>>(games, topology, limit, width, viewer, features,
                                                history, global, support, legal, counts, errors);
  return cudaGetLastError();
}

extern "C" int junqi_two_cuda_step(DeviceGame *games, const DeviceBoard *topology, int count,
                               const int *actions, int *errors, cudaStream_t stream) {
  step_positions<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, actions, count, errors);
  return cudaGetLastError();
}
