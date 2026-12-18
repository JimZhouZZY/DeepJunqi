#include "step.cuh"

#include "../rollout.cuh"

#include <cstddef>

namespace {

__global__ void initialize(DeviceGame *games, const DeviceBoard *topology,
                           const unsigned char *layouts, const unsigned char *first,
                           const signed char *direction, int count, bool allow_pass) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  DeviceGame &game = games[index];
  const DeviceBoard &board = *topology;
  // The host zero-initializes the state allocation before the first launch.
  game.first = first[index];
  // 开局要先定方向，下面的 settle_turn 已经按它找下一席。
  game.direction = direction ? direction[index] : 1;
  game.winner = -1;
  game.allow_pass = allow_pass;
  for (int cell = 0; cell < cells; ++cell) {
    game.owner[cell] = no_cell;
    game.kind[cell] = 12;
    game.capture_counts[cell] = 0;
  }
  for (int seat = 0; seat < seats; ++seat) {
    game.alive[seat] = 1;
    game.passes[seat] = 0;
    game.revealed_flags[seat] = no_cell;
    game.movable_witness[seat] = no_cell;
    for (int viewer = 0; viewer < seats; ++viewer) {
      for (int kind = 0; kind < kind_count; ++kind) {
        game.remaining[viewer][seat][kind] = board.inventory[kind];
      }
    }
    for (int slot = 0; slot < layout_size; ++slot) {
      const int cell = board.deployment[seat][slot];
      const int kind = layouts[(index * seats + seat) * layout_size + slot];
      game.owner[cell] = seat;
      game.kind[cell] = kind;
      const auto visible = placement_support(board, cell);
      for (int viewer = 0; viewer < seats; ++viewer) {
        game.support[viewer][cell] = viewer == seat ? step_kind_bit(kind) : visible;
      }
    }
  }
  DeviceEvent opening{};
  settle_turn(game, board, game.first, opening);
}

} // namespace

extern "C" std::size_t junqi_cuda_state_size() {
  return sizeof(DeviceGame);
}
extern "C" std::size_t junqi_cuda_board_size() {
  return sizeof(DeviceBoard);
}
extern "C" int junqi_cuda_history_capacity() {
  return history_capacity;
}

extern "C" int junqi_cuda_initialize(DeviceGame *games, const DeviceBoard *topology,
                                     const unsigned char *layouts, const unsigned char *first,
                                     int count, cudaStream_t stream) {
  initialize<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, nullptr, count,
                                                   false);
  return cudaGetLastError();
}

extern "C" int junqi_cuda_initialize_with_pass(DeviceGame *games, const DeviceBoard *topology,
                                               const unsigned char *layouts,
                                               const unsigned char *first, int count,
                                               cudaStream_t stream) {
  initialize<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, nullptr, count,
                                                   true);
  return cudaGetLastError();
}

// 逐局指定轮转方向的入口；旧的两个入口等价于这里传全 +1。
extern "C" int junqi_cuda_initialize_directed(DeviceGame *games, const DeviceBoard *topology,
                                              const unsigned char *layouts,
                                              const unsigned char *first,
                                              const signed char *direction, int count,
                                              int allow_pass, cudaStream_t stream) {
  initialize<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, direction, count,
                                                   allow_pass != 0);
  return cudaGetLastError();
}

extern "C" int junqi_cuda_read_with_pass(const DeviceGame *games, const DeviceBoard *topology,
                                         int count, int limit, int width, int viewer,
                                         short *features, short *history, int *global, int *support,
                                         int *legal, int *counts, int *errors, cudaStream_t stream,
                                         unsigned char *capture_counts, signed char *pass_history,
                                         unsigned char *pass_remaining) {
  if (limit < 0 || limit > history_capacity) {
    return cudaErrorInvalidValue;
  }
  read_positions<<<count, threads, 0, stream>>>(games, topology, limit, width, viewer, features,
                                                history, global, support, legal, counts, errors,
                                                capture_counts, pass_history, pass_remaining);
  return cudaGetLastError();
}

extern "C" int junqi_cuda_read_with_capture_counts(
  const DeviceGame *games, const DeviceBoard *topology, int count, int limit, int width, int viewer,
  short *features, short *history, int *global, int *support, int *legal, int *counts, int *errors,
  cudaStream_t stream, unsigned char *capture_counts) {
  return junqi_cuda_read_with_pass(games, topology, count, limit, width, viewer, features, history,
                                   global, support, legal, counts, errors, stream, capture_counts,
                                   nullptr, nullptr);
}

extern "C" int junqi_cuda_read(const DeviceGame *games, const DeviceBoard *topology, int count,
                               int limit, int width, int viewer, short *features, short *history,
                               int *global, int *support, int *legal, int *counts, int *errors,
                               cudaStream_t stream) {
  return junqi_cuda_read_with_capture_counts(games, topology, count, limit, width, viewer, features,
                                             history, global, support, legal, counts, errors,
                                             stream, nullptr);
}

extern "C" int junqi_cuda_step(DeviceGame *games, const DeviceBoard *topology, int count,
                               const int *actions, int *errors, cudaStream_t stream) {
  step_positions<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, actions, count, errors);
  return cudaGetLastError();
}
