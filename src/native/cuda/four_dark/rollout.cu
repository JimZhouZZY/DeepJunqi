#include "step.cuh"

#include "../rollout.cuh"

#include <cstddef>

namespace {

__global__ void initialize(DeviceGame *games, const DeviceBoard *topology,
                           const unsigned char *layouts, const unsigned char *first, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  DeviceGame &game = games[index];
  const DeviceBoard &board = *topology;
  // 首次启动前，主机已将整批对局的状态缓冲清零。
  game.first = first[index];
  game.winner = -1;
  for (int cell = 0; cell < cells; ++cell) {
    game.owner[cell] = no_cell;
    game.kind[cell] = 12;
  }
  for (int seat = 0; seat < seats; ++seat) {
    game.alive[seat] = 1;
    game.revealed_flags[seat] = no_cell;
    for (int viewer = 0; viewer < seats; ++viewer)
      for (int kind = 0; kind < step_detail::unknown; ++kind)
        game.remaining[viewer][seat][kind] = step_detail::inventory_count(kind);
    for (int slot = 0; slot < 25; ++slot) {
      const int cell = board.deployment[seat][slot];
      const int kind = layouts[(index * seats + seat) * 25 + slot];
      game.owner[cell] = seat;
      game.kind[cell] = kind;
      const auto visible = placement_support(board, cell);
      for (int viewer = 0; viewer < seats; ++viewer) {
        game.support[viewer][cell] = viewer == seat ? step_kind_bit(kind) : visible;
      }
    }
  }
  for (int owner = 0; owner < seats; ++owner)
    step_detail::propagate_support(game, owner);
  DeviceEvent opening{};
  advance_turn(game, board, game.first, opening);
}

} // namespace

extern "C" std::size_t junqi_cuda_state_size() {
  return sizeof(DeviceGame);
}
extern "C" std::size_t junqi_cuda_board_size() {
  return sizeof(DeviceBoard);
}

extern "C" int junqi_cuda_initialize(DeviceGame *games, const DeviceBoard *topology,
                                     const unsigned char *layouts, const unsigned char *first,
                                     int count, cudaStream_t stream) {
  initialize<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, layouts, first, count);
  return cudaGetLastError();
}

extern "C" int junqi_cuda_read(const DeviceGame *games, const DeviceBoard *topology, int count,
                               int limit, int width, int viewer, short *features, short *history,
                               int *global, int *support, int *legal, int *counts, int *errors,
                               cudaStream_t stream) {
  read_positions<<<count, threads, 0, stream>>>(games, topology, limit, width, viewer, features,
                                                history, global, support, legal, counts, errors);
  return cudaGetLastError();
}

extern "C" int junqi_cuda_step(DeviceGame *games, const DeviceBoard *topology, int count,
                               const int *actions, int *errors, cudaStream_t stream) {
  step_positions<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, actions, count, errors);
  return cudaGetLastError();
}
