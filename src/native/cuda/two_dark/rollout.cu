#include "step.cuh"

#include "../rollout.cuh"

#include <cstddef>

namespace {

__device__ void initialize_game(DeviceGame &game, const DeviceBoard &board,
                                const unsigned char *layouts, int layout_index, int first) {
  // 首次启动前，主机已将整批对局的状态缓冲清零。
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
    game.trails[seat] = {};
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
  for (int owner = 0; owner < seats; ++owner)
    step_detail::propagate_support(game, owner);
  DeviceEvent opening{};
  advance_turn(game, board, game.first, opening);
  game.repetition_size = 0;
  if (!game.done && game.repetition_mode == RepetitionRule::threefold)
    step_detail::repetition_count(game, step_detail::state_key(game));
}

__global__ void initialize(DeviceGame *games, const DeviceBoard *topology,
                           const unsigned char *layouts, const unsigned char *first, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  games[index].repetition_mode = RepetitionRule::threefold;
  games[index].no_combat_limit = junqi::twodark::default_no_combat_limit;
  games[index].ply_limit = junqi::twodark::max_game_plies;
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

__global__ void configure_rules(DeviceGame *games, int count, int repetition_mode,
                                int no_combat_limit, int ply_limit) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count)
    return;
  games[index].repetition_mode = static_cast<RepetitionRule>(repetition_mode);
  games[index].no_combat_limit = no_combat_limit;
  games[index].ply_limit = ply_limit;
}

} // namespace

extern "C" int junqi_two_cuda_configure_rules(DeviceGame *games, int count, int repetition_mode,
                                               int no_combat_limit, int ply_limit,
                                               cudaStream_t stream) {
  if (!junqi::twodark::valid_draw_rules(repetition_mode, no_combat_limit, ply_limit))
    return cudaErrorInvalidValue;
  configure_rules<<<(count + 63) / 64, 64, 0, stream>>>(games, count, repetition_mode,
                                                        no_combat_limit, ply_limit);
  return cudaGetLastError();
}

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
                                   int limit, int width, int viewer, short *features,
                                   short *history, int *global, int *support, int *legal,
                                   int *counts, int *errors, cudaStream_t stream) {
  read_positions<<<count, threads, 0, stream>>>(games, topology, limit, width, viewer, features,
                                                history, global, support, legal, counts, errors);
  return cudaGetLastError();
}

extern "C" int junqi_two_cuda_step(DeviceGame *games, const DeviceBoard *topology, int count,
                                   const int *actions, int *errors, cudaStream_t stream) {
  step_positions<<<(count + 63) / 64, 64, 0, stream>>>(games, topology, actions, count, errors);
  return cudaGetLastError();
}
