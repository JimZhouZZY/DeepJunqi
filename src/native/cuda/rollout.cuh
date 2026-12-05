#pragma once

#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>

// 包含方先提供本玩法的设备状态和 apply_move，线程组织在编译时按格数展开。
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

template <class State> __device__ bool can_pass(const State &game) {
  if constexpr (seats == 4) {
    return game.allow_pass && !game.done && game.alive[game.turn] &&
           game.passes[game.turn] < State::pass_limit;
  }
  return false;
}

template <class State> __device__ bool try_pass(State &game, const DeviceBoard &board, int action) {
  if constexpr (seats == 4) {
    if (action == cells * cells && can_pass(game)) {
      apply_pass(game, board);
      return true;
    }
  }
  return false;
}

template <class State>
__device__ void observe_passes(const State &game, int viewer, int count, int lane, int limit,
                               signed char *history, unsigned char *remaining) {
  if constexpr (seats == 4) {
    if (remaining && lane == 0) {
      for (int seat = 0; seat < seats; ++seat) {
        remaining[relative_seat(seat, viewer)] = State::pass_limit - game.passes[seat];
      }
    }
    if (history) {
      for (int slot = lane; slot < history_capacity && slot < limit; slot += threads) {
        history[slot] = -1;
        if (slot >= limit - count) {
          const auto &event = game.events[(game.ply - limit + slot) % history_capacity];
          if (event.src == no_cell && event.dst == no_cell) {
            history[slot] = relative_seat(event.actor, viewer);
          }
        }
      }
    }
  }
}

template <class State>
__device__ void observe_cell(const State &game, const DeviceBoard &board, int viewer, int cell,
                             short *features, int *support, unsigned char *capture_counts) {
  const int absolute = board.rotation[viewer][cell];
  const int owner = game.owner[absolute];
  const bool empty = owner == no_cell;
  if constexpr (seats == 4) {
    if (capture_counts)
      capture_counts[cell] = game.capture_counts[absolute];
  }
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
  for (int seat = seats; seat < 4; ++seat)
    row[4 + seat] = -1;
  row[8] = eliminated;
  row[9] = relative_team(event.winner, viewer);
}

// 观测按指定 viewer 旋转；合法动作始终按当前行动席旋转。
__global__ void read_positions(const DeviceGame *games, const DeviceBoard *topology, int limit,
                               int width, int requested_viewer, short *features, short *history,
                               int *global, int *support, int *legal, int *counts, int *errors,
                               unsigned char *capture_counts = nullptr,
                               signed char *pass_history = nullptr,
                               unsigned char *pass_remaining = nullptr) {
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

  for (int cell = lane; cell < cells; cell += threads) {
    observe_cell(game, board, viewer, cell, features + index * cells * 8, support + index * cells,
                 capture_counts ? capture_counts + index * cells : nullptr);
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
    for (int seat = seats; seat < 4; ++seat)
      state[6 + seat] = 0;
    state[10] = count;
    state[11] = relative_seat(game.first, viewer);
  }
  // 长窗口由同一块线程分段读取，合法动作的扫描宽度保持不变。
  for (int slot = lane; slot < history_capacity && slot < limit; slot += threads) {
    observe_event(game, rotation, viewer, count, slot, limit, history + index * limit * 10);
  }
  observe_passes(game, viewer, count, lane, limit,
                 pass_history ? pass_history + index * limit : nullptr,
                 pass_remaining ? pass_remaining + index * seats : nullptr);

  const auto *legal_rotation = board.rotation[(seats - acting) % seats];
  // 每个线程负责连续的一组起点，扫描后按起点、落点递增写入合法动作。
  // 四暗的第 129 格与第 128 格同属最后一个线程，双人棋盘每线程至多一格。
  constexpr int groups = (cells + threads - 1) / threads;
  static_assert(cells <= threads + 1);
  const int sources = lane >= cells ? 0 : 1 + (lane == threads - 1 ? cells - threads : 0);
  LegalTargets targets[groups]{};
  int size = 0;
  for (int i = 0; i < sources && !game.done; ++i) {
    targets[i] =
      legal_targets(game, board, acting, board.rotation[acting][lane + i], true, legal_rotation);
    for (int word = 0; word < LegalTargets::word_count; ++word)
      size += __popc(targets[i].words[word]);
  }
  int offset, total;
  Scan(scratch).ExclusiveSum(size, offset, total);
  const int move_count = total;
  const bool pass = can_pass(game);
  total += pass;
  int *actions = legal + index * width;
  if (lane == 0) {
    counts[index] = total;
    if (total > width)
      atomicOr(errors, 1);
    if (pass && move_count < width)
      actions[move_count] = cells * cells;
  }
  for (int i = total + lane; i < width; i += threads)
    actions[i] = -1;
  for (int i = 0; i < sources; ++i) {
    for (int word = 0; word < LegalTargets::word_count; ++word) {
      for (unsigned bits = targets[i].words[word]; bits; bits &= bits - 1) {
        const int destination = 32 * word + __ffs(static_cast<int>(bits)) - 1;
        if (offset < width)
          actions[offset] = (lane + i) * cells + destination;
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
  if (try_pass(game, board, action))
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
  if (!apply_move(game, board, src, dst))
    atomicOr(errors, 4);
}

} // namespace
