#include "device.cuh"
#include "engine/two_dark/environment.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>

extern "C" int junqi_two_cuda_topology(DeviceBoard *);
extern "C" int junqi_two_cuda_initialize(DeviceGame *, const DeviceBoard *, const unsigned char *,
                                         const unsigned char *, int, cudaStream_t);
extern "C" int junqi_two_cuda_read(const DeviceGame *, const DeviceBoard *, int, int, int, int,
                                   short *, short *, int *, int *, int *, int *, int *,
                                   cudaStream_t);
extern "C" int junqi_two_cuda_step(DeviceGame *, const DeviceBoard *, int, const int *, int *,
                                   cudaStream_t);

namespace {

void check_cuda(int code) {
  if (code != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(code)));
}

template <class T> auto buffer(std::size_t size) {
  T *data;
  check_cuda(cudaMallocManaged(&data, size * sizeof(T)));
  return std::unique_ptr<T[], decltype(&cudaFree)>(data, cudaFree);
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

} // namespace

int main() {
  using namespace junqi::twodark;
  const auto board = buffer<DeviceBoard>(1);
  const auto gpu = buffer<DeviceGame>(1);
  const auto layout = buffer<unsigned char>(50);
  const auto first = buffer<unsigned char>(1);
  const auto features = buffer<short>(BOARD_SIZE * 8);
  const auto history = buffer<short>(32 * 10);
  const auto state = buffer<int>(12);
  const auto support = buffer<int>(BOARD_SIZE);
  const auto actions = buffer<int>(BOARD_SIZE * BOARD_SIZE);
  const auto count = buffer<int>(1);
  const auto errors = buffer<int>(1);
  const auto chosen = buffer<int>(1);
  require(junqi_two_cuda_topology(board.get()) == 0, "topology export failed");

  std::mt19937 rng(42);
  int steps = 0;
  for (int seed = 0; seed < 24; ++seed) {
    Environment cpu;
    cpu.seed(seed);
    const auto red = cpu.generate_red_setup();
    const auto black = cpu.generate_black_setup();
    cpu.reset(red, black);
    int slot = 0;
    for (const auto *setup : {&red, &black}) {
      for (int kind : *setup) {
        if (kind != EMPTY)
          layout[slot++] = piece_kind_index(static_cast<PieceType>(kind));
      }
    }
    require(slot == 50, "layout size mismatch");
    first[0] = 0;
    errors[0] = 0;
    check_cuda(
      junqi_two_cuda_initialize(gpu.get(), board.get(), layout.get(), first.get(), 1, nullptr));
    for (int ply = 0; ply <= 1000; ++ply) {
      const int viewer = cpu.get_current_player() == BLACK ? 1 : 0;
      check_cuda(junqi_two_cuda_read(gpu.get(), board.get(), 1, 32, BOARD_SIZE * BOARD_SIZE, viewer,
                                     features.get(), history.get(), state.get(), support.get(),
                                     actions.get(), count.get(), errors.get(), nullptr));
      check_cuda(cudaDeviceSynchronize());
      require(errors[0] == 0, "CUDA engine error");
      require(bool(state[4]) == cpu.is_game_over(), "CPU and CUDA disagree on game termination");
      if (cpu.is_game_over()) {
        const auto winner = cpu.get_winner();
        require(state[5] == (winner == NONE ? -1 : int((winner == BLACK) != viewer)),
                "CPU and CUDA disagree on winner");
        break;
      }

      const auto truth = cpu.get_perfect_state();
      const auto rotate = [viewer](int cell) { return viewer ? BOARD_SIZE - 1 - cell : cell; };
      for (int cell = 0; cell < BOARD_SIZE; ++cell) {
        require(features[cell * 8 + 6] == cell % BOARD_COLS &&
                  features[cell * 8 + 7] == cell / BOARD_COLS,
                "observation coordinates mismatch");
        const int kind = truth[rotate(cell)];
        if (kind != EMPTY) {
          const int bit = 1 << piece_kind_index(static_cast<PieceType>(std::abs(kind)));
          require((support[cell] & bit) != 0, "observation mask excludes the true identity");
        }
      }

      auto expected = cpu.get_legal_actions(cpu.get_current_player());
      for (int &action : expected) {
        action = rotate(action / BOARD_SIZE) * BOARD_SIZE + rotate(action % BOARD_SIZE);
      }
      std::sort(expected.begin(), expected.end());
      require(std::equal(expected.begin(), expected.end(), actions.get(), actions.get() + count[0]),
              "CPU and CUDA disagree on legal actions");
      require(count[0] > 0, "nonterminal position has no legal moves");
      chosen[0] = actions[rng() % count[0]];
      cpu.step(rotate(chosen[0] / BOARD_SIZE), rotate(chosen[0] % BOARD_SIZE));
      check_cuda(
        junqi_two_cuda_step(gpu.get(), board.get(), 1, chosen.get(), errors.get(), nullptr));
      ++steps;
    }
  }
  std::cout << "CPU/CUDA parity: 24 games, " << steps << " plies\n";
}
