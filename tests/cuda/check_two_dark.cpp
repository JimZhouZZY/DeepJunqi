#include "device.cuh"
#include "engine/two_dark/environment.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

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

void check_terminal_settlement(DeviceGame &gpu, const DeviceBoard &board, int &chosen,
                               int &errors) {
  using namespace junqi::twodark;
  const auto kind = [](int piece) {
    return piece == EMPTY ? kinds : piece_kind_index(static_cast<PieceType>(std::abs(piece)));
  };
  for (int scenario = 0; scenario < 3; ++scenario) {
    const bool flag_capture = scenario == 0;
    const bool quiet_finish = scenario == 2;
    const int source = flag_capture ? 53 : 25;
    const int target = flag_capture ? 58 : (quiet_finish ? 20 : 30);
    std::vector<int> position(BOARD_SIZE, EMPTY);
    position[1] = FLAG;
    position[58] = -FLAG;
    position[source] = flag_capture ? BOMB : FIELD_MARSHAL;
    position[quiet_finish ? 56 : 30] = -LIEUTENANT;
    if (flag_capture)
      position[56] = -LIEUTENANT;

    Environment cpu;
    cpu.load_board_state(position, RED);
    require(cpu.check_move(source, target).legal, "illegal terminal fixture");
    cpu.step(source, target);
    require(cpu.is_game_over() && cpu.get_winner() == RED, "CPU fixture should end in a red win");

    gpu = {};
    gpu.winner = -1;
    gpu.ply = scenario == 1 ? 999 : 0;
    gpu.quiet_plies = quiet_finish ? 199 : 0;
    for (int seat = 0; seat < seats; ++seat) {
      gpu.alive[seat] = 1;
      gpu.revealed_flags[seat] = no_cell;
      for (auto &inventory : gpu.remaining[seat])
        std::copy(INVENTORY.begin(), INVENTORY.end(), inventory);
    }
    for (int cell = 0; cell < cells; ++cell) {
      const int piece = position[cell];
      gpu.owner[cell] = piece == EMPTY ? no_cell : int(piece < 0);
      gpu.kind[cell] = kind(piece);
      for (int viewer = 0; viewer < seats; ++viewer) {
        gpu.support[viewer][cell] = piece == EMPTY ? 0 : 1u << gpu.kind[cell];
      }
    }
    if (flag_capture) {
      gpu.support[0][56] |= 1u << kind(FLAG);
      gpu.support[0][58] |= 1u << kind(LIEUTENANT);
    }

    const int expected_ply = gpu.ply + 1;
    const int expected_quiet = quiet_finish ? 200 : 0;
    chosen = Environment::get_action_index(source, target);
    errors = 0;
    check_cuda(junqi_two_cuda_step(&gpu, &board, 1, &chosen, &errors, nullptr));
    check_cuda(cudaDeviceSynchronize());
    require(errors == 0 && gpu.done && gpu.turn == no_cell && gpu.winner == 0,
            "GPU decisive result must precede the draw clocks");
    require(gpu.ply == expected_ply && gpu.quiet_plies == expected_quiet,
            "GPU terminal move must update both clocks exactly once");
    require(gpu.events[(gpu.ply - 1) % history_capacity].eliminated == (1u << 1),
            "GPU terminal event must mark the losing seat");
    if (flag_capture) {
      require(gpu.support[0][56] == (1u << kind(LIEUTENANT)),
              "the captured flag cannot remain a candidate elsewhere");
    }
    const auto settled = cpu.get_perfect_state();
    for (int cell = 0; cell < cells; ++cell) {
      const int piece = settled[cell];
      require(gpu.owner[cell] == (piece == EMPTY ? no_cell : int(piece < 0)) &&
                gpu.kind[cell] == kind(piece),
              "CPU and GPU disagree on the terminal board");
    }
  }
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
  check_terminal_settlement(*gpu.get(), *board.get(), *chosen.get(), *errors.get());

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
      require(state[2] == cpu.get_turn_count() && state[3] == cpu.get_no_capture_ply(),
              "CPU and CUDA disagree on game clocks");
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
