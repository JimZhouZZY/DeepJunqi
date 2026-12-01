#include "device.cuh"
#include "../two_dark/board.hpp"

#include <algorithm>
#include <array>

using junqi::twodark::Board;
using junqi::twodark::BOARD_COLS;
using junqi::twodark::BOARD_ROWS;
using junqi::twodark::BOARD_SIZE;

namespace {

template <std::size_t Capacity>
bool append(unsigned char (&storage)[Capacity], int &used, const std::vector<int> &values) {
  if (values.size() > Capacity - static_cast<std::size_t>(used)) return false;
  for (int value : values) storage[used++] = static_cast<unsigned char>(value);
  return true;
}

}  // namespace

extern "C" int junqi_two_cuda_topology(DeviceBoard *output) {
  if (!output) return 1;
  const Board board;
  DeviceBoard result{};
  int road_count = 0;
  int rail_count = 0;
  int ray_count = 0;
  int ray_cell_count = 0;
  for (int cell = 0; cell < BOARD_SIZE; ++cell) {
    result.terrain[cell] = static_cast<unsigned char>(board.get_terrain(cell));
    result.x[cell] = cell % BOARD_COLS;
    result.y[cell] = cell / BOARD_COLS;
    const int mirror = BOARD_SIZE - 1 - cell;
    result.rotation[0][cell] = static_cast<unsigned char>(cell);
    result.rotation[1][cell] = static_cast<unsigned char>(mirror);
    if (!append(result.road, road_count, board.get_neighbors(cell))) return 2;
    result.road_offsets[cell] = road_count - static_cast<int>(board.get_neighbors(cell).size());
    if (board.is_railway(cell)) {
      if (!append(result.rail, rail_count, board.get_railway_adjacency()[cell])) return 3;
    }
    result.rail_offsets[cell] = rail_count - static_cast<int>(
      board.is_railway(cell) ? board.get_railway_adjacency()[cell].size() : 0);
    if (!board.is_railway(cell)) {
      result.source_ray_offsets[cell + 1] = ray_count;
      continue;
    }

    int row = cell / BOARD_COLS;
    int col = cell % BOARD_COLS;
    constexpr int dr[] = {-1, 1, 0, 0};
    constexpr int dc[] = {0, 0, -1, 1};
    for (int direction = 0; direction < 4; ++direction) {
      std::vector<int> ray;
      int next_row = row + dr[direction];
      int next_col = col + dc[direction];
      int previous = cell;
      while (next_row >= 0 && next_row < BOARD_ROWS && next_col >= 0 && next_col < BOARD_COLS) {
        const int next = next_row * BOARD_COLS + next_col;
        if (!board.is_railway(next) || board.is_mountain_blocked(previous, next)) break;
        ray.push_back(next);
        previous = next;
        next_row += dr[direction];
        next_col += dc[direction];
      }
      if (!ray.empty()) {
        if (ray_count >= static_cast<int>(std::size(result.ray_offsets)) - 1) return 4;
        result.ray_offsets[ray_count++] = ray_cell_count;
        if (!append(result.ray_cells, ray_cell_count, ray)) return 5;
      }
    }
    result.source_ray_offsets[cell + 1] = ray_count;
  }
  result.road_offsets[BOARD_SIZE] = road_count;
  result.rail_offsets[BOARD_SIZE] = rail_count;
  result.source_ray_offsets[0] = 0;
  result.source_ray_offsets[BOARD_SIZE] = ray_count;
  result.ray_offsets[ray_count] = ray_cell_count;
  for (int seat = 0; seat < 2; ++seat) {
    int slot = 0;
    const int start = seat == 0 ? 0 : 6;
    for (int row = start; row < start + 6; ++row) {
      for (int col = 0; col < BOARD_COLS; ++col) {
        const int cell = row * BOARD_COLS + col;
        if (!board.is_camp(cell)) result.deployment[seat][slot++] = cell;
      }
    }
    if (slot != 25) return 6;
  }
  *output = result;
  return 0;
}
