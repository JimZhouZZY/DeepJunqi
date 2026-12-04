#include "device.cuh"
#include "engine/four_dark/engine.hpp"

#include <algorithm>
#include <iterator>

namespace {

static_assert(cells == junqi::kCells && seats == junqi::kSeats);
static_assert(no_cell == junqi::kNoCell);
static_assert(layout_size == junqi::kLayoutSize && kind_count == junqi::kKindCount);
static_assert(DeviceGame::pass_limit == junqi::kPassLimit && cells * cells == junqi::kPassAction);

template <std::size_t Capacity>
bool append_cells(unsigned char (&storage)[Capacity], int &used,
                  const std::vector<junqi::Cell> &cells_to_append) {
  if (cells_to_append.size() > Capacity - used)
    return false;
  std::ranges::copy(cells_to_append, storage + used);
  used += static_cast<int>(cells_to_append.size());
  return true;
}

} // namespace

// 从 CPU 棋盘导出拓扑，使两种后端共用格点编号、铁路和旋转。
extern "C" int junqi_cuda_topology(DeviceBoard *output) {
  if (!output)
    return 1;
  DeviceBoard result{};
  const auto &source = junqi::Board::get();
  std::ranges::copy(junqi::kInventory, result.inventory);
  int road_count = 0;
  int rail_count = 0;
  int ray_count = 0;
  int ray_cell_count = 0;
  for (int cell = 0; cell < cells; ++cell) {
    result.terrain[cell] = static_cast<unsigned char>(source.terrain[cell]);
    result.x[cell] = static_cast<short>(source.coordinates[cell].x);
    result.y[cell] = static_cast<short>(source.coordinates[cell].y);
    for (int turn = 0; turn < seats; ++turn) {
      result.rotation[turn][cell] = source.rotate(static_cast<junqi::Cell>(cell), turn);
    }

    result.road_offsets[cell] = road_count;
    result.rail_offsets[cell] = rail_count;
    result.source_ray_offsets[cell] = ray_count;
    if (!append_cells(result.road, road_count, source.road[cell]) ||
        !append_cells(result.rail, rail_count, source.rail[cell])) {
      return 1;
    }
    for (const auto &ray : source.rays[cell]) {
      // Reserve the final offset even when the number of rays reaches capacity.
      if (static_cast<std::size_t>(ray_count + 1) == std::size(result.ray_offsets))
        return 1;
      result.ray_offsets[ray_count++] = ray_cell_count;
      if (!append_cells(result.ray_cells, ray_cell_count, ray))
        return 1;
    }
  }
  result.road_offsets[cells] = road_count;
  result.rail_offsets[cells] = rail_count;
  result.source_ray_offsets[cells] = ray_count;
  result.ray_offsets[ray_count] = ray_cell_count;
  for (int seat = 0; seat < seats; ++seat) {
    std::ranges::copy(source.deployment_cells(static_cast<junqi::Seat>(seat)),
                      result.deployment[seat]);
  }
  *output = result;
  return 0;
}
