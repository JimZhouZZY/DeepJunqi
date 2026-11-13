#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace junqi {

using Seat = std::uint8_t;
using Cell = std::uint8_t;

inline constexpr int kSeats = 4;
inline constexpr int kCells = 129;
inline constexpr Cell kNoCell = 255;

// Sectors are North, East, South, West. Rows run from front to rear.
[[nodiscard]] constexpr Cell sector_cell(int seat, int row, int col) {
    return static_cast<Cell>(seat * 30 + row * 5 + col);
}

[[nodiscard]] constexpr Cell center_cell(int row, int col) {
    return static_cast<Cell>(120 + row * 3 + col);
}

enum class Terrain : std::uint8_t { Station, Camp, Headquarters, Center };

struct Coordinates {
    int x;
    int y;

    bool operator==(const Coordinates&) const = default;
};

class Board {
public:
    [[nodiscard]] static const Board& get();

    std::array<Terrain, kCells> terrain{};
    std::array<Coordinates, kCells> coordinates{};
    std::array<std::vector<Cell>, kCells> road;
    std::array<std::vector<Cell>, kCells> rail;

    // Each ray starts at a neighbor and is ordered in traversal order.
    // Some rays share initial cells before branching at a corner arc.
    std::array<std::vector<std::vector<Cell>>, kCells> rays;

    [[nodiscard]] Cell rotate(Cell cell, int clockwise_quarter_turns) const;
    [[nodiscard]] std::span<const Cell, 25> deployment_cells(Seat seat) const;

private:
    Board();

    std::array<std::array<Cell, 25>, kSeats> deployment_{};
};

}  // namespace junqi
