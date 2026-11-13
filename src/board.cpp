#include "junqi/board.hpp"

#include <algorithm>
#include <array>
#include <iterator>

namespace junqi {
namespace {

constexpr int kSectorRows = 6;
constexpr int kSectorCols = 5;
constexpr int kCenterSide = 3;
constexpr int kRearRailRow = 4;

constexpr std::array<std::array<Terrain, kSectorCols>, kSectorRows> kSectorTerrain{{
    {Terrain::Station, Terrain::Station, Terrain::Station, Terrain::Station, Terrain::Station},
    {Terrain::Station, Terrain::Camp, Terrain::Station, Terrain::Camp, Terrain::Station},
    {Terrain::Station, Terrain::Station, Terrain::Camp, Terrain::Station, Terrain::Station},
    {Terrain::Station, Terrain::Camp, Terrain::Station, Terrain::Camp, Terrain::Station},
    {Terrain::Station, Terrain::Station, Terrain::Station, Terrain::Station, Terrain::Station},
    {Terrain::Station, Terrain::Headquarters, Terrain::Station, Terrain::Headquarters, Terrain::Station},
}};

constexpr Coordinates rotate_clockwise(Coordinates position) {
    return {16 - position.y, position.x};
}

void add_edge(std::array<std::vector<Cell>, kCells>& neighbors, Cell a, Cell b) {
    neighbors[a].push_back(b);
    neighbors[b].push_back(a);
}

void sort_unique(std::vector<Cell>& neighbors) {
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
}

}  // namespace

const Board& Board::get() {
    static const Board board;
    return board;
}

Cell Board::rotate(Cell cell, int clockwise_quarter_turns) const {
    if (cell >= kCells) {
        return kNoCell;
    }
    const int turns = (clockwise_quarter_turns % kSeats + kSeats) % kSeats;
    if (cell < center_cell(0, 0)) {
        const int seat = (cell / 30 + turns) % kSeats;
        return static_cast<Cell>(30 * seat + cell % 30);
    }

    int row = (cell - center_cell(0, 0)) / kCenterSide;
    int col = (cell - center_cell(0, 0)) % kCenterSide;
    for (int turn = 0; turn < turns; ++turn) {
        const int next_col = kCenterSide - 1 - row;
        row = col;
        col = next_col;
    }
    return center_cell(row, col);
}

std::span<const Cell, 25> Board::deployment_cells(Seat seat) const {
    return deployment_.at(seat);
}

Board::Board() {
    for (int row = 0; row < kSectorRows; ++row) {
        for (int col = 0; col < kSectorCols; ++col) {
            auto position = Coordinates{6 + col, 5 - row};
            for (int seat = 0; seat < kSeats; ++seat) {
                const auto cell = sector_cell(seat, row, col);
                coordinates[cell] = position;
                terrain[cell] = kSectorTerrain[row][col];
                position = rotate_clockwise(position);
            }
        }
    }
    for (int row = 0; row < kCenterSide; ++row) {
        for (int col = 0; col < kCenterSide; ++col) {
            const auto cell = center_cell(row, col);
            coordinates[cell] = {6 + 2 * col, 6 + 2 * row};
            terrain[cell] = Terrain::Center;
        }
    }

    for (int seat = 0; seat < kSeats; ++seat) {
        int placement_index = 0;
        for (int row = 0; row < kSectorRows; ++row) {
            for (int col = 0; col < kSectorCols; ++col) {
                const auto cell = sector_cell(seat, row, col);
                if (terrain[cell] != Terrain::Camp) {
                    deployment_[seat][placement_index++] = cell;
                }
                if (row + 1 < kSectorRows) {
                    add_edge(road, cell, sector_cell(seat, row + 1, col));
                }
                if (col + 1 < kSectorCols) {
                    add_edge(road, cell, sector_cell(seat, row, col + 1));
                }
                // Test each diagonal once, from its upper endpoint.
                if (row + 1 < kSectorRows) {
                    for (const int adjacent_col : {col - 1, col + 1}) {
                        if (adjacent_col >= 0 && adjacent_col < kSectorCols) {
                            const auto diagonal = sector_cell(seat, row + 1, adjacent_col);
                            if (terrain[cell] == Terrain::Camp || terrain[diagonal] == Terrain::Camp) {
                                add_edge(road, cell, diagonal);
                            }
                        }
                    }
                }
            }
        }
    }

    // Maximal paths enumerate the directions that an ordinary piece can follow
    // without making a turn. Their edge union is the engineer's railway graph.
    const auto add_line = [this](const std::vector<Cell>& line) {
        for (std::size_t index = 0; index < line.size(); ++index) {
            const auto cell = line[index];
            if (index > 0) {
                add_edge(rail, line[index - 1], cell);
                const auto source = std::make_reverse_iterator(line.begin() + index);
                rays[cell].emplace_back(source, line.rend());
            }
            if (index + 1 < line.size()) {
                rays[cell].emplace_back(line.begin() + index + 1, line.end());
            }
        }
    };

    for (int seat = 0; seat < kSeats; ++seat) {
        for (const int row : {0, kRearRailRow}) {
            std::vector<Cell> line;
            for (int col = 0; col < kSectorCols; ++col) {
                line.push_back(sector_cell(seat, row, col));
            }
            add_line(line);
        }

        // The right edge of each sector bends into the next sector's left edge.
        std::vector<Cell> arc;
        for (int row = kRearRailRow; row >= 0; --row) {
            arc.push_back(sector_cell(seat, row, kSectorCols - 1));
        }
        for (int row = 0; row <= kRearRailRow; ++row) {
            arc.push_back(sector_cell((seat + 1) % kSeats, row, 0));
        }
        add_line(arc);
    }

    // Generate the three North/South lines, then rotate them onto East/West.
    for (int col = 0; col < kCenterSide; ++col) {
        const int near_col = 2 * col;
        const int far_col = kSectorCols - 1 - near_col;
        const int depth = col == 1 ? 0 : kRearRailRow;
        std::vector<Cell> line;
        for (int row = depth; row >= 0; --row) {
            line.push_back(sector_cell(0, row, near_col));
        }
        for (int row = 0; row < kCenterSide; ++row) {
            line.push_back(center_cell(row, col));
        }
        for (int row = 0; row <= depth; ++row) {
            line.push_back(sector_cell(2, row, far_col));
        }
        add_line(line);
        for (auto& cell : line) {
            cell = rotate(cell, 1);
        }
        add_line(line);
    }

    for (int cell = 0; cell < kCells; ++cell) {
        sort_unique(rail[cell]);
        sort_unique(road[cell]);
        // A railway segment is represented only in the rail graph. Its first
        // step is already included in the corresponding ray for either piece type.
        std::erase_if(road[cell], [&](Cell adjacent) {
            return std::binary_search(rail[cell].begin(), rail[cell].end(), adjacent);
        });
    }
}

}  // namespace junqi
