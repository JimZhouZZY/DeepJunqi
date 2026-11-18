#include "junqi/observation.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace junqi {

namespace {

void check_public_cells(std::span<const std::int16_t, kCells * kCellFeatures> cells) {
  for (Cell cell = 0; cell < kCells; ++cell) {
    const auto row = cells.subspan(cell * kCellFeatures, kCellFeatures);
    if (row[1] < -1 || row[1] >= kSeats || row[2] < -1 || row[2] >= int(kKindCount) ||
        row[3] < -1 || row[3] >= int(kKindCount)) {
      throw std::invalid_argument("invalid public piece information");
    }
  }
}

} // namespace

// 从本席候选集建立边际概率，和具体策略、动作及棋子价值无关。
PublicProbabilities
position_probabilities(std::span<const std::int16_t, kCells * kCellFeatures> cells,
                       std::span<const std::uint16_t> support) {
  check_public_cells(cells);
  if (!support.empty() && support.size() != kCells) {
    throw std::invalid_argument("piece support must have one mask per cell");
  }
  constexpr auto all = std::uint16_t((1U << kKindCount) - 1);
  const auto bit = [](Kind kind) { return std::uint16_t(1U << static_cast<int>(kind)); };
  std::array<std::uint16_t, kCells> masks{};
  for (Cell cell = 0; cell < kCells; ++cell) {
    const auto row = cells.subspan(cell * kCellFeatures, kCellFeatures);
    if (row[1] < 0) {
      continue;
    }
    auto mask = support.empty() ? all : std::uint16_t(support[cell] & all);
    if (support.empty()) {
      // 旧观测仅能使用当前位置、公开移动与部署约束。
      const bool moved = row[4] == 1;
      if (row[0] != int(Terrain::Headquarters) || moved) {
        mask &= ~bit(Kind::Flag);
      }
      if (moved || cell >= 120 || (cell % 30) / 5 < 4) {
        mask &= ~bit(Kind::Mine);
      }
      if (!moved && (cell % 30) / 5 == 0) {
        mask &= ~bit(Kind::Bomb);
      }
      if (row[5] == 1) {
        mask = bit(Kind::Engineer);
      }
    }
    const int known = row[2] >= 0 ? row[2] : row[3];
    if (known >= 0) {
      mask = std::uint16_t(1U << known);
    }
    if (mask == 0) {
      throw std::invalid_argument("occupied piece has no possible identity");
    }
    masks[cell] = mask;
  }

  PublicProbabilities probabilities{};
  for (Seat seat = 0; seat < kSeats; ++seat) {
    std::vector<Cell> rows;
    for (Cell cell = 0; cell < kCells; ++cell) {
      if (cells[cell * kCellFeatures + 1] == seat) {
        rows.push_back(cell);
      }
    }
    // 确定身份用尽的棋种不能再出现在其余暗子中，尤其是已公开的军旗。
    for (std::size_t iteration = 0; iteration < rows.size(); ++iteration) {
      std::array<unsigned, kKindCount> used{};
      for (Cell cell : rows) {
        if (std::has_single_bit(masks[cell])) {
          ++used[std::countr_zero(masks[cell])];
        }
      }
      std::uint16_t available = all;
      for (std::size_t kind = 0; kind < kKindCount; ++kind) {
        if (used[kind] > kInventory[kind]) {
          throw std::invalid_argument("public identities exceed the seat inventory");
        }
        if (used[kind] == kInventory[kind]) {
          available &= ~std::uint16_t(1U << kind);
        }
      }
      bool changed = false;
      for (Cell cell : rows) {
        const auto restricted =
          std::has_single_bit(masks[cell]) ? masks[cell] : std::uint16_t(masks[cell] & available);
        if (restricted == 0) {
          throw std::invalid_argument("identity candidates contradict the seat inventory");
        }
        changed |= restricted != masks[cell];
        masks[cell] = restricted;
      }
      if (!changed) {
        break;
      }
    }
    for (Cell cell : rows) {
      double mass = 0.;
      for (std::size_t kind = 0; kind < kKindCount; ++kind) {
        probabilities[cell][kind] = masks[cell] & (1U << kind) ? kInventory[kind] : 0.;
        mass += probabilities[cell][kind];
      }
      for (double &probability : probabilities[cell]) {
        probability /= mass;
      }
    }
    // 阵亡暗子的身份未知，存活棋种使用库存上界；活跃席位保留一面军旗。
    for (unsigned iteration = 0; iteration < 256 && !rows.empty(); ++iteration) {
      KindDistribution totals{}, scale{};
      for (Cell cell : rows) {
        for (std::size_t kind = 0; kind < kKindCount; ++kind) {
          totals[kind] += probabilities[cell][kind];
        }
      }
      for (std::size_t kind = 0; kind < kKindCount; ++kind) {
        scale[kind] = std::min(1., kInventory[kind] / std::max(totals[kind], 1e-12));
      }
      constexpr auto flag = static_cast<std::size_t>(Kind::Flag);
      double flag_mass = 0.;
      for (Cell cell : rows) {
        for (std::size_t kind = 0; kind < kKindCount; ++kind) {
          probabilities[cell][kind] *= scale[kind];
        }
        flag_mass += probabilities[cell][flag];
      }
      totals.fill(0.);
      for (Cell cell : rows) {
        if (flag_mass > 0.) {
          probabilities[cell][flag] /= flag_mass;
        }
        const double mass =
          std::accumulate(probabilities[cell].begin(), probabilities[cell].end(), 0.);
        for (std::size_t kind = 0; kind < kKindCount; ++kind) {
          probabilities[cell][kind] /= mass;
          totals[kind] += probabilities[cell][kind];
        }
      }
      double excess = -1.;
      for (std::size_t kind = 0; kind < kKindCount; ++kind) {
        excess = std::max(excess, totals[kind] - kInventory[kind]);
      }
      if (excess < 1e-8 && (flag_mass == 0. || std::abs(totals[flag] - 1.) < 1e-8)) {
        break;
      }
    }
  }
  return probabilities;
}

// 只整理已允许披露的字段和静默历史，不读取裁判，不评价动作。
PublicPosition public_position(std::span<const std::int16_t, kCells * kCellFeatures> cells,
                               const PublicProbabilities &probabilities,
                               std::span<const std::int16_t> history) {
  check_public_cells(cells);
  if (history.size() % kEventFeatures != 0) {
    throw std::invalid_argument("history must contain complete public events");
  }
  PublicPosition position;
  position.tokens.fill(-1);
  position.probabilities = probabilities;
  position.history = history;
  for (Cell cell = 0; cell < kCells; ++cell) {
    const auto row = cells.subspan(cell * kCellFeatures, kCellFeatures);
    if (row[1] < 0) {
      continue;
    }
    double mass = 0.;
    for (double probability : probabilities[cell]) {
      if (!std::isfinite(probability) || probability < 0.) {
        throw std::invalid_argument("invalid public identity probability");
      }
      mass += probability;
    }
    if (std::abs(mass - 1.) > 1e-6 || (row[1] == 0 && row[2] < 0)) {
      throw std::invalid_argument("identity distribution must be normalized; own kinds required");
    }
    position.pieces[cell] = {static_cast<Seat>(row[1]),
                             row[2] < 0 ? Kind::Unknown : static_cast<Kind>(row[2])};
    position.tokens[cell] = cell;
  }
  auto previous = position.tokens;
  for (std::size_t end = history.size(); end >= kEventFeatures; end -= kEventFeatures) {
    const auto event = history.subspan(end - kEventFeatures, kEventFeatures);
    if (event[0] < 0 || event[3] != int(Outcome::Quiet) || event[8] != 0) {
      break;
    }
    const int src = event[1], dst = event[2];
    if (src < 0 || src >= kCells || dst < 0 || dst >= kCells || previous[dst] < 0 ||
        previous[src] >= 0) {
      break;
    }
    if (event[0] == 0) {
      position.own_positions.push_back(previous);
    }
    previous[src] = previous[dst];
    previous[dst] = -1;
  }
  return position;
}

PlayerView player_view(const Game &game, Seat viewer) {
  if (viewer >= kSeats) {
    throw std::invalid_argument("invalid observer seat");
  }

  const auto &state = game.state();
  const auto &support = game.piece_support(viewer);
  PlayerView result{{},        game.history(),    viewer,     state.turn,   game.first(),
                    state.ply, state.quiet_plies, state.done, state.winner, state.alive};
  for (Cell cell = 0; cell < kCells; ++cell) {
    const auto [owner, kind] = state.board[cell];
    if (owner == kNoSeat) {
      continue;
    }
    auto &visible = result.board[cell];
    visible.owner = owner;
    visible.has_moved = state.moved[cell];
    visible.known_engineer = state.known_engineer[cell];
    visible.piece_support = support[cell];
    if (owner == viewer) {
      visible.own_kind = static_cast<int>(kind);
    }
    if (state.revealed_flags[owner] == cell) {
      visible.public_kind = static_cast<int>(Kind::Flag);
    } else if (visible.known_engineer) {
      visible.public_kind = static_cast<int>(Kind::Engineer);
    }
  }
  return result;
}

// 只编码 PlayerView 允许披露的信息，再统一旋转格点、席位及队伍。
Observation observe(const PlayerView &view, std::size_t history_limit, bool canonical) {
  if (view.viewer >= kSeats || history_limit > kMaxHistory) {
    throw std::invalid_argument("invalid observer or history limit");
  }
  const auto &topology = Board::get();
  const int rotation = canonical ? -view.viewer : 0;
  auto seat = [rotation](int value) {
    return value >= 0 && value < kSeats ? (value + rotation + kSeats) % kSeats : -1;
  };
  auto cell = [&](Cell value) {
    return value < kCells ? static_cast<int>(topology.rotate(value, rotation)) : -1;
  };
  auto team = [rotation](int value) { return value < 0 ? -1 : (value + rotation + kSeats) % 2; };

  Observation result;
  for (Cell original = 0; original < kCells; ++original) {
    const int index = cell(original);
    const auto &visible = view.board[original];
    const auto coords = topology.coordinates[index];
    const std::array<std::int16_t, kCellFeatures> row{
      static_cast<std::int16_t>(topology.terrain[index]),
      static_cast<std::int16_t>(seat(visible.owner)),
      static_cast<std::int16_t>(visible.own_kind),
      static_cast<std::int16_t>(visible.public_kind),
      static_cast<std::int16_t>(visible.owner < 0 ? -1 : visible.has_moved),
      static_cast<std::int16_t>(visible.owner < 0 ? -1 : visible.known_engineer),
      static_cast<std::int16_t>(coords.x),
      static_cast<std::int16_t>(coords.y),
    };
    std::copy(row.begin(), row.end(), result.cells.begin() + index * kCellFeatures);
    result.piece_support[index] = visible.piece_support;
  }

  const auto count = std::min(history_limit, view.events.size());
  result.history.assign(history_limit * kEventFeatures, -1);
  auto output = result.history.begin() + (history_limit - count) * kEventFeatures;
  for (const auto &event : view.events.last(count)) {
    output[0] = static_cast<std::int16_t>(seat(event.actor));
    output[1] = static_cast<std::int16_t>(cell(event.move.src));
    output[2] = static_cast<std::int16_t>(cell(event.move.dst));
    output[3] = static_cast<std::int16_t>(event.outcome);
    unsigned eliminated = 0;
    for (Seat s = 0; s < kSeats; ++s) {
      const auto rotated = seat(s);
      output[4 + rotated] = static_cast<std::int16_t>(cell(event.revealed_flags[s]));
      eliminated |= ((event.eliminated >> s) & 1U) << rotated;
    }
    output[8] = static_cast<std::int16_t>(eliminated);
    output[9] = static_cast<std::int16_t>(team(event.winner));
    output += kEventFeatures;
  }

  result.global = {
    seat(view.viewer),
    seat(view.turn),
    static_cast<std::int32_t>(view.ply),
    static_cast<std::int32_t>(view.quiet_plies),
    view.done,
    team(view.winner),
    0,
    0,
    0,
    0,
    static_cast<std::int32_t>(count),
    seat(view.first),
  };
  for (Seat s = 0; s < kSeats; ++s) {
    result.global[6 + seat(s)] = view.alive[s];
  }
  return result;
}

Observation observe(const Game &game, Seat viewer, std::size_t history_limit, bool canonical) {
  return observe(player_view(game, viewer), history_limit, canonical);
}

} // namespace junqi
