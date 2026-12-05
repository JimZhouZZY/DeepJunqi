#pragma once

#include "engine.hpp"

namespace junqi {

inline constexpr std::size_t kCellFeatures = 8;
inline constexpr std::size_t kEventFeatures = 10;
inline constexpr std::size_t kGlobalFeatures = 12;
inline constexpr std::size_t kMaxHistory = 256;

// PlayerView contains the facts that may be exposed to the policy for one seat.
struct VisibleCell {
  int owner{-1};
  int own_kind{-1};
  int public_kind{-1};
  bool has_moved{};
  bool known_engineer{};
  std::uint16_t piece_support{};
  std::uint8_t capture_count{};
};

struct PlayerView {
  std::array<VisibleCell, kCells> board;
  std::span<const Event> events;
  Seat viewer;
  Seat turn;
  Seat first;
  unsigned ply;
  unsigned quiet_plies;
  bool done;
  int winner;
  std::array<bool, kSeats> alive;
  bool allow_pass{};
  PassRemaining pass_remaining{};
};

// The view borrows the event log. Use it before mutating or destroying the game.
PlayerView player_view(const Game &game, Seat viewer);

struct Observation {
  std::array<std::int16_t, kCells * kCellFeatures> cells;
  std::vector<std::int16_t> history;
  std::array<std::int32_t, kGlobalFeatures> global;
  PieceSupport piece_support;
  CaptureCounts capture_counts;
  std::vector<std::int8_t> pass_history;
  PassRemaining pass_remaining{};
  bool operator==(const Observation &) const = default;
};

using KindDistribution = std::array<double, kKindCount>;
using PublicProbabilities = std::array<KindDistribution, kCells>;

// 公开局面资料不含动作评分、棋子价值或策略权重，可供不同决策器共用。
struct PublicPosition {
  std::array<Piece, kCells> pieces{};
  std::array<int, kCells> tokens{};
  PublicProbabilities probabilities{};
  std::span<const std::int16_t> history;
  std::vector<std::array<int, kCells>> own_positions;
};

PublicProbabilities
position_probabilities(std::span<const std::int16_t, kCells * kCellFeatures> cells,
                       std::span<const std::uint16_t> support = {},
                       const SeatInventory &remaining = kFullInventory);
PublicPosition public_position(std::span<const std::int16_t, kCells * kCellFeatures> cells,
                               const PublicProbabilities &probabilities,
                               std::span<const std::int16_t> history);

Observation observe(const PlayerView &view, std::size_t history_limit = 40, bool canonical = false);
Observation observe(const Game &game, Seat viewer, std::size_t history_limit = 40,
                    bool canonical = false);

} // namespace junqi
