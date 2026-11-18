#pragma once

#include "junqi/board.hpp"

#include <array>
#include <bitset>
#include <compare>
#include <cstdint>
#include <span>
#include <vector>

namespace junqi {

inline constexpr Seat kNoSeat = 255;
inline constexpr std::size_t kLayoutSize = 25;
inline constexpr std::size_t kKindCount = 12;
inline constexpr unsigned kQuietLimit = 70;

enum class Kind : std::uint8_t {
  Engineer,
  Platoon,
  Company,
  Battalion,
  Regiment,
  Brigade,
  Division,
  Army,
  Marshal,
  Mine,
  Bomb,
  Flag,
  Unknown
};

inline constexpr std::array<std::uint8_t, kKindCount> kInventory{3, 3, 3, 2, 2, 2,
                                                                 2, 1, 1, 3, 2, 1};

using Layout = std::array<Kind, kLayoutSize>;
using Layouts = std::array<Layout, kSeats>;
using PieceSupport = std::array<std::uint16_t, kCells>;
using ActionId = std::int32_t;
inline constexpr ActionId kNoAction = -1;

struct Move {
  Cell src{kNoCell};
  Cell dst{kNoCell};
  auto operator<=>(const Move &) const = default;
};

ActionId action_id(Move move);
Move decode_action(ActionId id);
ActionId transform_action(ActionId id, int quarter_turns);

Layouts random_layouts(std::uint64_t seed);
std::uint16_t deployment_mask(Seat seat, std::span<const Kind> prefix);

struct Piece {
  Seat seat{kNoSeat};
  Kind kind{Kind::Unknown};
  auto operator<=>(const Piece &) const = default;
};

// 裁判与公开战术推演共用移动规则；mover 只描述当前假设的行棋子。
std::bitset<kCells> movement_destinations(std::span<const Piece, kCells> position, Cell source,
                                          Piece mover, bool use_engineer = true);

struct State {
  std::array<Piece, kCells> board{};
  std::array<bool, kSeats> alive{true, true, true, true};
  std::array<Cell, kSeats> revealed_flags{kNoCell, kNoCell, kNoCell, kNoCell};
  Seat turn{};
  unsigned quiet_plies{};
  unsigned ply{};
  bool done{};
  int winner{-1};
  std::bitset<kCells> moved{};
  std::bitset<kCells> known_engineer{};
  bool operator==(const State &) const = default;
};

enum class Outcome : std::uint8_t { Quiet, AttackerWins, DefenderWins, BothRemoved };

constexpr Outcome combat_outcome(Kind attacker, Kind defender) {
  if (attacker == Kind::Bomb || defender == Kind::Bomb) {
    return Outcome::BothRemoved;
  }
  if (defender == Kind::Flag || (defender == Kind::Mine && attacker == Kind::Engineer)) {
    return Outcome::AttackerWins;
  }
  if (attacker == defender) {
    return Outcome::BothRemoved;
  }
  return attacker > defender ? Outcome::AttackerWins : Outcome::DefenderWins;
}

// Events contain only information shared by all seats in ruleset four-dark-v1.
struct Event {
  Seat actor{};
  Move move{};
  Outcome outcome{};
  std::array<Cell, kSeats> revealed_flags{kNoCell, kNoCell, kNoCell, kNoCell};
  std::uint8_t eliminated{};
  int winner{-1};
  bool done{};
  auto operator<=>(const Event &) const = default;
};

class Game {
public:
  explicit Game(const Layouts &layouts, Seat first = 0);
  static Game random(std::uint64_t seed, Seat first = 0);
  // Judge fixture for an arbitrary position. It has no prior event history.
  static Game from_position(const State &state);

  [[nodiscard]] Seat turn() const { return state_.turn; }
  [[nodiscard]] bool done() const { return state_.done; }
  [[nodiscard]] int winner() const { return state_.winner; }
  [[nodiscard]] unsigned ply() const { return state_.ply; }
  [[nodiscard]] Seat first() const { return first_; }
  [[nodiscard]] const State &state() const { return state_; }
  [[nodiscard]] const Layouts &layouts() const { return layouts_; }
  [[nodiscard]] const std::vector<Event> &history() const { return history_; }
  [[nodiscard]] const PieceSupport &piece_support(Seat viewer) const { return support_.at(viewer); }

  [[nodiscard]] std::vector<ActionId> legal_actions() const;
  void legal_actions(std::vector<ActionId> &output) const;
  [[nodiscard]] bool is_legal(ActionId action) const;
  void step(ActionId action);

private:
  Game() = default;
  friend class Batch;

  std::bitset<kCells> destinations(Cell source, bool use_engineer) const;
  bool has_move(Seat seat) const;
  void update_piece_support(const Event &event, bool engineer_move);
  void apply(Move move);
  void eliminate(Seat seat, Event &event);
  void advance(Seat candidate, Event &event);
  bool finish_if_eliminated();

  State state_;
  std::array<PieceSupport, kSeats> support_{};
  Layouts layouts_{};
  Seat first_{};
  std::vector<Event> history_;
};

} // namespace junqi
