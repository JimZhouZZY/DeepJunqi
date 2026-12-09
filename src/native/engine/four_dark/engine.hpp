#pragma once

#include "board.hpp"

#include <array>
#include <bitset>
#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace junqi {

inline constexpr Seat kNoSeat = 255;
inline constexpr std::size_t kLayoutSize = 25;
inline constexpr std::size_t kKindCount = 12;
// QQ 在连续第 71 手无碰撞走子后判和；跳过与投降不计数。
inline constexpr unsigned kQuietLimit = 71;
inline constexpr std::uint8_t kPassLimit = 5;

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
using CaptureCounts = std::array<std::uint8_t, kCells>;
using PassRemaining = std::array<std::uint8_t, kSeats>;
using SeatInventory = std::array<std::array<std::uint8_t, kKindCount>, kSeats>;
inline constexpr SeatInventory kFullInventory{kInventory, kInventory, kInventory, kInventory};

// 单一棋种或棋种对占满同席库存后，迭代收紧其余候选。
void constrain_inventory(PieceSupport &support, std::span<const Cell> cells,
                         const std::array<std::uint8_t, kKindCount> &remaining = kInventory);
using ActionId = std::int32_t;
inline constexpr ActionId kNoAction = -1;
inline constexpr ActionId kPassAction = kCells * kCells;
// 投降编号为 kResignAction + 席位。它不进入合法动作表，由可信驱动和棋谱重放提交。
inline constexpr ActionId kResignAction = kPassAction + 1;

constexpr bool is_resign_action(ActionId id) {
  return id >= kResignAction && id < kResignAction + ActionId{kSeats};
}

struct Move {
  Cell src{kNoCell};
  Cell dst{kNoCell};
  auto operator<=>(const Move &) const = default;
};

ActionId action_id(Move move);
ActionId resign_action(Seat seat);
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

enum class TerminalReason : std::uint8_t { None, TeamEliminated, NoCollisionLimit, Reported };
enum class EliminationReason : std::uint8_t {
  None,
  FlagCaptured,
  NoLegalMove,
  Unknown,
  Resigned,
  PassLimit
};
enum class ActionError : std::uint8_t {
  None,
  GameFinished,
  OutOfRange,
  SameSquare,
  EmptySource,
  NotYourTurn,
  ImmobilePiece,
  HeadquartersExit,
  AlliedDestination,
  CampProtected,
  Unreachable
};

// 稳定错误码供 C++ 异常、Python 查询和日志共用；不改变训练观测编码。
std::string_view reason_code(TerminalReason reason);
std::string_view reason_code(EliminationReason reason);
std::string_view reason_code(ActionError reason);

struct State {
  std::array<Piece, kCells> board{};
  std::array<bool, kSeats> alive{true, true, true, true};
  std::array<Cell, kSeats> revealed_flags{kNoCell, kNoCell, kNoCell, kNoCell};
  Seat turn{};
  unsigned quiet_plies{};
  unsigned ply{};
  bool done{};
  int winner{-1};
  TerminalReason terminal_reason{};
  std::array<EliminationReason, kSeats> elimination_reasons{};
  std::bitset<kCells> moved{};
  std::bitset<kCells> known_engineer{};
  CaptureCounts capture_counts{};
  PassRemaining pass_remaining{kPassLimit, kPassLimit, kPassLimit, kPassLimit};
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
  bool passed{};
  auto operator<=>(const Event &) const = default;
};

struct ReportedMoveOption {
  Outcome outcome;
  bool flag_captured;
  std::array<Cell, kSeats> flag_cells{kNoCell, kNoCell, kNoCell, kNoCell};
  auto operator<=>(const ReportedMoveOption &) const = default;
};

class Game {
public:
  explicit Game(const Layouts &layouts, Seat first = 0, bool immediate_no_move_elimination = true,
                int direction = 1, bool last_flag_draw = false, bool allow_pass = false);
  static Game random(std::uint64_t seed, Seat first = 0, int direction = 1,
                     bool allow_pass = false);
  static Game reported_game(const Layout &layout, Seat viewer, Seat first, int direction,
                            bool allow_pass = false);
  // Judge fixture for an arbitrary position. It has no prior event history.
  static Game from_position(const State &state, bool immediate_no_move_elimination = true,
                            bool last_flag_draw = false, bool allow_pass = false);

  [[nodiscard]] Seat turn() const { return state_.turn; }
  [[nodiscard]] bool done() const { return state_.done; }
  [[nodiscard]] int winner() const { return state_.winner; }
  [[nodiscard]] unsigned ply() const { return state_.ply; }
  [[nodiscard]] Seat first() const { return first_; }
  [[nodiscard]] bool immediate_no_move_elimination() const {
    return immediate_no_move_elimination_;
  }
  [[nodiscard]] bool last_flag_draw() const { return last_flag_draw_; }
  [[nodiscard]] bool allow_pass() const { return allow_pass_; }
  [[nodiscard]] const PassRemaining &pass_remaining() const { return state_.pass_remaining; }
  [[nodiscard]] int direction() const { return direction_; }
  [[nodiscard]] bool is_reported() const { return reported_viewer_ != kNoSeat; }
  [[nodiscard]] const State &state() const { return state_; }
  [[nodiscard]] const Layouts &layouts() const { return layouts_; }
  [[nodiscard]] const std::vector<Event> &history() const { return history_; }
  [[nodiscard]] const PieceSupport &piece_support(Seat viewer) const { return support_.at(viewer); }
  [[nodiscard]] const SeatInventory &remaining_inventory(Seat viewer) const {
    return remaining_.at(viewer);
  }

  [[nodiscard]] std::vector<ActionId> legal_actions() const;
  void legal_actions(std::vector<ActionId> &output) const;
  [[nodiscard]] bool is_legal(ActionId action) const;
  [[nodiscard]] ActionError check_action(ActionId action) const;
  void step(ActionId action);
  [[nodiscard]] std::vector<ActionId> reported_actions() const;
  // 可录入的战果和同时公开的亮旗。每一项均按正常录入流程校验。
  [[nodiscard]] std::vector<ReportedMoveOption> reported_move_options(ActionId action) const;
  // 需要退场候选时，使用落子结算后、下一席行棋信息产生前的盘面。
  void report_step(ActionId action, Outcome outcome, const std::array<Cell, kSeats> &flag_cells,
                   bool flag_captured, std::uint8_t no_move_eliminated,
                   std::optional<int> winner = std::nullopt,
                   std::vector<Seat> *no_move_seats = nullptr);
  void report_pass(std::uint8_t no_move_eliminated = 0, std::optional<int> winner = std::nullopt,
                   std::vector<Seat> *no_move_seats = nullptr);
  void report_resign(Seat seat, std::uint8_t no_move_eliminated = 0,
                     std::optional<int> winner = std::nullopt,
                     std::vector<Seat> *no_move_seats = nullptr);

private:
  Game() = default;
  friend class Batch;

  void place_layout(Seat seat);
  std::bitset<kCells> destinations(Cell source, bool use_engineer) const;
  void update_turn_support(Seat seat);
  std::bitset<kCells> reported_destinations(Cell source) const;
  void narrow_reported_turn();
  [[nodiscard]] std::vector<Seat> reported_can_have_no_move() const;
  [[nodiscard]] Game reported_after_step(ActionId action, Outcome outcome,
                                         const std::array<Cell, kSeats> &flag_cells,
                                         bool flag_captured, std::uint8_t no_move_eliminated,
                                         std::optional<int> winner,
                                         std::vector<Seat> *no_move_seats = nullptr) const;
  void validate_report(std::uint8_t no_move_eliminated, std::optional<int> winner) const;
  [[nodiscard]] bool can_pass() const;
  void settle_reported_event(bool played_turn, std::uint8_t no_move_eliminated,
                             std::optional<int> winner, std::vector<Seat> *no_move_seats);
  void update_piece_support(const Event &event, bool engineer_move, Seat defender);
  void propagate_support(Seat owner);
  void apply(ActionId action);
  void apply_move(Move move);
  void apply_pass();
  void apply_resign(Seat seat);
  void consume_pass(Event &event);
  void settle_pieces(const Event &event, Piece attacker, bool reveal_engineer);
  void eliminate(Seat seat, EliminationReason reason, Event &event);
  void eliminate_blocked_fighters(Seat attacker, Seat defender, Event &event);
  void eliminate_immobile_seats(Event &event);
  void settle_turn(Seat candidate, Event &event);
  [[nodiscard]] Seat next_seat(Seat seat) const;
  void advance(Seat candidate, Event &event);
  bool remember_legal_move(Seat seat);
  void finish(TerminalReason reason, int winner = -1);
  bool finish_if_eliminated();

  State state_;
  std::array<PieceSupport, kSeats> support_{};
  // 每个观察席只扣除自己已确定身份的阵亡棋子，未知阵亡不计入。
  std::array<SeatInventory, kSeats> remaining_ = [] {
    std::array<SeatInventory, kSeats> result;
    result.fill(kFullInventory);
    return result;
  }();
  Layouts layouts_{};
  Seat first_{};
  Seat reported_viewer_{kNoSeat};
  int direction_{1};
  bool immediate_no_move_elimination_{true};
  bool last_flag_draw_{false};
  bool allow_pass_{};
  std::array<Move, kSeats> move_witnesses_{};
  std::vector<Event> history_;
};

} // namespace junqi
