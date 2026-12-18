#include "batch.hpp"
#include "observation.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace py = pybind11;

namespace junqi {
namespace {

constexpr char kRuleset[] = "four-dark-v1";

bool exact_boolean(py::handle value, std::string_view field) {
  if (!PyBool_Check(value.ptr())) {
    throw py::type_error(std::string(field) + " must be a boolean");
  }
  return value.ptr() == Py_True;
}

template <typename T> T exact_integer(py::handle value) {
  if (PyBool_Check(value.ptr()) || !PyIndex_Check(value.ptr())) {
    throw py::type_error("expected an integer");
  }
  const auto integer = py::reinterpret_steal<py::object>(PyNumber_Index(value.ptr()));
  if (!integer) {
    throw py::error_already_set();
  }
  return integer.cast<T>();
}

template <typename T> std::vector<T> integer_vector(py::iterable values) {
  std::vector<T> output;
  for (auto value : values) {
    output.push_back(exact_integer<T>(value));
  }
  return output;
}

// Python owns all outputs, including arrays returned before the next step.
template <typename T> py::array_t<T> copy_vector(std::span<const T> values) {
  py::array_t<T> output(static_cast<py::ssize_t>(values.size()));
  if (!values.empty()) {
    std::copy(values.begin(), values.end(), output.mutable_data());
  }
  return output;
}

Seat observer(const Game &game) {
  return game.done() ? game.first() : game.turn();
}

int visible_seat(Seat seat) {
  return seat == kNoSeat ? -1 : static_cast<int>(seat);
}

int visible_cell(Cell cell) {
  return cell == kNoCell ? -1 : static_cast<int>(cell);
}

// 查询和 step 共用输入解码；连续且对齐的 int32 数组直接借用，不复制整批动作。
template <typename Function> auto with_actions(py::iterable input, Function &&function) {
  using ActionArray = py::array_t<ActionId, py::array::c_style>;
  if (py::isinstance<py::array>(input) && input.cast<py::array>().ndim() != 1) {
    throw std::invalid_argument("actions must be one-dimensional");
  }
  if (ActionArray::check_(input)) {
    const auto values = py::reinterpret_borrow<ActionArray>(input);
    if (reinterpret_cast<std::uintptr_t>(values.data()) % alignof(ActionId) == 0) {
      return function(std::span<const ActionId>(values.data(), values.size()));
    }
  }
  const auto values = integer_vector<ActionId>(input);
  return function(std::span<const ActionId>(values));
}

// 保留越界或同格动作交由引擎分类，避免 canonical 旋转抢先抛出通用错误。
ActionId rotate_input(ActionId action, int rotation) {
  if (is_resign_action(action)) {
    return transform_action(action, rotation);
  }
  if (action < 0 || action >= kCells * kCells) {
    return action;
  }
  const auto &board = Board::get();
  return board.rotate(static_cast<Cell>(action / kCells), rotation) * kCells +
         board.rotate(static_cast<Cell>(action % kCells), rotation);
}

py::dict action_check(ActionId action, ActionError error) {
  const bool in_range = action >= 0 && action < kCells * kCells;
  py::dict result;
  result["legal"] = error == ActionError::None;
  result["code"] = reason_code(error);
  result["action"] = action;
  result["src"] = in_range ? action / kCells : -1;
  result["dst"] = in_range ? action % kCells : -1;
  return result;
}

// 状态原因使用绝对席位顺序，和固定形状的网络观测分开提供。
py::dict game_status(const Game &game) {
  const auto &state = game.state();
  py::dict result;
  result["done"] = state.done;
  result["winner"] = state.winner;
  result["terminal_reason"] = reason_code(state.terminal_reason);
  py::list reasons;
  for (const auto reason : state.elimination_reasons) {
    reasons.append(py::str(reason_code(reason)));
  }
  result["elimination_reasons"] = std::move(reasons);
  return result;
}

void check_history_limit(std::size_t limit) {
  if (limit > kMaxHistory) {
    throw std::invalid_argument("history_limit exceeds MAX_HISTORY");
  }
}

void copy_remaining_inventory(const Game &game, Seat viewer, bool canonical, std::uint8_t *output) {
  const auto &inventory = game.remaining_inventory(viewer);
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const auto owner = canonical ? (seat + viewer) % kSeats : seat;
    output = std::copy(inventory[owner].begin(), inventory[owner].end(), output);
  }
}

py::dict encode_observation(const Game &game, Seat viewer, std::size_t limit, bool canonical) {
  const auto value = observe(game, viewer, limit, canonical);
  py::array_t<std::int16_t> cells(
    {static_cast<py::ssize_t>(kCells), static_cast<py::ssize_t>(kCellFeatures)});
  py::array_t<std::int16_t> history(
    {static_cast<py::ssize_t>(limit), static_cast<py::ssize_t>(kEventFeatures)});
  std::copy(value.cells.begin(), value.cells.end(), cells.mutable_data());
  if (limit > 0) {
    std::copy(value.history.begin(), value.history.end(), history.mutable_data());
  }
  py::array_t<std::uint8_t> inventory({py::ssize_t(kSeats), py::ssize_t(kKindCount)});
  copy_remaining_inventory(game, viewer, canonical, inventory.mutable_data());
  py::dict result;
  result["cells"] = std::move(cells);
  result["history"] = std::move(history);
  result["global"] = copy_vector<std::int32_t>(value.global);
  result["piece_support"] = copy_vector<std::uint16_t>(value.piece_support);
  result["capture_counts"] = copy_vector<std::uint8_t>(value.capture_counts);
  result["remaining_inventory"] = std::move(inventory);
  if (game.allow_pass()) {
    result["pass_history"] = copy_vector<std::int8_t>(value.pass_history);
    result["pass_remaining"] = copy_vector<std::uint8_t>(value.pass_remaining);
  }
  return result;
}

// 输出数组由 Python 独立持有，后续推进或重置不会覆盖已有观测。
py::dict observe_batch(const Batch &batch, std::size_t limit, bool canonical) {
  check_history_limit(limit);
  const auto size = static_cast<py::ssize_t>(batch.games().size());
  py::array_t<std::int16_t> cells(
    {size, static_cast<py::ssize_t>(kCells), static_cast<py::ssize_t>(kCellFeatures)});
  py::array_t<std::int16_t> history(
    {size, static_cast<py::ssize_t>(limit), static_cast<py::ssize_t>(kEventFeatures)});
  py::array_t<std::int32_t> global({size, static_cast<py::ssize_t>(kGlobalFeatures)});
  py::array_t<std::uint16_t> support({size, static_cast<py::ssize_t>(kCells)});
  py::array_t<std::uint8_t> capture_counts({size, static_cast<py::ssize_t>(kCells)});
  py::array_t<std::uint8_t> inventory({size, py::ssize_t(kSeats), py::ssize_t(kKindCount)});
  std::optional<py::array_t<std::int8_t>> pass_history;
  std::optional<py::array_t<std::uint8_t>> pass_remaining;
  if (batch.allow_pass()) {
    pass_history.emplace(py::array::ShapeContainer{size, py::ssize_t(limit)});
    pass_remaining.emplace(py::array::ShapeContainer{size, py::ssize_t(kSeats)});
  }
  for (py::ssize_t index = 0; index < size; ++index) {
    const auto &game = batch.games()[index];
    const auto viewer = observer(game);
    const auto value = observe(game, viewer, limit, canonical);
    std::copy(value.cells.begin(), value.cells.end(), cells.mutable_data(index));
    if (limit > 0) {
      std::copy(value.history.begin(), value.history.end(), history.mutable_data(index));
    }
    std::copy(value.global.begin(), value.global.end(), global.mutable_data(index));
    std::copy(value.piece_support.begin(), value.piece_support.end(), support.mutable_data(index));
    std::copy(value.capture_counts.begin(), value.capture_counts.end(),
              capture_counts.mutable_data(index));
    copy_remaining_inventory(game, viewer, canonical, inventory.mutable_data(index));
    if (pass_remaining) {
      std::copy(value.pass_remaining.begin(), value.pass_remaining.end(),
                pass_remaining->mutable_data(index));
      if (limit > 0) {
        std::copy(value.pass_history.begin(), value.pass_history.end(),
                  pass_history->mutable_data(index));
      }
    }
  }
  py::dict result;
  result["cells"] = std::move(cells);
  result["history"] = std::move(history);
  result["global"] = std::move(global);
  result["piece_support"] = std::move(support);
  result["capture_counts"] = std::move(capture_counts);
  result["remaining_inventory"] = std::move(inventory);
  if (pass_remaining) {
    result["pass_history"] = std::move(*pass_history);
    result["pass_remaining"] = std::move(*pass_remaining);
  }
  return result;
}

void rotate_actions(std::span<ActionId> actions, int quarter_turns) {
  if (actions.empty() || quarter_turns == 0) {
    return;
  }
  for (auto &action : actions) {
    action = transform_action(action, quarter_turns);
  }
  std::sort(actions.begin(), actions.end());
}

std::vector<ActionId> game_actions(const Game &game, bool canonical) {
  auto actions = game.legal_actions();
  if (canonical) {
    rotate_actions(actions, -observer(game));
  }
  return actions;
}

LegalBatch batch_actions(const Batch &batch, bool canonical) {
  auto actions = batch.legal_actions();
  if (canonical) {
    auto ids = std::span<ActionId>(actions.ids);
    for (std::size_t index = 0; index < batch.games().size(); ++index) {
      const auto begin = actions.offsets[index];
      const auto size = actions.offsets[index + 1] - begin;
      rotate_actions(ids.subspan(begin, size), -observer(batch.games()[index]));
    }
  }
  return actions;
}

py::array_t<bool> game_mask(const Game &game, bool canonical) {
  const auto width = kCells * kCells + game.allow_pass();
  py::array_t<bool> result(width);
  auto *values = result.mutable_data();
  std::fill_n(values, width, false);
  for (auto action : game_actions(game, canonical)) {
    values[action] = true;
  }
  return result;
}

py::array_t<bool> batch_mask(const Batch &batch, bool canonical) {
  const auto actions = batch_actions(batch, canonical);
  const auto size = static_cast<py::ssize_t>(batch.games().size());
  const auto width = static_cast<py::ssize_t>(kCells * kCells + batch.allow_pass());
  py::array_t<bool> result({size, width});
  for (py::ssize_t index = 0; index < size; ++index) {
    auto *values = result.mutable_data(index);
    std::fill_n(values, width, false);
    for (auto offset = actions.offsets[index]; offset < actions.offsets[index + 1]; ++offset) {
      values[actions.ids[offset]] = true;
    }
  }
  return result;
}

void step_batch(Batch &batch, std::span<const ActionId> actions, bool canonical) {
  if (!canonical) {
    batch.step(actions);
    return;
  }
  if (actions.size() != batch.games().size()) {
    throw std::invalid_argument("expected one action per environment");
  }
  std::vector<ActionId> absolute;
  absolute.reserve(actions.size());
  for (std::size_t index = 0; index < actions.size(); ++index) {
    absolute.push_back(rotate_input(actions[index], observer(batch.games()[index])));
  }
  batch.step(absolute);
}

Kind check_kind(int kind) {
  if (kind < 0 || kind >= static_cast<int>(kKindCount)) {
    throw std::invalid_argument("invalid piece kind ID");
  }
  return static_cast<Kind>(kind);
}

Layout parse_layout(py::sequence row) {
  if (row.size() != kLayoutSize) {
    throw std::invalid_argument("expected 25 pieces per layout");
  }
  Layout layout;
  for (std::size_t index = 0; index < layout.size(); ++index) {
    layout[index] = check_kind(exact_integer<int>(row[index]));
  }
  return layout;
}

Layouts parse_layouts(py::sequence values) {
  if (values.size() != kSeats) {
    throw std::invalid_argument("expected four layouts");
  }
  Layouts layouts;
  for (std::size_t seat = 0; seat < layouts.size(); ++seat) {
    layouts[seat] = parse_layout(values[seat].cast<py::sequence>());
  }
  return layouts;
}

std::array<Cell, kSeats> parse_flag_cells(py::sequence values) {
  if (values.size() != kSeats) {
    throw std::invalid_argument("expected one reported flag location per seat");
  }
  std::array<Cell, kSeats> flags;
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const int cell = exact_integer<int>(values[seat]);
    if (cell < -1 || cell >= kCells) {
      throw std::invalid_argument("invalid reported flag location");
    }
    flags[seat] = cell == -1 ? kNoCell : static_cast<Cell>(cell);
  }
  return flags;
}

template <typename Apply>
py::object apply_report(py::handle retired_value, py::handle winner_value,
                        py::handle include_no_move, Apply apply) {
  const int retired = exact_integer<int>(retired_value);
  if (retired < 0 || retired >= (1 << kSeats)) {
    throw std::invalid_argument("invalid reported retired-seat mask");
  }
  std::optional<int> winner;
  if (!winner_value.is_none()) {
    winner = exact_integer<int>(winner_value);
  }
  const bool include_candidates = exact_boolean(include_no_move, "include_no_move");
  std::vector<Seat> no_move_seats;
  apply(static_cast<std::uint8_t>(retired), winner, include_candidates ? &no_move_seats : nullptr);
  if (include_candidates) {
    return py::cast(std::move(no_move_seats));
  }
  return py::none();
}

py::array_t<std::uint8_t> encode_layouts(const Layouts &layouts) {
  py::array_t<std::uint8_t> result(
    {static_cast<py::ssize_t>(kSeats), static_cast<py::ssize_t>(kLayoutSize)});
  auto output = result.mutable_unchecked<2>();
  for (std::size_t seat = 0; seat < layouts.size(); ++seat) {
    for (std::size_t index = 0; index < layouts[seat].size(); ++index) {
      output(seat, index) = static_cast<std::uint8_t>(layouts[seat][index]);
    }
  }
  return result;
}

py::array_t<std::int16_t> encode_edges(const std::array<std::vector<Cell>, kCells> &graph) {
  std::vector<std::array<std::int16_t, 2>> edges;
  for (int src = 0; src < kCells; ++src) {
    for (const auto dst : graph[src]) {
      if (src < dst) {
        edges.push_back({static_cast<std::int16_t>(src), dst});
      }
    }
  }
  py::array_t<std::int16_t> result({static_cast<py::ssize_t>(edges.size()), py::ssize_t{2}});
  auto output = result.mutable_unchecked<2>();
  for (std::size_t index = 0; index < edges.size(); ++index) {
    output(index, 0) = edges[index][0];
    output(index, 1) = edges[index][1];
  }
  return result;
}

py::dict encode_board() {
  const auto &board = Board::get();
  py::array_t<std::int16_t> coordinates({py::ssize_t{kCells}, py::ssize_t{2}});
  py::array_t<std::int16_t> rotations({py::ssize_t{kSeats}, py::ssize_t{kCells}});
  py::array_t<std::uint8_t> deployment(
    {py::ssize_t{kSeats}, static_cast<py::ssize_t>(kLayoutSize)});
  py::array_t<std::uint8_t> terrain(kCells);
  auto xy = coordinates.mutable_unchecked<2>();
  auto rotate = rotations.mutable_unchecked<2>();
  auto placement = deployment.mutable_unchecked<2>();
  for (int cell = 0; cell < kCells; ++cell) {
    xy(cell, 0) = static_cast<std::int16_t>(board.coordinates[cell].x);
    xy(cell, 1) = static_cast<std::int16_t>(board.coordinates[cell].y);
    *terrain.mutable_data(cell) = static_cast<std::uint8_t>(board.terrain[cell]);
    for (int turn = 0; turn < kSeats; ++turn) {
      rotate(turn, cell) = board.rotate(static_cast<Cell>(cell), turn);
    }
  }
  for (Seat seat = 0; seat < kSeats; ++seat) {
    const auto cells = board.deployment_cells(seat);
    for (std::size_t index = 0; index < cells.size(); ++index) {
      placement(seat, index) = cells[index];
    }
  }
  py::dict result;
  result["coordinates"] = std::move(coordinates);
  result["terrain"] = std::move(terrain);
  result["rotations"] = std::move(rotations);
  result["deployment_cells"] = std::move(deployment);
  result["road_edges"] = encode_edges(board.road);
  result["rail_edges"] = encode_edges(board.rail);
  return result;
}

py::dict snapshot(const Game &game) {
  const auto &state = game.state();
  py::array_t<std::int16_t> board({py::ssize_t{kCells}, py::ssize_t{2}});
  auto contents = board.mutable_unchecked<2>();
  for (int cell = 0; cell < kCells; ++cell) {
    const auto piece = state.board[cell];
    contents(cell, 0) = visible_seat(piece.seat);
    contents(cell, 1) = piece.kind == Kind::Unknown ? -1 : static_cast<int>(piece.kind);
  }
  auto result = game_status(game);
  result["board"] = std::move(board);
  result["capture_counts"] = copy_vector<std::uint8_t>(state.capture_counts);
  result["alive"] = state.alive;
  std::array<int, kSeats> flags;
  std::transform(state.revealed_flags.begin(), state.revealed_flags.end(), flags.begin(),
                 visible_cell);
  result["revealed_flags"] = flags;
  result["moved"] = state.moved.to_string();
  result["known_engineer"] = state.known_engineer.to_string();
  result["turn"] = visible_seat(game.turn());
  result["first"] = game.first();
  result["ply"] = state.ply;
  result["quiet_plies"] = state.quiet_plies;
  if (game.allow_pass()) {
    result["pass_remaining"] = game.pass_remaining();
  }
  return result;
}

py::dict record(const Game &game) {
  if (game.is_reported()) {
    throw std::invalid_argument("external games require their public report log to replay");
  }
  std::vector<ActionId> actions;
  actions.reserve(game.history().size());
  for (const auto &event : game.history()) {
    // 走子之外只有跳过和投降，两者的起终点均为空。
    actions.push_back(event.move.src != kNoCell ? action_id(event.move)
                      : event.passed            ? kPassAction
                                                : resign_action(event.actor));
  }
  py::dict result;
  result["ruleset"] = kRuleset;
  result["immediate_no_move_elimination"] = game.immediate_no_move_elimination();
  result["last_flag_draw"] = game.last_flag_draw();
  result["layouts"] = encode_layouts(game.layouts());
  result["first"] = game.first();
  result["actions"] = copy_vector<ActionId>(actions);
  if (game.direction() != 1) {
    result["direction"] = game.direction();
  }
  if (game.allow_pass()) {
    result["allow_pass"] = true;
  }
  return result;
}

} // namespace
} // namespace junqi

PYBIND11_MODULE(junqi_four_dark, module) {
  using namespace junqi;
  module.doc() = "Four-dark Junqi engine and batched player interfaces";
  module.attr("RULESET") = kRuleset;
  module.attr("CELLS") = kCells;
  module.attr("SEATS") = kSeats;
  module.attr("KINDS") = kKindCount;
  module.attr("INVENTORY") = py::tuple(py::cast(kInventory));
  module.attr("LAYOUT_SIZE") = kLayoutSize;
  module.attr("MAX_HISTORY") = kMaxHistory;
  module.attr("NO_ACTION") = kNoAction;
  module.attr("PASS_ACTION") = kPassAction;
  module.attr("PASS_LIMIT") = kPassLimit;
  module.attr("QUIET_LIMIT") = kQuietLimit;
  module.attr("RESIGN_ACTION") = kResignAction;
  // 保留 junqi 下可序列化的 IntEnum，枚举值直接取自裁判。
  using namespace py::literals;
  const auto int_enum = py::module_::import("enum").attr("IntEnum");
  module.attr("Kind") =
    int_enum("Kind",
             py::dict("ENGINEER"_a = int(Kind::Engineer), "PLATOON"_a = int(Kind::Platoon),
                      "COMPANY"_a = int(Kind::Company), "BATTALION"_a = int(Kind::Battalion),
                      "REGIMENT"_a = int(Kind::Regiment), "BRIGADE"_a = int(Kind::Brigade),
                      "DIVISION"_a = int(Kind::Division), "ARMY"_a = int(Kind::Army),
                      "MARSHAL"_a = int(Kind::Marshal), "MINE"_a = int(Kind::Mine),
                      "BOMB"_a = int(Kind::Bomb), "FLAG"_a = int(Kind::Flag)),
             "module"_a = "junqi");
  module.attr("Terrain") = int_enum(
    "Terrain",
    py::dict("STATION"_a = int(Terrain::Station), "CAMP"_a = int(Terrain::Camp),
             "HEADQUARTERS"_a = int(Terrain::Headquarters), "CENTER"_a = int(Terrain::Center)),
    "module"_a = "junqi");
  module.attr("Outcome") = int_enum("Outcome",
                                    py::dict("QUIET"_a = int(Outcome::Quiet),
                                             "ATTACKER_WINS"_a = int(Outcome::AttackerWins),
                                             "DEFENDER_WINS"_a = int(Outcome::DefenderWins),
                                             "BOTH_REMOVED"_a = int(Outcome::BothRemoved)),
                                    "module"_a = "junqi");
  module.def("rail_paths", [] {
    const auto &rays = Board::get().rays;
    std::size_t width = 0, length = 0;
    for (const auto &paths : rays) {
      width = std::max(width, paths.size());
      for (const auto &path : paths) {
        length = std::max(length, path.size());
      }
    }
    py::array_t<std::int16_t> result(
      {py::ssize_t(kCells), static_cast<py::ssize_t>(width), static_cast<py::ssize_t>(length)});
    std::fill_n(result.mutable_data(), result.size(), kCells);
    for (std::size_t cell = 0; cell < kCells; ++cell) {
      for (std::size_t ray = 0; ray < rays[cell].size(); ++ray) {
        std::copy(rays[cell][ray].begin(), rays[cell][ray].end(), result.mutable_data(cell, ray));
      }
    }
    return result;
  });
  module.def(
    "position_info",
    [](py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> cells,
       py::object support, py::object events, py::object remaining_inventory) {
      if (cells.ndim() != 2 || cells.shape(0) != kCells || cells.shape(1) != kCellFeatures) {
        throw py::value_error("cells must have shape (CELLS, 8)");
      }
      py::array_t<std::uint16_t, py::array::c_style | py::array::forcecast> masks;
      std::span<const std::uint16_t> candidates;
      if (!support.is_none()) {
        masks = decltype(masks)::ensure(support);
        if (!masks || masks.ndim() != 1 || masks.shape(0) != kCells) {
          throw py::value_error("piece support must have shape (CELLS,)");
        }
        candidates = {masks.data(), static_cast<std::size_t>(masks.size())};
      }
      py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> history;
      std::span<const std::int16_t> previous;
      if (!events.is_none()) {
        history = decltype(history)::ensure(events);
        if (!history || history.ndim() != 2 || history.shape(1) != kEventFeatures) {
          throw py::value_error("history must have shape (N, 10)");
        }
        previous = {history.data(), static_cast<std::size_t>(history.size())};
      }
      auto remaining = kFullInventory;
      if (!remaining_inventory.is_none()) {
        using InventoryArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
        const auto inventory = InventoryArray::ensure(remaining_inventory);
        if (!inventory || inventory.ndim() != 2 || inventory.shape(0) != kSeats ||
            inventory.shape(1) != kKindCount) {
          throw py::value_error("remaining inventory must have shape (SEATS, KINDS)");
        }
        for (Seat seat = 0; seat < kSeats; ++seat) {
          for (std::size_t kind = 0; kind < kKindCount; ++kind) {
            const auto count = inventory.at(seat, kind);
            if (count < 0 || count > kInventory[kind]) {
              throw py::value_error("remaining inventory exceeds the initial counts");
            }
            remaining[seat][kind] = static_cast<std::uint8_t>(count);
          }
        }
      }
      PublicPosition position;
      {
        py::gil_scoped_release release;
        const std::span<const std::int16_t, kCells * kCellFeatures> view(cells.data(),
                                                                         kCells * kCellFeatures);
        position =
          public_position(view, position_probabilities(view, candidates, remaining), previous);
      }
      py::array_t<double> probabilities({kCells, int(kKindCount)});
      py::array_t<std::int16_t> owners(kCells), kinds(kCells);
      for (Cell cell = 0; cell < kCells; ++cell) {
        owners.mutable_at(cell) = visible_seat(position.pieces[cell].seat);
        kinds.mutable_at(cell) =
          position.pieces[cell].kind == Kind::Unknown ? -1 : int(position.pieces[cell].kind);
        std::copy(position.probabilities[cell].begin(), position.probabilities[cell].end(),
                  probabilities.mutable_data(cell));
      }
      py::array_t<int> repeats(
        {static_cast<py::ssize_t>(position.own_positions.size()), py::ssize_t(kCells)});
      for (std::size_t row = 0; row < position.own_positions.size(); ++row) {
        std::copy(position.own_positions[row].begin(), position.own_positions[row].end(),
                  repeats.mutable_data(row));
      }
      py::dict result;
      result["owners"] = std::move(owners);
      result["kinds"] = std::move(kinds);
      result["tokens"] = copy_vector<int>(position.tokens);
      result["probabilities"] = std::move(probabilities);
      result["own_positions"] = std::move(repeats);
      return result;
    },
    py::arg("cells"), py::arg("piece_support") = py::none(), py::arg("history") = py::none(),
    py::arg("remaining_inventory") = py::none());
  module.def(
    "position_moves",
    [](py::array_t<std::int16_t, py::array::c_style | py::array::forcecast> owners, Seat seat) {
      if (owners.ndim() != 1 || owners.shape(0) != kCells || seat >= kSeats) {
        throw py::value_error("expected cell owners and a valid moving seat");
      }
      std::array<Piece, kCells> position;
      for (Cell cell = 0; cell < kCells; ++cell) {
        const int owner = owners.at(cell);
        if (owner < -1 || owner >= kSeats) {
          throw py::value_error("invalid piece owner");
        }
        position[cell] = {owner < 0 ? kNoSeat : static_cast<Seat>(owner), Kind::Unknown};
      }
      py::array_t<bool> result({2, kCells, kCells});
      {
        py::gil_scoped_release release;
        for (int engineer = 0; engineer < 2; ++engineer) {
          for (Cell source = 0; source < kCells; ++source) {
            const auto targets = movement_destinations(
              position, source, {seat, engineer ? Kind::Engineer : Kind::Platoon});
            for (Cell target = 0; target < kCells; ++target) {
              result.mutable_data()[engineer * kCells * kCells + source * kCells + target] =
                targets[target];
            }
          }
        }
      }
      return result;
    },
    py::arg("owners"), py::arg("seat"));
  module.def("combat_outcomes", [] {
    py::array_t<std::int16_t> result({int(kKindCount), int(kKindCount)});
    for (std::size_t attacker = 0; attacker < kKindCount; ++attacker) {
      for (std::size_t defender = 0; defender < kKindCount; ++defender) {
        result.mutable_at(attacker, defender) =
          int(combat_outcome(static_cast<Kind>(attacker), static_cast<Kind>(defender)));
      }
    }
    return result;
  });
  module.def(
    "action_id",
    [](py::handle src, py::handle dst) {
      return action_id({exact_integer<Cell>(src), exact_integer<Cell>(dst)});
    },
    py::arg("src"), py::arg("dst"));
  module.def(
    "decode_action",
    [](py::handle action) {
      const auto id = exact_integer<ActionId>(action);
      const auto move = id == kPassAction || is_resign_action(id) ? Move{} : decode_action(id);
      return py::make_tuple(visible_cell(move.src), visible_cell(move.dst));
    },
    py::arg("action"));
  module.def(
    "transform_action",
    [](py::handle action, int quarter_turns) {
      return transform_action(exact_integer<ActionId>(action), quarter_turns);
    },
    py::arg("action"), py::arg("quarter_turns"));
  module.def("board", &encode_board);
  module.def("board_adjacency", [] {
    const auto &board = Board::get();
    py::array_t<bool> matrix({kCells, kCells});
    auto *data = matrix.mutable_data();
    std::fill_n(data, kCells * kCells, false);
    for (int cell = 0; cell < kCells; ++cell) {
      for (Cell neighbor : board.road[cell])
        data[cell * kCells + neighbor] = true;
      for (Cell neighbor : board.rail[cell])
        data[cell * kCells + neighbor] = true;
    }
    return matrix;
  });
  module.def(
    "deployment_mask",
    [](Seat seat, py::iterable prefix) {
      std::vector<Kind> kinds;
      for (auto value : prefix) {
        kinds.push_back(check_kind(exact_integer<int>(value)));
      }
      return deployment_mask(seat, kinds);
    },
    py::arg("seat"), py::arg("prefix"));

  py::class_<Game>(module, "Game")
    .def(py::init([](std::uint64_t seed, Seat first, py::handle allow_pass) {
           return Game::random(seed, first, 1, exact_boolean(allow_pass, "allow_pass"));
         }),
         py::arg("seed") = 0, py::arg("first") = 0, py::kw_only(), py::arg("allow_pass") = false)
    .def(
      "reset",
      [](Game &game, std::uint64_t seed, Seat first) {
        if (game.is_reported()) {
          throw std::invalid_argument("recreate an external game with the observer's layout");
        }
        game = Game::random(seed, first, game.direction(), game.allow_pass());
      },
      py::arg("seed"), py::arg("first") = 0)
    .def_property_readonly("turn", [](const Game &game) { return visible_seat(game.turn()); })
    .def_property_readonly("direction", &Game::direction)
    .def_property_readonly("allow_pass", &Game::allow_pass)
    .def_property_readonly("pass_remaining", &Game::pass_remaining)
    .def_property_readonly("done", &Game::done)
    .def_property_readonly("winner", &Game::winner)
    .def_property_readonly("ply", &Game::ply)
    .def("status", &game_status)
    .def(
      "check_action",
      [](const Game &game, py::handle input, bool canonical) {
        const auto action = exact_integer<ActionId>(input);
        const auto absolute = canonical ? rotate_input(action, observer(game)) : action;
        return action_check(action, game.check_action(absolute));
      },
      py::arg("action"), py::arg("canonical") = false)
    .def(
      "observe",
      [](const Game &game, std::size_t limit, bool canonical) {
        return encode_observation(game, observer(game), limit, canonical);
      },
      py::arg("history_limit") = 40, py::arg("canonical") = false)
    .def(
      "legal_actions",
      [](const Game &game, bool canonical) {
        return copy_vector<ActionId>(game_actions(game, canonical));
      },
      py::arg("canonical") = false)
    .def("legal_mask", &game_mask, py::arg("canonical") = false)
    .def(
      "step",
      [](Game &game, py::handle input, bool canonical) {
        const auto action = exact_integer<ActionId>(input);
        game.step(canonical ? rotate_input(action, observer(game)) : action);
      },
      py::arg("action"), py::arg("canonical") = false);

  py::class_<Batch>(module, "Batch")
    .def(py::init([](std::size_t size, std::uint64_t seed, py::handle allow_pass) {
           return Batch(size, seed, exact_boolean(allow_pass, "allow_pass"));
         }),
         py::arg("size"), py::arg("seed") = 0, py::kw_only(), py::arg("allow_pass") = false)
    .def("__len__", [](const Batch &batch) { return batch.games().size(); })
    .def_property_readonly("allow_pass", &Batch::allow_pass)
    .def("reset", py::overload_cast<std::uint64_t>(&Batch::reset), py::arg("seed"))
    .def("reset_at", &Batch::reset_at, py::arg("index"), py::arg("seed"), py::arg("first") = 0)
    .def("observe", &observe_batch, py::arg("history_limit") = 40, py::arg("canonical") = false)
    .def("status",
         [](const Batch &batch) {
           py::list result;
           for (const auto &game : batch.games()) {
             result.append(game_status(game));
           }
           return result;
         })
    .def(
      "check_actions",
      [](const Batch &batch, py::iterable input, bool canonical) {
        return with_actions(input, [&](std::span<const ActionId> actions) {
          if (actions.size() != batch.games().size()) {
            throw std::invalid_argument("expected one action per environment");
          }
          py::list result;
          for (std::size_t index = 0; index < actions.size(); ++index) {
            const auto action = actions[index];
            const auto absolute =
              canonical ? rotate_input(action, observer(batch.games()[index])) : action;
            auto check = action_check(action, batch.check_action(index, absolute));
            check["environment"] = index;
            result.append(std::move(check));
          }
          return result;
        });
      },
      py::arg("actions"), py::arg("canonical") = false)
    .def(
      "legal_actions",
      [](const Batch &batch, bool canonical) {
        const auto values = batch_actions(batch, canonical);
        return py::make_tuple(copy_vector<ActionId>(values.ids),
                              copy_vector<std::int64_t>(values.offsets));
      },
      py::arg("canonical") = false)
    .def("legal_mask", &batch_mask, py::arg("canonical") = false)
    .def(
      "step",
      [](Batch &batch, py::iterable actions, bool canonical) {
        with_actions(
          actions, [&](std::span<const ActionId> values) { step_batch(batch, values, canonical); });
      },
      py::arg("actions"), py::arg("canonical") = false);

  module.def("_observe_for", &encode_observation, py::arg("game"), py::arg("seat"),
             py::arg("history_limit") = 40, py::arg("canonical") = false);
  module.def(
    "_random_layouts", [](std::uint64_t seed) { return encode_layouts(random_layouts(seed)); },
    py::arg("seed"));
  module.def(
    "_game_from_layouts",
    [](py::sequence layouts, Seat first, py::handle immediate_no_move_elimination,
       py::handle direction, py::handle last_flag_draw, py::handle allow_pass) {
      return Game(parse_layouts(layouts), first,
                  exact_boolean(immediate_no_move_elimination, "immediate_no_move_elimination"),
                  exact_integer<int>(direction), exact_boolean(last_flag_draw, "last_flag_draw"),
                  exact_boolean(allow_pass, "allow_pass"));
    },
    py::arg("layouts"), py::arg("first") = 0, py::arg("immediate_no_move_elimination") = true,
    py::kw_only(), py::arg("direction") = 1, py::arg("last_flag_draw") = false,
    py::arg("allow_pass") = false);
  module.def(
    "_reported_game",
    [](py::sequence layout, Seat viewer, Seat first, py::handle direction, py::handle allow_pass) {
      return Game::reported_game(parse_layout(layout), viewer, first, exact_integer<int>(direction),
                                 exact_boolean(allow_pass, "allow_pass"));
    },
    py::arg("layout"), py::arg("viewer"), py::arg("first") = 0, py::arg("direction") = 1,
    py::kw_only(), py::arg("allow_pass") = false);
  module.def(
    "_reported_actions",
    [](const Game &game) { return copy_vector<ActionId>(game.reported_actions()); },
    py::arg("game"));
  module.def(
    "_reported_move_options",
    [](const Game &game, py::handle action) {
      py::list results;
      for (const auto &option : game.reported_move_options(exact_integer<ActionId>(action))) {
        py::list flags;
        for (const Cell cell : option.flag_cells) {
          flags.append(cell == kNoCell ? -1 : int(cell));
        }
        py::dict result;
        result["outcome"] = static_cast<int>(option.outcome);
        result["flag_captured"] = option.flag_captured;
        result["flag_cells"] = std::move(flags);
        results.append(std::move(result));
      }
      return results;
    },
    py::arg("game"), py::arg("action"));
  module.def(
    "_report_step",
    [](Game &game, py::handle action, py::handle outcome_value, py::sequence flag_cells,
       py::handle flag_captured, py::handle retired_value, py::handle winner_value,
       py::handle include_no_move) -> py::object {
      const int outcome = exact_integer<int>(outcome_value);
      if (outcome < 0 || outcome > static_cast<int>(Outcome::BothRemoved)) {
        throw std::invalid_argument("invalid reported outcome");
      }
      const auto captured = exact_boolean(flag_captured, "flag_captured");
      return apply_report(retired_value, winner_value, include_no_move,
                          [&](auto retired, auto winner, auto *immobile) {
                            game.report_step(
                              exact_integer<ActionId>(action), static_cast<Outcome>(outcome),
                              parse_flag_cells(flag_cells), captured, retired, winner, immobile);
                          });
    },
    py::arg("game"), py::arg("action"), py::arg("outcome"), py::arg("flag_cells"),
    py::arg("flag_captured"), py::arg("no_move_eliminated"), py::arg("winner") = py::none(),
    py::kw_only(), py::arg("include_no_move") = false);
  module.def(
    "_report_pass",
    [](Game &game, py::handle retired_value, py::handle winner_value, py::handle include_no_move) {
      return apply_report(retired_value, winner_value, include_no_move,
                          [&](auto retired, auto winner, auto *immobile) {
                            game.report_pass(retired, winner, immobile);
                          });
    },
    py::arg("game"), py::arg("no_move_eliminated") = 0, py::arg("winner") = py::none(),
    py::kw_only(), py::arg("include_no_move") = false);
  module.def(
    "_report_resign",
    [](Game &game, py::handle seat_value, py::handle retired_value, py::handle winner_value,
       py::handle include_no_move) {
      const int seat = exact_integer<int>(seat_value);
      if (seat < 0 || seat >= kSeats) {
        throw std::invalid_argument("invalid resigned seat");
      }
      return apply_report(retired_value, winner_value, include_no_move,
                          [&](auto retired, auto winner, auto *immobile) {
                            game.report_resign(static_cast<Seat>(seat), retired, winner, immobile);
                          });
    },
    py::arg("game"), py::arg("seat"), py::arg("no_move_eliminated") = 0,
    py::arg("winner") = py::none(), py::kw_only(), py::arg("include_no_move") = false);
  module.def(
    "_reset_layouts",
    [](Batch &batch, py::sequence layouts) {
      std::vector<Layouts> parsed;
      parsed.reserve(layouts.size());
      for (auto layout : layouts) {
        parsed.push_back(parse_layouts(layout.cast<py::sequence>()));
      }
      batch.reset(parsed);
    },
    py::arg("batch"), py::arg("layouts"));
  module.def(
    "_fork",
    [](const Batch &batch, py::iterable indices) {
      return batch.fork(integer_vector<std::size_t>(indices));
    },
    py::arg("batch"), py::arg("indices"));
  module.def(
    "_batch_from_games",
    [](py::iterable games) {
      std::vector<Game> copies;
      for (auto game : games) {
        copies.push_back(game.cast<const Game &>());
      }
      return Batch::from_games(copies);
    },
    py::arg("games"));
  module.def("_snapshot", &snapshot, py::arg("game"));
  module.def(
    "_snapshot_at",
    [](const Batch &batch, std::size_t index) { return snapshot(batch.games().at(index)); },
    py::arg("batch"), py::arg("index"));
  module.def("_record", &record, py::arg("game"));
  module.def(
    "_record_at",
    [](const Batch &batch, std::size_t index) { return record(batch.games().at(index)); },
    py::arg("batch"), py::arg("index"));
  module.def(
    "_replay",
    [](py::sequence layouts, Seat first, py::iterable actions, std::string_view ruleset,
       py::handle immediate_no_move_elimination, py::handle direction, py::handle last_flag_draw,
       py::handle allow_pass) {
      if (ruleset != kRuleset) {
        throw std::invalid_argument("unsupported replay ruleset");
      }
      Game game(parse_layouts(layouts), first,
                exact_boolean(immediate_no_move_elimination, "immediate_no_move_elimination"),
                exact_integer<int>(direction), exact_boolean(last_flag_draw, "last_flag_draw"),
                exact_boolean(allow_pass, "allow_pass"));
      for (auto action : actions) {
        game.step(exact_integer<ActionId>(action));
      }
      return game;
    },
    py::arg("layouts"), py::arg("first"), py::arg("actions"), py::arg("ruleset") = kRuleset,
    py::arg("immediate_no_move_elimination") = false, py::kw_only(), py::arg("direction") = 1,
    py::arg("last_flag_draw") = false, py::arg("allow_pass") = false);
}
