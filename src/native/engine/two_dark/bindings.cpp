#include "environment.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using junqi::twodark::BOARD_SIZE;
using junqi::twodark::Environment;

namespace {

py::dict piece_info(const junqi::twodark::PieceInfo &value) {
  py::dict result;
  result["type"] = value.type;
  result["owner"] = value.owner;
  return result;
}

py::dict move_record(const junqi::twodark::MoveRecord &value) {
  py::dict result;
  result["from"] = value.from_pos;
  result["to"] = value.to_pos;
  result["player"] = value.player_id;
  result["result"] = value.result;
  return result;
}

py::dict legality(const junqi::twodark::LegalityResult &value) {
  py::dict result;
  result["legal"] = value.legal;
  result["code"] = value.code;
  result["message_key"] = value.message_key;
  result["blocking_square"] = value.blocking_square;
  result["path"] = value.path;
  return result;
}

} // namespace

PYBIND11_MODULE(junqi_two_dark, module) {
  using namespace junqi::twodark;
  module.doc() = "Two-player dark Junqi rule engine";
  module.attr("RULESET") = "two-dark-v1";
  module.attr("CELLS") = BOARD_SIZE;
  module.attr("ACTION_SPACE_SIZE") = Environment::kActionSpaceSize;
  module.attr("FEATURE_CHANNELS") = Environment::kFeatureChannels;
  module.attr("RED") = static_cast<int>(RED);
  module.attr("BLACK") = static_cast<int>(BLACK);
  module.attr("UNKNOWN") = static_cast<int>(UNKNOWN);
  module.attr("PIECE_KINDS") = PIECE_KIND_COUNT;
  module.attr("MAX_PLY") = max_game_plies;
  module.attr("NO_CAPTURE_LIMIT") = default_no_combat_limit;
  module.attr("REPETITION_LIMIT") = threefold_limit;
  module.attr("REPETITION_THREEFOLD") = static_cast<int>(RepetitionRule::threefold);
  module.attr("REPETITION_TWO_SQUARE") = static_cast<int>(RepetitionRule::two_square);
  module.attr("REPETITION_OFF") = static_cast<int>(RepetitionRule::off);

  // Python 布阵、策略和界面直接读取裁判的编号、地形与战果。
  const Board board;
  std::vector<int> terrain, piece_types;
  std::vector<std::vector<int>> combat;
  for (int cell = 0; cell < BOARD_SIZE; ++cell)
    terrain.push_back(board.get_terrain(cell));
  for (int a = 0; a < PIECE_KIND_COUNT; ++a) {
    const auto attacker = piece_type_from_kind(a);
    piece_types.push_back(attacker);
    auto &row = combat.emplace_back();
    for (int b = 0; b < PIECE_KIND_COUNT; ++b) {
      const auto result = CombatResolver::execute_combat(attacker, piece_type_from_kind(b));
      row.push_back(result == LOSS ? -1 : result == DRAW ? 0 : 1);
    }
  }
  // 黑方按绝对格号部署；网络按红方格序生成阵型。逐格对应，保留左右列。
  const auto red_cells = board.deployment_cells(RED);
  std::vector<int> black_slots;
  for (int cell : board.deployment_cells(BLACK)) {
    const int home_cell = pos_to_index(setup_home_row(cell, BLACK), cell % BOARD_COLS);
    const auto slot = std::lower_bound(red_cells.begin(), red_cells.end(), home_cell);
    if (slot == red_cells.end() || *slot != home_cell)
      throw std::logic_error("black deployment cell has no matching red slot");
    black_slots.push_back(static_cast<int>(slot - red_cells.begin()));
  }
  module.attr("DEPLOYMENT_CELLS") = py::tuple(py::cast(red_cells));
  module.attr("BLACK_SETUP_SLOTS") = py::tuple(py::cast(black_slots));
  module.attr("TERRAIN") = py::tuple(py::cast(terrain));
  module.attr("PIECE_TYPES") = py::tuple(py::cast(piece_types));
  module.attr("INVENTORY") = py::tuple(py::cast(INVENTORY));
  module.attr("COMBAT_TABLE") = py::cast(combat);
  module.def("deployment_masks", [](const std::vector<std::vector<int>> &prefixes, int slot) {
    static const Board topology;
    static const SetupValidator validator(topology);
    py::array_t<std::uint16_t> masks(prefixes.size());
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
      if (static_cast<int>(prefixes[i].size()) != slot)
        throw py::value_error("invalid prefix length");
      masks.mutable_data()[i] = validator.deployment_mask(prefixes[i]);
    }
    return masks;
  });

  py::class_<Environment>(module, "Environment")
    .def(py::init<>())
    .def("seed", &Environment::seed, py::arg("value"))
    .def("reset", &Environment::reset, py::arg("red_setup"), py::arg("black_setup"))
    .def("reset_random", &Environment::reset_random)
    .def("configure_rules", &Environment::configure_rules, py::arg("repetition_mode"),
         py::arg("no_combat_limit") = default_no_combat_limit, py::arg("ply_limit") = max_game_plies)
    .def(
      "step",
      [](Environment &self, int from, int to) { return static_cast<int>(self.step(from, to)); },
      py::arg("from_pos"), py::arg("to_pos"))
    .def("perfect_state", &Environment::get_perfect_state)
    .def("observation", &Environment::get_observation, py::arg("player"))
    .def("piece_support", &Environment::get_piece_support, py::arg("player"))
    .def(
      "legal_action_mask",
      [](Environment &self, int player) {
        const auto mask = self.get_legal_action_mask(player);
        py::array_t<bool> result(mask.size());
        auto *output = result.mutable_data();
        std::copy(mask.begin(), mask.end(), output);
        return result;
      },
      py::arg("player"))
    .def("legal_actions", &Environment::get_legal_actions, py::arg("player"))
    .def(
      "check_move",
      [](const Environment &self, int from, int to) { return legality(self.check_move(from, to)); },
      py::arg("from_pos"), py::arg("to_pos"))
    .def(
      "feature_planes",
      [](Environment &self, int player) {
        const auto values = self.get_feature_planes(player);
        py::array_t<float> result({Environment::kFeatureChannels, BOARD_SIZE});
        std::copy(values.begin(), values.end(), result.mutable_data());
        return result;
      },
      py::arg("player"))
    .def("material_score", &Environment::get_material_score, py::arg("player"))
    .def("is_field_marshal_dead", &Environment::is_field_marshal_dead, py::arg("player"))
    .def_property_readonly("turn_count", &Environment::get_turn_count)
    .def_property_readonly("current_player", &Environment::get_current_player)
    .def_property_readonly("game_over", &Environment::is_game_over)
    .def_property_readonly("winner", &Environment::get_winner)
    .def_property_readonly("terminal_reason", &Environment::get_terminal_reason)
    .def_property_readonly("no_capture_ply", &Environment::get_no_capture_ply)
    .def_property_readonly("position_key", &Environment::get_position_key)
    .def_property_readonly("state_key", &Environment::get_state_key)
    .def("current_repetition_count", &Environment::get_current_repetition_count)
    .def("successor_repetition_context", &Environment::get_successor_repetition_context,
         py::arg("from_pos"), py::arg("to_pos"))
    .def(
      "get_piece",
      [](const Environment &self, int pos) { return piece_info(self.get_piece_at(pos)); },
      py::arg("position"))
    .def("player_pieces", &Environment::get_player_pieces, py::arg("player"))
    .def("piece_count", &Environment::get_piece_count, py::arg("player"), py::arg("piece_type"))
    .def("can_move", &Environment::can_move, py::arg("from_pos"), py::arg("to_pos"))
    .def("possible_moves", &Environment::get_possible_moves, py::arg("from_pos"))
    .def("movable_pieces", &Environment::get_movable_pieces, py::arg("player"))
    .def("render", &Environment::render)
    .def("last_move", [](const Environment &self) { return move_record(self.get_last_move()); })
    .def("history",
         [](const Environment &self) {
           py::list result;
           for (const auto &move : self.get_game_history())
             result.append(move_record(move));
           return result;
         })
    .def("clear_history", &Environment::clear_history)
    .def("load_board_state", &Environment::load_board_state, py::arg("board_state"),
         py::arg("current_player"))
    .def("generate_red_setup", &Environment::generate_red_setup)
    .def("generate_black_setup", &Environment::generate_black_setup);
}
