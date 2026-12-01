#include "environment.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;
using junqi::twodark::BOARD_SIZE;
using junqi::twodark::Environment;

namespace {

py::dict piece_info(const junqi::twodark::PieceInfo& value) {
    py::dict result;
    result["type"] = value.type;
    result["owner"] = value.owner;
    return result;
}

py::dict move_record(const junqi::twodark::MoveRecord& value) {
    py::dict result;
    result["from"] = value.from_pos;
    result["to"] = value.to_pos;
    result["player"] = value.player_id;
    result["result"] = value.result;
    return result;
}

py::dict legality(const junqi::twodark::LegalityResult& value) {
    py::dict result;
    result["legal"] = value.legal;
    result["code"] = value.code;
    result["message_key"] = value.message_key;
    result["blocking_square"] = value.blocking_square;
    result["path"] = value.path;
    return result;
}

}  // namespace

PYBIND11_MODULE(_junqi_two, module) {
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
    module.attr("MAX_PLY") = 1000;
    module.attr("NO_CAPTURE_LIMIT") = 200;
    module.attr("REPETITION_LIMIT") = 3;

    py::class_<Environment>(module, "Environment")
        .def(py::init<>())
        .def("seed", &Environment::seed, py::arg("value"))
        .def("reset", &Environment::reset, py::arg("red_setup"), py::arg("black_setup"))
        .def("reset_random", &Environment::reset_random)
        .def("step", [](Environment& self, int from, int to) {
            return static_cast<int>(self.step(from, to));
        }, py::arg("from_pos"), py::arg("to_pos"))
        .def("perfect_state", &Environment::get_perfect_state)
        .def("observation", &Environment::get_observation, py::arg("player"))
        .def("piece_support", &Environment::get_piece_support, py::arg("player"))
        .def("legal_action_mask", [](Environment& self, int player) {
            const auto mask = self.get_legal_action_mask(player);
            py::array_t<bool> result(mask.size());
            auto* output = result.mutable_data();
            std::copy(mask.begin(), mask.end(), output);
            return result;
        }, py::arg("player"))
        .def("legal_actions", &Environment::get_legal_actions, py::arg("player"))
        .def("check_move", [](const Environment& self, int from, int to) {
            return legality(self.check_move(from, to));
        }, py::arg("from_pos"), py::arg("to_pos"))
        .def("feature_planes", [](Environment& self, int player) {
            const auto values = self.get_feature_planes(player);
            py::array_t<float> result({Environment::kFeatureChannels, BOARD_SIZE});
            std::copy(values.begin(), values.end(), result.mutable_data());
            return result;
        }, py::arg("player"))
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
        .def("get_piece", [](const Environment& self, int pos) {
            return piece_info(self.get_piece_at(pos));
        }, py::arg("position"))
        .def("player_pieces", &Environment::get_player_pieces, py::arg("player"))
        .def("piece_count", &Environment::get_piece_count,
             py::arg("player"), py::arg("piece_type"))
        .def("can_move", &Environment::can_move, py::arg("from_pos"), py::arg("to_pos"))
        .def("possible_moves", &Environment::get_possible_moves, py::arg("from_pos"))
        .def("movable_pieces", &Environment::get_movable_pieces, py::arg("player"))
        .def("render", &Environment::render)
        .def("last_move", [](const Environment& self) { return move_record(self.get_last_move()); })
        .def("history", [](const Environment& self) {
            py::list result;
            for (const auto& move : self.get_game_history()) result.append(move_record(move));
            return result;
        })
        .def("clear_history", &Environment::clear_history)
        .def("load_board_state", &Environment::load_board_state,
             py::arg("board_state"), py::arg("current_player"))
        .def("generate_red_setup", &Environment::generate_red_setup)
        .def("generate_black_setup", &Environment::generate_black_setup);
}
