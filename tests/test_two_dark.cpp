#include "engine/two_dark/environment.hpp"

#include <algorithm>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <set>
#include <vector>

using namespace junqi::twodark;

namespace {

void assert_terminal(const Environment &environment, int plies, int quiet_plies,
                     const char *reason) {
  assert(environment.is_game_over());
  assert(environment.get_winner() == RED);
  assert(environment.get_current_player() == NONE);
  assert(environment.get_turn_count() == plies);
  assert(environment.get_history_size() == static_cast<std::size_t>(plies));
  assert(environment.get_no_capture_ply() == quiet_plies);
  assert(environment.get_terminal_reason() == reason);
}

void test_terminal_settlement() {
  Environment environment;
  std::vector<int> position(BOARD_SIZE, EMPTY);
  position[1] = FLAG;
  position[58] = -FLAG;
  position[20] = FIELD_MARSHAL;
  position[35] = -LIEUTENANT;
  environment.load_board_state(position, RED);
  assert(environment.step(20, 25) == MOVE_ONLY);
  assert(environment.step(35, 30) == MOVE_ONLY);
  assert(environment.get_no_capture_ply() == 2);
  assert(environment.step(25, 30) == WIN);
  assert_terminal(environment, 3, 0, "NO_LEGAL_MOVE");
  assert(environment.get_perfect_state()[58] == -FLAG);

  position[20] = EMPTY;
  position[53] = BOMB;
  environment.load_board_state(position, RED);
  assert(environment.step(53, 58) == GAME_OVER_WIN);
  assert_terminal(environment, 1, 0, "FLAG_CAPTURE");
  auto final_board = environment.get_perfect_state();
  assert(final_board[58] == BOMB);
  assert(final_board[35] == -LIEUTENANT);

  position[53] = EMPTY;
  position[35] = EMPTY;
  position[25] = FIELD_MARSHAL;
  position[56] = -LIEUTENANT;
  environment.load_board_state(position, RED);
  assert(environment.step(25, 20) == MOVE_ONLY);
  assert_terminal(environment, 1, 1, "NO_LEGAL_MOVE");
  assert(environment.get_perfect_state()[56] == -LIEUTENANT);
}

} // namespace

int main() {
  Environment environment;
  environment.seed(20261120);
  environment.reset_random();

  const auto perfect = environment.get_perfect_state();
  const auto observation = environment.get_observation(RED);
  for (int position = 0; position < BOARD_SIZE; ++position) {
    if (perfect[position] < 0)
      assert(observation[position] == UNKNOWN);
  }

  const auto actions = environment.get_legal_actions(RED);
  assert(std::set<int>(actions.begin(), actions.end()).size() == actions.size());
  for (int position = 0; position < BOARD_SIZE; ++position) {
    if (perfect[position] == MINE || perfect[position] == FLAG) {
      assert(environment.get_possible_moves(position).empty());
    }
  }

  const auto support = environment.get_piece_support(RED);
  assert(support.size() == BOARD_SIZE);
  assert(environment.get_feature_planes(RED).size() == Environment::kFeatureChannels * BOARD_SIZE);
  test_terminal_settlement();
  return 0;
}
