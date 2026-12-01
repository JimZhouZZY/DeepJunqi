import numpy as np

from junqi.two_dark import BLACK, RED, UNKNOWN, Environment


def test_random_two_player_dark_state_hides_enemy_identity():
  environment = Environment()
  environment.seed(20261120)
  environment.reset_random()

  perfect = np.asarray(environment.perfect_state())
  observation = np.asarray(environment.observation(RED))
  enemy = perfect < 0
  assert np.all(observation[enemy] == UNKNOWN)
  assert np.all(observation[perfect > 0] == perfect[perfect > 0])
  assert environment.feature_planes(RED).shape == (14, 60)
  assert len(environment.legal_actions(RED)) == len(set(environment.legal_actions(RED)))


def test_hidden_feature_planes_do_not_encode_enemy_piece_rank():
  environment = Environment()
  environment.seed(7)
  environment.reset_random()
  perfect = np.asarray(environment.perfect_state())
  planes = np.asarray(environment.feature_planes(RED))
  enemy_positions = np.flatnonzero(perfect < 0)
  assert np.all(planes[12, enemy_positions] == 1)
  assert np.all(planes[:6, enemy_positions] == 0)
  assert np.all(planes[6:12, enemy_positions] == 0)


def test_loaded_position_reveals_flag_after_marshal_is_absent():
  board = np.zeros(60, dtype=np.int32)
  board[1] = 3
  board[56] = -3
  board[12] = 10
  board[47] = -10
  environment = Environment()
  environment.load_board_state(board.tolist(), RED)
  assert environment.observation(BLACK)[1] == 3


def test_immobile_piece_helpers_agree_with_legal_actions():
  environment = Environment()
  environment.seed(99)
  environment.reset_random()
  perfect = np.asarray(environment.perfect_state())
  for position, value in enumerate(perfect):
    if value in (1, 3, -1, -3):
      assert environment.possible_moves(position) == []


def test_loaded_no_move_position_is_terminal_before_first_step():
  board = np.zeros(60, dtype=np.int32)
  board[1] = 3
  board[56] = -3
  board[47] = -10
  environment = Environment()
  environment.load_board_state(board.tolist(), RED)
  assert environment.game_over
  assert environment.winner == BLACK
  assert environment.current_player == 0
  assert environment.terminal_reason == "NO_LEGAL_MOVE"


if __name__ == "__main__":
  test_random_two_player_dark_state_hides_enemy_identity()
  test_hidden_feature_planes_do_not_encode_enemy_piece_rank()
  test_loaded_position_reveals_flag_after_marshal_is_absent()
  test_immobile_piece_helpers_agree_with_legal_actions()
  test_loaded_no_move_position_is_terminal_before_first_step()
