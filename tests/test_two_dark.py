import numpy as np

from junqi.judge import two_dark


def test_random_two_player_dark_state_hides_enemy_identity():
  environment = two_dark.Environment()
  environment.seed(20261120)
  environment.reset_random()

  perfect = np.asarray(environment.perfect_state())
  observation = np.asarray(environment.observation(two_dark.RED))
  enemy = perfect < 0
  assert np.all(observation[enemy] == two_dark.UNKNOWN)
  assert np.all(observation[perfect > 0] == perfect[perfect > 0])
  assert environment.feature_planes(two_dark.RED).shape == (14, 60)
  assert len(environment.legal_actions(two_dark.RED)) == len(
    set(environment.legal_actions(two_dark.RED))
  )


def test_hidden_feature_planes_do_not_encode_enemy_piece_rank():
  environment = two_dark.Environment()
  environment.seed(7)
  environment.reset_random()
  perfect = np.asarray(environment.perfect_state())
  planes = np.asarray(environment.feature_planes(two_dark.RED))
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
  environment = two_dark.Environment()
  environment.load_board_state(board.tolist(), two_dark.RED)
  assert environment.observation(two_dark.BLACK)[1] == 3


def test_immobile_piece_helpers_agree_with_legal_actions():
  environment = two_dark.Environment()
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
  environment = two_dark.Environment()
  environment.load_board_state(board.tolist(), two_dark.RED)
  assert environment.game_over
  assert environment.winner == two_dark.BLACK
  assert environment.current_player == 0
  assert environment.terminal_reason == "NO_LEGAL_MOVE"


def test_third_repetition_draws_after_both_sides_return():
  board = np.zeros(60, dtype=np.int32)
  board[[1, 56, 5, 54]] = [3, -3, 20, -20]
  game = two_dark.Environment()
  game.load_board_state(board.tolist(), two_dark.RED)
  cycle = [(5, 10), (54, 49), (10, 5), (49, 54)]
  for turn in range(2):
    assert game.current_repetition_count() == turn + 1
    for src, dst in cycle:
      assert not game.game_over
      assert dst in game.possible_moves(src)
      game.step(src, dst)
  assert game.game_over
  assert game.terminal_reason == "REPETITION"
  assert game.winner == 0


if __name__ == "__main__":
  test_random_two_player_dark_state_hides_enemy_identity()
  test_hidden_feature_planes_do_not_encode_enemy_piece_rank()
  test_loaded_position_reveals_flag_after_marshal_is_absent()
  test_immobile_piece_helpers_agree_with_legal_actions()
  test_loaded_no_move_position_is_terminal_before_first_step()
