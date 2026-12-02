#include "combat_resolver.hpp"

namespace junqi::twodark {

CombatResolver::CombatResolver(State &state) : state_(state) {}

CombatResult CombatResolver::resolve_combat(int from, int to, bool known_engineer) {
  const Piece &attacker = state_.get_piece(from);
  const Piece &defender = state_.get_piece(to);

  // 保存攻击方的owner（因为move_piece会改变引用）
  PlayerId attacker_owner = attacker.owner;

  // 执行战斗
  CombatResult result = execute_combat(attacker.type, defender.type);

  // 根据结果更新棋盘
  if (result == WIN) {
    // 攻击方胜：移除防守方，攻击方移动到目标位置
    state_.remove_piece(to);
    state_.move_piece(from, to, known_engineer);
  } else if (result == LOSS) {
    // 攻击方负：移除攻击方
    state_.remove_piece(from);
  } else if (result == DRAW) {
    // 同归于尽：都移除
    state_.remove_piece(from);
    state_.remove_piece(to);
  } else if (result == GAME_OVER_WIN || result == GAME_OVER_LOSS) {
    // 游戏结束：处理扛旗情况
    // 移除防守方（军旗），攻击方移动到目标位置
    state_.remove_piece(to);
    state_.move_piece(from, to, known_engineer);

    // 扛旗成功，立即设置游戏结束
    state_.set_game_over(true);
    state_.set_winner(attacker_owner);
    return result;
  }

  // 检查游戏是否结束（任一方被全歼）。双方都必须检查，因为攻击方
  // 可能在失败战斗后失去最后一枚棋子。
  if (check_all_pieces_destroyed(attacker_owner)) {
    state_.set_game_over(true);
    state_.set_winner(opposite_player(attacker_owner));
    result = GAME_OVER_LOSS;
  } else if (check_all_pieces_destroyed(opposite_player(attacker_owner))) {
    state_.set_game_over(true);
    state_.set_winner(attacker_owner);
    result = GAME_OVER_WIN;
  }

  return result;
}

CombatResult CombatResolver::execute_combat(PieceType attacker, PieceType defender) {
  // 优先级1：攻击军旗 -> 游戏结束，攻击方胜
  if (defender == FLAG) {
    return GAME_OVER_WIN;
  }

  // 优先级2：炸弹参与 -> 同归于尽
  if (attacker == BOMB || defender == BOMB) {
    return DRAW;
  }

  // 优先级3：工兵挖地雷 -> 工兵胜
  if (attacker == SAPPER && defender == MINE) {
    return WIN;
  }

  // 优先级4：非工兵挖地雷 -> 地雷胜（攻击方负）
  if (defender == MINE) {
    return LOSS;
  }

  // 优先级5：等级比较
  int attacker_rank = get_piece_rank(attacker);
  int defender_rank = get_piece_rank(defender);

  if (attacker_rank > defender_rank) {
    return WIN;
  } else if (attacker_rank < defender_rank) {
    return LOSS;
  } else {
    return DRAW;
  }
}

bool CombatResolver::check_all_pieces_destroyed(PlayerId player) {
  // 遍历所有位置，检查该阵营是否还有棋子
  int start_row = 0;
  int end_row = BOARD_ROWS - 1;

  for (int row = start_row; row <= end_row; ++row) {
    for (int col = 0; col < BOARD_COLS; ++col) {
      const Piece &piece = state_.get_piece(row, col);

      // 如果有该阵营的棋子，说明没有全歼
      if (piece.is_owned_by(player)) {
        return false;
      }
    }
  }

  return true;
}

} // namespace junqi::twodark
