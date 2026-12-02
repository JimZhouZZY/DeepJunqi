#ifndef COMBAT_RESOLVER_H
#define COMBAT_RESOLVER_H

#include "state.hpp"
#include "types.hpp"
#include <string>

namespace junqi::twodark {

// 战斗结算器 - 处理战斗结果
class CombatResolver {
public:
  CombatResolver(State &state);

  // 解析战斗结果
  // 返回 CombatResult 并更新游戏状态
  CombatResult resolve_combat(int from, int to, bool known_engineer = false);

  static CombatResult execute_combat(PieceType attacker, PieceType defender);

  // 检查当前玩家是否有可移动的棋子
  bool has_movable_pieces(PlayerId player);

private:
  State &state_;

  // 检查是否全歼
  bool check_all_pieces_destroyed(PlayerId player);
};

} // namespace junqi::twodark

#endif // COMBAT_RESOLVER_H
