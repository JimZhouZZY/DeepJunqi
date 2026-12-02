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

  // 应用战果及夺旗终局，回合推进由 Environment 负责。
  CombatResult resolve_combat(int from, int to, bool known_engineer = false);

  static CombatResult execute_combat(PieceType attacker, PieceType defender);

private:
  State &state_;

  // 检查是否全歼
  bool check_all_pieces_destroyed(PlayerId player);
};

} // namespace junqi::twodark

#endif // COMBAT_RESOLVER_H
