#pragma once

#include "device.cuh"

#include "../../engine/four_dark/support_rules.hpp"
namespace legal_detail {
__device__ constexpr bool restricts_source(const DeviceGame &, int, int) {
  return false;
}
__device__ constexpr bool blocks_destination(const DeviceGame &, int, int, int) {
  return false;
}
} // namespace legal_detail

#include "../legal.cuh"

namespace step_detail {

inline constexpr int engineer = 0;
inline constexpr int marshal = 8;
inline constexpr int mine = 9;
inline constexpr int bomb = 10;
inline constexpr int flag = 11;
inline constexpr int unknown = 12;
inline constexpr int headquarters = 2;
// 连续第 71 手无碰撞走子后判和；跳过不计数。
inline constexpr int quiet_limit = 71;
static_assert(kind_count == unknown && kind_count == junqi::support_rules::kind_count);

enum Result { quiet, attacker_wins, defender_wins, both_removed };

__device__ constexpr unsigned short kind_bit(int kind) {
  return 1u << kind;
}

inline constexpr unsigned short ranks = (1u << (marshal + 1)) - 1;
inline constexpr unsigned short all_kinds = (1u << unknown) - 1;
inline constexpr unsigned short movable = ranks | (1u << bomb);

__device__ inline Result combat(int attacker, int defender) {
  if (attacker == bomb || defender == bomb)
    return both_removed;
  if (defender == flag || (defender == mine && attacker == engineer))
    return attacker_wins;
  if (attacker == defender)
    return both_removed;
  return attacker > defender ? attacker_wins : defender_wins;
}

// A regular survivor outranks at least one regular casualty exactly when
// it outranks the lowest kind in the casualty mask. Bombs never survive.
__device__ inline unsigned stronger_ranks(unsigned removed) {
  const unsigned removed_ranks = removed & ranks;
  if (removed_ranks == 0)
    return 0;
  const unsigned lowest_bit = removed_ranks & (0u - removed_ranks);
  return ranks & ~((lowest_bit << 1) - 1u);
}

__device__ inline unsigned weaker_ranks(unsigned mask) {
  unsigned below = (mask & ranks) >> 1;
  below |= below >> 1;
  below |= below >> 2;
  below |= below >> 4;
  return below;
}

// CPU 使用同一战斗规则生成兼容表。CUDA 用位运算计算兼容棋种，避免逐个枚举。
__device__ inline unsigned compatible_attacker(Result outcome, unsigned defender) {
  switch (outcome) {
  case attacker_wins:
    return (defender & kind_bit(flag)) != 0
             ? ranks
             : stronger_ranks(defender) | ((defender & kind_bit(mine)) ? kind_bit(engineer) : 0);
  case defender_wins:
    return weaker_ranks(defender) | ((defender & kind_bit(mine)) ? ranks & ~kind_bit(engineer) : 0);
  case both_removed:
    return (defender & kind_bit(bomb)) != 0
             ? movable
             : (defender & ranks) | (defender != 0 ? kind_bit(bomb) : 0);
  default:
    return movable;
  }
}

__device__ inline unsigned compatible_defender(Result outcome, unsigned attacker) {
  switch (outcome) {
  case attacker_wins:
    return weaker_ranks(attacker) | ((attacker & ranks) ? kind_bit(flag) : 0) |
           ((attacker & kind_bit(engineer)) ? kind_bit(mine) : 0);
  case defender_wins:
    return stronger_ranks(attacker) |
           ((attacker & (ranks & ~kind_bit(engineer))) ? kind_bit(mine) : 0);
  case both_removed:
    return (attacker & kind_bit(bomb)) != 0
             ? all_kinds
             : (attacker & ranks) | (attacker != 0 ? kind_bit(bomb) : 0);
  default:
    return all_kinds;
  }
}

__device__ inline void clear_piece(DeviceGame &game, int cell) {
  game.owner[cell] = no_cell;
  game.kind[cell] = unknown;
  game.moved[cell] = 0;
  game.known_engineer[cell] = 0;
  game.capture_counts[cell] = 0;
}

__device__ inline void eliminate(DeviceGame &game, int seat, DeviceEvent &event) {
  game.alive[seat] = 0;
  game.revealed_flags[seat] = no_cell;
  event.eliminated |= 1u << seat;
  for (int cell = 0; cell < cells; ++cell) {
    if (game.owner[cell] != seat)
      continue;
    clear_piece(game, cell);
    for (int viewer = 0; viewer < seats; ++viewer)
      game.support[viewer][cell] = 0;
  }
}

__device__ inline bool finish_if_eliminated(DeviceGame &game) {
  const bool even_alive = game.alive[0] || game.alive[2];
  const bool odd_alive = game.alive[1] || game.alive[3];
  if (even_alive && odd_alive)
    return false;
  game.done = 1;
  game.turn = no_cell;
  game.winner = even_alive == odd_alive ? -1 : (even_alive ? 0 : 1);
  return true;
}

__device__ inline bool has_move_from(const DeviceGame &game, const DeviceBoard &board, int seat,
                                     int source) {
  if (!legal_detail::movable_source(game, board, seat, source)) {
    return false;
  }
  // 启用跳过时按平台的退场口径检查相邻格，合法走法仍按实际盘面生成。
  return legal_detail::has_open_neighbor(game, board, seat, source, game.allow_pass);
}

__device__ inline void eliminate_no_legal_moves(DeviceGame &game, const DeviceBoard &board,
                                                DeviceEvent &event) {
  unsigned pending = 0;
  for (int seat = 0; seat < seats; ++seat) {
    const int witness = game.movable_witness[seat];
    if (game.alive[seat] && (witness >= cells || !has_move_from(game, board, seat, witness))) {
      pending |= 1u << seat;
    }
  }
  for (int source = 0; source < cells && pending != 0; ++source) {
    const int seat = game.owner[source];
    if (seat < seats && (pending & (1u << seat)) && has_move_from(game, board, seat, source)) {
      game.movable_witness[seat] = source;
      pending &= ~(1u << seat);
    }
  }
  // 所有席位用同一盘面判定。清子后让出的格点不改变本次退场结果。
  for (int seat = 0; pending != 0 && seat < seats; ++seat) {
    if (pending & (1u << seat)) {
      eliminate(game, seat, event);
    }
  }
}

// 无棋可走判定：每手走子后只检查被攻击的一席和出手席，先守方后攻方，胜负已定
// 即停。被别人的静默走子堵住的席位留在局内，轮到时只能跳过。
__device__ __noinline__ void eliminate_blocked_fighters(DeviceGame &game, const DeviceBoard &board,
                                                        int attacker_seat, int defender_seat,
                                                        DeviceEvent &event) {
  const int fighters[2]{defender_seat, attacker_seat};
  for (const int seat : fighters) {
    const bool decided = !(game.alive[0] || game.alive[2]) || !(game.alive[1] || game.alive[3]);
    if (decided || seat >= seats || !game.alive[seat]) {
      continue;
    }
    bool blocked = true;
    for (int source = 0; source < cells && blocked; ++source) {
      blocked = !has_move_from(game, board, seat, source);
    }
    if (blocked) {
      eliminate(game, seat, event);
    }
  }
}

__device__ inline void reveal_flag(DeviceGame &game, int seat, DeviceEvent &event) {
  for (int cell = 0; cell < cells; ++cell) {
    if (game.owner[cell] == seat && game.kind[cell] == flag) {
      game.revealed_flags[seat] = cell;
      event.revealed_flags[seat] = cell;
      return;
    }
  }
}

// 将低频库存传播留在单独的设备函数中，减少普通落子内核的寄存器占用。
__device__ __noinline__ bool propagate_support(DeviceGame &game, int owner, unsigned viewers) {
  viewers &= ~(1u << owner);
  if (viewers == 0 || !game.alive[owner]) {
    return true;
  }
  unsigned char occupied[layout_size];
  unsigned count = 0;
  for (int cell = 0; cell < cells; ++cell) {
    if (game.owner[cell] == owner) {
      occupied[count++] = static_cast<unsigned char>(cell);
    }
  }
  for (int viewer = 0; viewer < seats; ++viewer) {
    if ((viewers & (1u << viewer)) &&
        !junqi::support_rules::propagate_inventory(game.support[viewer], occupied, count,
                                                   game.remaining[viewer][owner], true)) {
      return false;
    }
  }
  return true;
}

__device__ inline unsigned casualty_support(const DeviceEvent &event, int owner, bool removed) {
  if (!removed) {
    return all_kinds;
  }
  return event.revealed_flags[owner] == no_cell ? all_kinds & ~kind_bit(marshal)
                                                : kind_bit(marshal);
}

__device__ inline bool record_casualty(unsigned char *remaining, std::uint16_t mask) {
  if (junqi::support_rules::singleton(mask)) {
    auto &count = remaining[junqi::support_rules::first_kind(mask)];
    if (count == 0) {
      return false;
    }
    --count;
  }
  return true;
}

// 收紧一个仍含至少三种的活子不会生成库存约束。已确定的战损同时减少
// 确定活子数和总库存，二者之差不变。军旗候选数需要单独维护。
__device__ inline bool inventory_changed(unsigned before, unsigned after, bool removed) {
  using junqi::support_rules::singleton;
  if (removed) {
    return (before & kind_bit(flag)) || (!singleton(before) && singleton(after));
  }
  return before != after && (((before ^ after) & kind_bit(flag)) || singleton(after) ||
                             singleton(after & (after - 1u)));
}

__device__ inline bool update_support(DeviceGame &game, const DeviceEvent &event,
                                      bool engineer_move, int defender_owner, bool flag_captured) {
  const unsigned movement = engineer_move ? kind_bit(engineer) : movable;
  const auto outcome = static_cast<Result>(event.outcome);
  unsigned attacker_updates = 0;
  unsigned defender_updates = 0;
  for (int viewer = 0; viewer < seats; ++viewer) {
    auto *support = game.support[viewer];
    const unsigned old_attacker = support[event.src];
    const unsigned old_defender = support[event.dst];
    const unsigned viewer_bit = 1u << viewer;
    unsigned attacker = old_attacker & movement;
    unsigned defender = old_defender;
    const bool attacker_removed = outcome == defender_wins || outcome == both_removed;
    const bool defender_removed = outcome == attacker_wins || outcome == both_removed;
    if (outcome != quiet) {
      attacker &= casualty_support(event, event.actor, attacker_removed);
      defender &= casualty_support(event, defender_owner, defender_removed);
      defender &= flag_captured ? kind_bit(flag) : all_kinds & ~kind_bit(flag);
      const unsigned next_attacker = attacker & compatible_attacker(outcome, defender);
      defender &= compatible_defender(outcome, attacker);
      attacker = next_attacker;
      if (defender == 0 ||
          (attacker_removed && !record_casualty(game.remaining[viewer][event.actor], attacker)) ||
          (defender_removed &&
           !record_casualty(game.remaining[viewer][defender_owner], defender))) {
        return false;
      }
      if (inventory_changed(old_defender, defender, defender_removed)) {
        defender_updates |= viewer_bit;
      }
    }
    if (attacker == 0) {
      return false;
    }
    if (inventory_changed(old_attacker, attacker, attacker_removed)) {
      attacker_updates |= viewer_bit;
    }
    support[event.src] = 0;
    switch (outcome) {
    case quiet:
    case attacker_wins:
      support[event.dst] = attacker;
      break;
    case defender_wins:
      support[event.dst] = defender;
      break;
    case both_removed:
      support[event.dst] = 0;
      break;
    }
    if (outcome != quiet) {
      for (int seat = 0; seat < seats; ++seat) {
        const int revealed = event.revealed_flags[seat];
        if (revealed != no_cell && support[revealed] != kind_bit(flag)) {
          support[revealed] = kind_bit(flag);
          if (seat == event.actor) {
            attacker_updates |= viewer_bit;
          } else {
            defender_updates |= viewer_bit;
          }
        }
      }
    }
  }
  return (attacker_updates == 0 || propagate_support(game, event.actor, attacker_updates)) &&
         (defender_updates == 0 || propagate_support(game, defender_owner, defender_updates));
}

// 裁判已判定该席仍有走法。只用公开占位和既有候选推断唯一可动棋子。
__device__ inline bool update_turn_support(DeviceGame &game, const DeviceBoard &board, int seat) {
  // 淘汰检查已确认缓存棋子有合法首步；其他席位清子只会让出格点。
  // 只有已公开移动过的棋子才能证明轮到该席不会带来新的候选约束。
  const int witness = game.movable_witness[seat];
  if (witness < cells && game.moved[witness]) {
    return true;
  }
  int possible[seats]{no_cell, no_cell, no_cell, no_cell};
  unsigned unresolved = ((1u << seats) - 1) & ~(1u << seat);
  for (int source = 0; source < cells; ++source) {
    if (!legal_detail::has_open_neighbor(game, board, seat, source)) {
      continue;
    }
    if (game.moved[source]) {
      game.movable_witness[seat] = source;
      return true;
    }
    for (int viewer = 0; viewer < seats; ++viewer) {
      const auto mask = game.support[viewer][source];
      if ((unresolved & (1u << viewer)) && (mask & movable)) {
        if (possible[viewer] != no_cell || (mask & ~movable) == 0) {
          unresolved &= ~(1u << viewer);
        } else {
          possible[viewer] = source;
        }
      }
    }
    if (unresolved == 0) {
      return true;
    }
  }
  for (int viewer = 0; viewer < seats; ++viewer) {
    if (unresolved & (1u << viewer)) {
      if (possible[viewer] == no_cell) {
        return false;
      }
      game.support[viewer][possible[viewer]] &= movable;
    }
  }
  return propagate_support(game, seat, unresolved);
}

} // namespace step_detail

__device__ constexpr unsigned short step_kind_bit(int kind) {
  return step_detail::kind_bit(kind);
}

__device__ inline unsigned short placement_support(const DeviceBoard &board, int cell) {
  using namespace step_detail;
  const int row = (cell % 30) / 5;
  unsigned support = ranks;
  if (row != 0)
    support |= kind_bit(bomb);
  if (row >= 4)
    support |= kind_bit(mine);
  if (board.terrain[cell] == headquarters)
    support |= kind_bit(flag);
  return support;
}

// 下一个该轮到的席位。负方向按 `seats - 1` 前进，避免对负数取模。
__device__ inline int next_seat(const DeviceGame &game, int seat) {
  return (seat + (game.direction < 0 ? seats - 1 : 1)) % seats;
}

__device__ inline bool advance_turn(DeviceGame &game, const DeviceBoard &board, int candidate) {
  while (!game.alive[candidate]) {
    candidate = next_seat(game, candidate);
  }
  game.turn = candidate;
  return game.allow_pass || step_detail::update_turn_support(game, board, candidate);
}

__device__ inline bool settle_turn(DeviceGame &game, const DeviceBoard &board, int candidate,
                                   DeviceEvent &event) {
  if (step_detail::finish_if_eliminated(game)) {
    return true;
  }
  if (!game.allow_pass) {
    step_detail::eliminate_no_legal_moves(game, board, event);
    if (step_detail::finish_if_eliminated(game)) {
      return true;
    }
  }
  if (game.quiet_plies == step_detail::quiet_limit) {
    game.done = 1;
    game.turn = no_cell;
    return true;
  }
  return advance_turn(game, board, candidate);
}

__device__ inline DeviceEvent &begin_event(DeviceGame &game, int actor, int source, int target,
                                           step_detail::Result result) {
  auto &event = game.events[game.ply % history_capacity];
  event.actor = actor;
  event.src = source;
  event.dst = target;
  event.outcome = result;
  event.eliminated = 0;
  for (int seat = 0; seat < seats; ++seat)
    event.revealed_flags[seat] = no_cell;
  return event;
}

__device__ inline void apply_pass(DeviceGame &game, const DeviceBoard &board) {
  using namespace step_detail;
  const int actor = game.turn;
  auto &event = begin_event(game, actor, no_cell, no_cell, quiet);
  ++game.ply;
  if (++game.passes[actor] == DeviceGame::pass_limit) {
    eliminate(game, actor, event);
  }
  settle_turn(game, board, next_seat(game, actor), event);
  event.winner = game.winner;
}

// The caller validates legality before applying the action.
__device__ inline bool apply_move(DeviceGame &game, const DeviceBoard &board, int source,
                                  int target) {
  using namespace step_detail;
  const int attacker = game.kind[source];
  const int attacker_seat = game.owner[source];
  const int defender = game.kind[target];
  const int defender_seat = game.owner[target];
  const Result result = defender_seat == no_cell ? quiet : combat(attacker, defender);
  auto &event = begin_event(game, attacker_seat, source, target, result);

  const bool reveal_engineer =
    attacker == engineer && (game.known_engineer[source] ||
                             !can_move_to(game, board, attacker_seat, source, target, false));
  const unsigned char captures = game.capture_counts[source];
  clear_piece(game, source);
  if (result == quiet || result == attacker_wins) {
    game.owner[target] = attacker_seat;
    game.kind[target] = attacker;
    game.moved[target] = 1;
    game.known_engineer[target] = reveal_engineer;
    // 仅计直接碰子战果，随后清除被夺旗席位的余子不记入夺旗者。
    game.capture_counts[target] = captures + (result == attacker_wins);
    game.movable_witness[attacker_seat] = target;
  } else if (result == defender_wins) {
    ++game.capture_counts[target];
  } else if (result == both_removed) {
    clear_piece(game, target);
  }

  if (attacker == marshal && (result == both_removed || result == defender_wins)) {
    reveal_flag(game, attacker_seat, event);
  }
  if (defender == marshal && (result == both_removed || result == attacker_wins)) {
    reveal_flag(game, defender_seat, event);
  }
  const bool flag_captured = defender == flag;
  if (flag_captured) {
    eliminate(game, defender_seat, event);
  }
  if (!update_support(game, event, reveal_engineer, defender_seat, flag_captured)) {
    return false;
  }

  ++game.ply;
  game.quiet_plies = result == quiet ? game.quiet_plies + 1 : 0;
  if (game.allow_pass) {
    eliminate_blocked_fighters(game, board, attacker_seat, defender_seat, event);
  }
  if (!settle_turn(game, board, next_seat(game, attacker_seat), event)) {
    return false;
  }
  event.winner = game.winner;
  return true;
}
