#pragma once

#include "device.cuh"

namespace legal_detail {
__device__ inline bool restricts_source(const DeviceGame &game, int seat, int source) {
  return game.repetition_mode == RepetitionRule::two_square && game.trails[seat].restricts_source(source);
}

__device__ inline bool blocks_destination(const DeviceGame &game, int seat, int source, int destination) {
  return game.trails[seat].blocks(source, destination);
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
inline constexpr int headquarters = 3;

enum Result { quiet, attacker_wins, defender_wins, both_removed };

__device__ inline unsigned long long state_key(const DeviceGame &game) {
  unsigned long long hash = 0x9e3779b97f4a7c15ULL ^ static_cast<unsigned long long>(game.turn);
  for (int cell = 0; cell < cells; ++cell) {
    hash ^= static_cast<unsigned long long>(game.owner[cell] + 3) * 0x100000001b3ULL;
    hash ^= static_cast<unsigned long long>(game.kind[cell] + 1) *
            static_cast<unsigned long long>(cell + 17);
    hash = (hash << 7) ^ (hash >> 3) ^ 0x94d049bb133111ebULL;
  }
  return hash;
}

__device__ inline unsigned short repetition_count(DeviceGame &game, unsigned long long key) {
  for (int index = 0; index < game.repetition_size; ++index) {
    if (game.repetition_keys[index] == key)
      return ++game.repetition_values[index];
  }
  if (game.repetition_size < repetition_capacity) {
    const int index = game.repetition_size++;
    game.repetition_keys[index] = key;
    game.repetition_values[index] = 1;
  }
  return 1;
}

__device__ constexpr unsigned short kind_bit(int kind) {
  return 1u << kind;
}

inline constexpr unsigned short ranks = (1u << (marshal + 1)) - 1;
inline constexpr unsigned short all_kinds = (1u << unknown) - 1;
inline constexpr unsigned short movable = ranks | (1u << bomb);

__device__ inline Result combat(int attacker, int defender) {
  if (defender == flag)
    return attacker_wins;
  if (attacker == bomb || defender == bomb)
    return both_removed;
  if (defender == mine && attacker == engineer)
    return attacker_wins;
  if (attacker == defender)
    return both_removed;
  return attacker > defender ? attacker_wins : defender_wins;
}

__device__ inline void clear_piece(DeviceGame &game, int cell) {
  game.owner[cell] = no_cell;
  game.kind[cell] = unknown;
  game.moved[cell] = 0;
  game.known_engineer[cell] = 0;
}

__device__ inline void eliminate(DeviceGame &game, int seat, DeviceEvent &event) {
  // 终局保留碰子结算后的棋盘，供最后一手的观测和复盘使用。
  game.alive[seat] = 0;
  event.eliminated |= 1u << seat;
}

__device__ inline bool finish_if_eliminated(DeviceGame &game) {
  const bool red_alive = game.alive[0];
  const bool black_alive = game.alive[1];
  if (red_alive && black_alive)
    return false;
  game.done = 1;
  game.turn = no_cell;
  game.winner = red_alive == black_alive ? -1 : (red_alive ? 0 : 1);
  return true;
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

} // namespace step_detail

namespace step_detail {

__device__ constexpr unsigned inventory_count(int kind) {
  switch (kind) {
  case engineer:
    return 3;
  case 1:
    return 3;
  case 2:
    return 3;
  case 3:
    return 2;
  case 4:
    return 2;
  case 5:
    return 2;
  case 6:
    return 2;
  case 7:
    return 1;
  case marshal:
    return 1;
  case mine:
    return 3;
  case bomb:
    return 2;
  case flag:
    return 1;
  default:
    return 0;
  }
}

__device__ inline void constrain_combat(int outcome, unsigned &attacker, unsigned &defender) {
  unsigned possible_attacker = 0;
  unsigned possible_defender = 0;
  for (int a = 0; a < unknown; ++a) {
    if (!(attacker & kind_bit(a)))
      continue;
    for (int d = 0; d < unknown; ++d) {
      if (!(defender & kind_bit(d)))
        continue;
      if (combat(a, d) == outcome) {
        possible_attacker |= kind_bit(a);
        possible_defender |= kind_bit(d);
      }
    }
  }
  attacker = possible_attacker;
  defender = possible_defender;
}

__device__ inline bool constrain_inventory(DeviceGame &game, int viewer, int owner) {
  unsigned used[unknown] = {};
  bool changed = false;
  for (int cell = 0; cell < cells; ++cell) {
    if (game.owner[cell] != owner)
      continue;
    const unsigned mask = game.support[viewer][cell];
    if (mask != 0 && (mask & (mask - 1u)) == 0)
      ++used[__ffs(static_cast<int>(mask)) - 1];
  }

  // 已确定的存活棋子占满剩余库存后，从其他暗子中排除该棋种。
  unsigned available = all_kinds;
  for (int kind = 0; kind < unknown; ++kind) {
    if (used[kind] >= game.remaining[viewer][owner][kind])
      available &= ~kind_bit(kind);
  }

  for (int cell = 0; cell < cells; ++cell) {
    if (game.owner[cell] != owner)
      continue;
    const unsigned mask = game.support[viewer][cell];
    if (mask != 0 && (mask & (mask - 1u)) == 0)
      continue;
    const unsigned short updated = static_cast<unsigned short>(mask & available);
    changed |= updated != mask;
    game.support[viewer][cell] = updated;
  }
  return changed;
}

__device__ inline void record_casualty(DeviceGame &game, int viewer, int owner, unsigned mask,
                                       bool &inventory_changed) {
  if (owner == no_cell || mask == 0 || (mask & (mask - 1u)) != 0)
    return;
  const int kind = __ffs(static_cast<int>(mask)) - 1;
  if (game.remaining[viewer][owner][kind] > 0) {
    --game.remaining[viewer][owner][kind];
    inventory_changed = true;
  }
}

__device__ inline void propagate_support(DeviceGame &game, int owner) {
  for (int viewer = 0; viewer < seats; ++viewer) {
    int flag_cell = no_cell;
    int candidates = 0;
    for (int cell = 0; cell < cells; ++cell) {
      if (game.owner[cell] != owner)
        continue;
      if (game.support[viewer][cell] & kind_bit(flag)) {
        flag_cell = cell;
        ++candidates;
      }
    }

    // 活跃席只有一个旗位候选时，确定旗位，再迭代传播库存约束。
    if (game.alive[owner] && candidates == 1)
      game.support[viewer][flag_cell] = kind_bit(flag);
    for (int iteration = 0; iteration < unknown; ++iteration) {
      if (!constrain_inventory(game, viewer, owner))
        break;
    }
  }
}

__device__ inline void update_support(DeviceGame &game, const DeviceEvent &event,
                                      bool engineer_move, int defender_owner, bool flag_captured) {
  const unsigned movement = engineer_move ? kind_bit(engineer) : movable;
  bool inventory_changed = event.outcome != quiet;
  for (int viewer = 0; viewer < seats; ++viewer) {
    auto *support = game.support[viewer];
    unsigned attacker = support[event.src] & movement;
    unsigned defender = support[event.dst];
    inventory_changed |= (attacker != 0 && (attacker & (attacker - 1u)) == 0 &&
                          (support[event.src] & (support[event.src] - 1u)) != 0) ||
                         (support[event.src] & kind_bit(flag));
    support[event.src] = 0;
    if (event.outcome != quiet) {
      // 亮旗约束的是阵亡方，获胜一方仍可能是司令。
      if (event.outcome != attacker_wins) {
        attacker &= event.revealed_flags[event.actor] != no_cell ? kind_bit(marshal)
                                                                 : (all_kinds & ~kind_bit(marshal));
      }
      if (flag_captured) {
        defender &= kind_bit(flag);
      } else if (event.outcome != defender_wins) {
        defender &= event.revealed_flags[defender_owner] != no_cell
                      ? kind_bit(marshal)
                      : (all_kinds & ~kind_bit(marshal));
      }
      constrain_combat(event.outcome, attacker, defender);
      if (event.outcome != attacker_wins)
        record_casualty(game, viewer, event.actor, attacker, inventory_changed);
      if (event.outcome != defender_wins)
        record_casualty(game, viewer, defender_owner, defender, inventory_changed);
    }
    switch (event.outcome) {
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
    for (int seat = 0; seat < seats; ++seat) {
      const int revealed = event.revealed_flags[seat];
      if (revealed != no_cell)
        support[revealed] = kind_bit(flag);
    }
  }
  if (inventory_changed) {
    propagate_support(game, event.actor);
    if (defender_owner != no_cell)
      propagate_support(game, defender_owner);
  }
}

} // namespace step_detail

__device__ constexpr unsigned short step_kind_bit(int kind) {
  return step_detail::kind_bit(kind);
}

__device__ inline unsigned short placement_support(const DeviceBoard &board, int cell) {
  using namespace step_detail;
  const int board_row = cell / 5;
  const int row_from_headquarters = board_row < 6 ? board_row : 11 - board_row;
  unsigned support = ranks;
  if (row_from_headquarters != 5)
    support |= kind_bit(bomb);
  if (row_from_headquarters <= 1)
    support |= kind_bit(mine);
  if (board.terrain[cell] == headquarters)
    support |= kind_bit(flag);
  return support;
}

__device__ inline void advance_turn(DeviceGame &game, const DeviceBoard &board, int candidate,
                                    DeviceEvent &event) {
  while (!step_detail::finish_if_eliminated(game)) {
    if (game.alive[candidate]) {
      if (has_move(game, board, candidate)) {
        game.turn = candidate;
        return;
      }
      step_detail::eliminate(game, candidate, event);
    }
    candidate = (candidate + 1) % seats;
  }
}

// 调用方已验证走法；这里依次结算战斗、身份信息和回合。
__device__ inline bool apply_move(DeviceGame &game, const DeviceBoard &board, int source,
                                  int target) {
  using namespace step_detail;
  const int attacker = game.kind[source];
  const int attacker_seat = game.owner[source];
  const int defender = game.kind[target];
  const int defender_seat = game.owner[target];
  const Result result = defender_seat == no_cell ? quiet : combat(attacker, defender);
  auto &event = game.events[game.ply % history_capacity];
  event.actor = attacker_seat;
  event.src = source;
  event.dst = target;
  event.outcome = result;
  event.eliminated = 0;
  for (int seat = 0; seat < seats; ++seat)
    event.revealed_flags[seat] = no_cell;

  const bool reveal_engineer =
    attacker == engineer && (game.known_engineer[source] ||
                             !can_move_to(game, board, attacker_seat, source, target, false));
  if (game.repetition_mode == RepetitionRule::two_square) {
    auto &trail = game.trails[attacker_seat];
    if (result == quiet || result == attacker_wins)
      trail.record(source, target);
    else
      trail = {};
    if (defender_seat != no_cell && result != defender_wins)
      game.trails[defender_seat].forget(target);
  }
  clear_piece(game, source);
  if (result == quiet || result == attacker_wins) {
    game.owner[target] = attacker_seat;
    game.kind[target] = attacker;
    game.moved[target] = 1;
    game.known_engineer[target] = reveal_engineer;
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
    game.revealed_flags[defender_seat] = no_cell;
    eliminate(game, defender_seat, event);
  }
  update_support(game, event, reveal_engineer, defender_seat, flag_captured);

  ++game.ply;
  game.quiet_plies = result == quiet ? game.quiet_plies + 1 : 0;
  advance_turn(game, board, (attacker_seat + 1) % seats, event);
  if (!game.done && (game.ply >= game.ply_limit ||
                     (game.no_combat_limit > 0 && game.quiet_plies >= game.no_combat_limit) ||
                     (game.repetition_mode == RepetitionRule::threefold &&
                      repetition_count(game, state_key(game)) >= junqi::twodark::threefold_limit))) {
    game.done = 1;
    game.turn = no_cell;
    game.winner = -1;
  }
  event.winner = game.winner;
  return true;
}
