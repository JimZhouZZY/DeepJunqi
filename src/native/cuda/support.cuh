#pragma once

// 两种玩法共享库存和公开身份推断，战斗结果由各自的 combat 判定。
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
                                      bool engineer_move, int defender_owner) {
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
      if (event.outcome != defender_wins) {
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
