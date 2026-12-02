#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define JUNQI_SUPPORT_HD __host__ __device__
#else
#define JUNQI_SUPPORT_HD
#endif

namespace junqi::support_rules {

inline constexpr unsigned kind_count = 12;
inline constexpr auto all_kinds = std::uint16_t((1u << kind_count) - 1);
inline constexpr auto flag_bit = std::uint16_t(1u << (kind_count - 1));

JUNQI_SUPPORT_HD inline constexpr bool singleton(std::uint16_t mask) {
  return mask != 0 && (mask & (mask - 1u)) == 0;
}

// 调用方只在掩码非空时取第一个候选。
JUNQI_SUPPORT_HD inline unsigned first_kind(std::uint16_t mask) {
#if defined(__CUDA_ARCH__)
  return __ffs(static_cast<int>(mask)) - 1;
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(static_cast<unsigned>(mask));
#else
  unsigned kind = 0;
  while ((mask & 1u) == 0) {
    mask >>= 1;
    ++kind;
  }
  return kind;
#endif
}

// 库存只约束确定身份和实际出现的二种候选集合。每次修改都删除候选，
// 不枚举可能的棋子身份分配。CPU 和 CUDA 使用同一传播过程。
JUNQI_SUPPORT_HD inline bool constrain_inventory(std::uint16_t *support,
                                                 const std::uint8_t *occupied, unsigned count,
                                                 const std::uint8_t *remaining) {
  for (;;) {
    unsigned used[kind_count]{};
    for (unsigned i = 0; i < count; ++i) {
      const auto mask = support[occupied[i]];
      if (singleton(mask)) {
        ++used[first_kind(mask)];
      }
    }
    std::uint16_t available = all_kinds;
    for (unsigned kind = 0; kind < kind_count; ++kind) {
      if (used[kind] > remaining[kind]) {
        return false;
      }
      if (used[kind] == remaining[kind]) {
        available &= ~(1u << kind);
      }
    }
    bool changed = false;
    for (unsigned i = 0; i < count; ++i) {
      auto &mask = support[occupied[i]];
      const auto next = singleton(mask) ? mask : std::uint16_t(mask & available);
      if (next == 0) {
        return false;
      }
      changed |= next != mask;
      mask = next;
    }
    if (changed) {
      continue;
    }

    for (unsigned i = 0; i < count && !changed; ++i) {
      const auto pair = support[occupied[i]];
      const auto upper_bit = std::uint16_t(pair & (pair - 1u));
      if (!singleton(upper_bit)) {
        continue;
      }
      const auto lower = first_kind(std::uint16_t(pair ^ upper_bit));
      const auto upper = first_kind(upper_bit);
      const unsigned capacity = remaining[lower] - used[lower] + remaining[upper] - used[upper];
      unsigned members = 0;
      for (unsigned j = 0; j < count; ++j) {
        members += support[occupied[j]] == pair;
      }
      if (members > capacity) {
        return false;
      }
      if (members != capacity) {
        continue;
      }
      for (unsigned j = 0; j < count; ++j) {
        auto &mask = support[occupied[j]];
        if (mask != pair && !singleton(mask)) {
          changed |= (mask & pair) != 0;
          mask &= ~pair;
          if (mask == 0) {
            return false;
          }
        }
      }
    }
    if (!changed) {
      return true;
    }
  }
}

JUNQI_SUPPORT_HD inline bool propagate_inventory(std::uint16_t *support,
                                                 const std::uint8_t *occupied, unsigned count,
                                                 const std::uint8_t *remaining, bool active) {
  if (!constrain_inventory(support, occupied, count, remaining)) {
    return false;
  }
  if (active) {
    unsigned candidates = 0;
    unsigned flag_cell = 0;
    for (unsigned i = 0; i < count; ++i) {
      if (support[occupied[i]] & flag_bit) {
        flag_cell = occupied[i];
        ++candidates;
      }
    }
    if (candidates == 1 && support[flag_cell] != flag_bit) {
      support[flag_cell] = flag_bit;
      return constrain_inventory(support, occupied, count, remaining);
    }
  }
  return true;
}

} // namespace junqi::support_rules

#undef JUNQI_SUPPORT_HD
