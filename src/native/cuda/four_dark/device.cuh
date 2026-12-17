#pragma once

inline constexpr int cells = 129;
inline constexpr int seats = 4;
inline constexpr int kinds = 12;
inline constexpr int history_capacity = 256;
inline constexpr int no_cell = 255;

namespace legal_detail {
inline constexpr int camp = 1;
inline constexpr int headquarters = 2;
} // namespace legal_detail

#include "../board.cuh"

inline constexpr int layout_size = 25;
inline constexpr int kind_count = kinds;
struct DeviceBoard : BoardTopology {
  unsigned char inventory[kinds];
};

struct DeviceGame {
  static constexpr int pass_limit = 5;
  unsigned char owner[cells], kind[cells], moved[cells], known_engineer[cells];
  unsigned char capture_counts[cells], movable_witness[seats];
  unsigned short support[seats][cells];
  unsigned char remaining[seats][seats][kinds];
  unsigned char alive[seats], revealed_flags[seats], turn, first, done;
  // 轮转方向：负值逆时针，其余顺时针。零初始化的状态与旧入口都落在顺时针一侧。
  signed char direction;
  int winner, ply, quiet_plies;
  DeviceEvent events[history_capacity];
  unsigned char allow_pass, passes[seats];
};
