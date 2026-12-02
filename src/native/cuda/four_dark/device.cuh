#pragma once

inline constexpr int cells = 129;
inline constexpr int seats = 4;
inline constexpr int kinds = 12;
inline constexpr int history_capacity = 64;
inline constexpr int no_cell = 255;

namespace legal_detail {
inline constexpr int camp = 1;
inline constexpr int headquarters = 2;
} // namespace legal_detail

#include "../board.cuh"

struct DeviceGame {
  unsigned char owner[cells], kind[cells], moved[cells], known_engineer[cells];
  unsigned short support[seats][cells];
  unsigned char remaining[seats][seats][kinds];
  unsigned char alive[seats], revealed_flags[seats], turn, first, done;
  int winner, ply, quiet_plies;
  DeviceEvent events[history_capacity];
};
