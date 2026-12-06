#pragma once

inline constexpr int cells = 60;
inline constexpr int seats = 2;
inline constexpr int kinds = 12;
inline constexpr int history_capacity = 64;
inline constexpr int repetition_capacity = 1024;
inline constexpr int no_cell = 255;

namespace legal_detail {
inline constexpr int camp = 2;
inline constexpr int headquarters = 3;
} // namespace legal_detail

#include "../../engine/two_dark/draw_rules.hpp"
#include "../board.cuh"
using DeviceBoard = BoardTopology;
using junqi::twodark::RepetitionRule;

struct DeviceGame {
  unsigned char owner[cells], kind[cells], moved[cells], known_engineer[cells];
  unsigned short support[seats][cells];
  unsigned char remaining[seats][seats][kinds];
  unsigned char alive[seats], revealed_flags[seats], turn, first, done;
  int winner, ply, quiet_plies;
  RepetitionRule repetition_mode;
  int no_combat_limit, ply_limit;
  junqi::twodark::TwoSquareTrail trails[seats];
  DeviceEvent events[history_capacity];
  unsigned long long repetition_keys[repetition_capacity];
  unsigned short repetition_values[repetition_capacity];
  unsigned short repetition_size;
};
