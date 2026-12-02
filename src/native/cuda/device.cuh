#pragma once

inline constexpr int cells = 129;
inline constexpr int seats = 4;
inline constexpr int history_capacity = 128;
inline constexpr int no_cell = 255;
inline constexpr int layout_size = 25;
inline constexpr int kind_count = 12;

struct DeviceBoard {
  unsigned char terrain[cells];
  short x[cells], y[cells];
  unsigned char rotation[seats][cells], deployment[seats][layout_size];
  unsigned char inventory[kind_count];
  int road_offsets[cells + 1], rail_offsets[cells + 1];
  int source_ray_offsets[cells + 1], ray_offsets[2049];
  unsigned char road[2048], rail[2048], ray_cells[16384];
};

struct DeviceEvent {
  unsigned char actor, src, dst, outcome, revealed_flags[seats], eliminated;
  int winner;
};

struct DeviceGame {
  unsigned char owner[cells], kind[cells], moved[cells], known_engineer[cells];
  unsigned char capture_counts[cells];
  unsigned short support[seats][cells];
  unsigned char remaining[seats][seats][kind_count];
  unsigned char movable_witness[seats];
  unsigned char alive[seats], revealed_flags[seats], turn, first, done;
  int winner, ply, quiet_plies;
  DeviceEvent events[history_capacity];
};
