#pragma once

inline constexpr int cells = 60;
inline constexpr int seats = 2;
inline constexpr int kinds = 12;
inline constexpr int history_capacity = 64;
inline constexpr int repetition_capacity = 1024;
inline constexpr int no_cell = 255;

struct DeviceBoard {
  unsigned char terrain[cells];
  short x[cells], y[cells];
  unsigned char rotation[seats][cells], deployment[seats][25];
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
  unsigned short support[seats][cells];
  unsigned char remaining[seats][seats][kinds];
  unsigned char alive[seats], revealed_flags[seats], turn, first, done;
  int winner, ply, quiet_plies;
  DeviceEvent events[history_capacity];
  unsigned long long repetition_keys[repetition_capacity];
  unsigned short repetition_values[repetition_capacity];
  unsigned short repetition_size;
};
