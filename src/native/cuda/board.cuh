#pragma once

// 席数和格数由各玩法的 device.cuh 给出，与 CPU 导出的内存布局保持一致。
struct BoardTopology {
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
