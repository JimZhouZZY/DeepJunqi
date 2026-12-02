"""四暗策略视角与物理镜像棋局的对照。"""

import json
from pathlib import Path

import numpy as np
import pytest

from junqi import CELLS, SEATS, Outcome, board, judge, rail_paths
from junqi.agent import four_dark_policy_inputs


def physical_reflection(topology, quarter_turns):
  coordinates = topology["coordinates"]
  cell_at = {tuple(point): index for index, point in enumerate(coordinates)}
  span = coordinates[:, 0].min() + coordinates[:, 0].max()
  reflected = [cell_at[(span - x, y)] for x, y in coordinates]
  return topology["rotations"][quarter_turns, reflected].astype(np.int64)


def map_actions(actions, cells):
  return cells[actions // CELLS] * CELLS + cells[actions % CELLS]


def test_physical_reflections_preserve_four_dark_board():
  topology = board()
  rays = rail_paths()
  for quarter_turns in range(SEATS):
    cells = physical_reflection(topology, quarter_turns)
    np.testing.assert_array_equal(cells[cells], np.arange(CELLS))
    np.testing.assert_array_equal(topology["terrain"][cells], topology["terrain"])
    for name in ("road_edges", "rail_edges"):
      edges = topology[name]
      assert {tuple(sorted(edge)) for edge in cells[edges]} == {
        tuple(sorted(edge)) for edge in edges
      }
    for source, paths in enumerate(rays):
      expected_paths = {tuple(path[path < CELLS]) for path in rays[cells[source]]}
      assert {tuple(cells[path[path < CELLS]]) for path in paths} == expected_paths
    for seat, deployment in enumerate(topology["deployment_cells"]):
      target_seat = (quarter_turns - seat) % SEATS
      assert set(cells[deployment]) == set(topology["deployment_cells"][target_seat])


@pytest.mark.parametrize("standard_rules", (False, True))
def test_policy_inputs_match_a_mirrored_clockwise_replay(standard_rules):
  path = Path(__file__).with_name("fixtures") / "flag-capture-inventory.json"
  record = json.loads(path.read_text(encoding="utf-8"))
  topology = board()
  # 奇数次旋转后的物理镜像还会交换绝对队伍，策略坐标仍始终以本席为 0。
  cells = physical_reflection(topology, 1)
  seats = (1 - np.arange(SEATS)) % SEATS
  deployment = topology["deployment_cells"]
  reflected_layouts = np.empty_like(record["layouts"])
  for seat, layout in enumerate(record["layouts"]):
    target_slots = {cell: index for index, cell in enumerate(deployment[seats[seat]])}
    for square, kind in zip(deployment[seat], layout, strict=True):
      reflected_layouts[seats[seat], target_slots[cells[square]]] = kind

  settings = dict(immediate_no_move_elimination=standard_rules, last_flag_draw=standard_rules)
  clockwise = judge.game_from_layouts(record["layouts"], first=record["first"], **settings)
  counterclockwise = judge.game_from_layouts(
    reflected_layouts, first=int(seats[record["first"]]), direction=-1, **settings
  )

  seen_seats, seen_outcomes = set(), set()
  reveals_flag = eliminates_seat = captures = False
  history_length = 64
  for action in record["actions"]:
    assert counterclockwise.turn == seats[clockwise.turn]
    seen_seats.add(counterclockwise.turn)
    expected_obs = clockwise.observe(history_limit=history_length, canonical=True)
    expected_actions = clockwise.legal_actions(canonical=True)
    direct_obs, direct_actions, direct_original = four_dark_policy_inputs(clockwise, history_length)
    mirrored_obs, mirrored_actions, original_actions = four_dark_policy_inputs(
      counterclockwise, history_length
    )
    assert direct_obs.keys() == mirrored_obs.keys() == expected_obs.keys()
    for name, expected in expected_obs.items():
      assert direct_obs[name].dtype == mirrored_obs[name].dtype == expected.dtype
      np.testing.assert_array_equal(direct_obs[name], expected, err_msg=name)
      np.testing.assert_array_equal(mirrored_obs[name], expected, err_msg=name)
    np.testing.assert_array_equal(direct_actions, expected_actions)
    np.testing.assert_array_equal(direct_original, expected_actions)
    np.testing.assert_array_equal(mirrored_actions, expected_actions)
    np.testing.assert_array_equal(
      np.sort(original_actions), counterclockwise.legal_actions(canonical=True)
    )
    # 从本席原始规范坐标回到绝对棋盘，物理镜像后再以顺时针局的本席为北。
    rotations = topology["rotations"]
    counterpart = rotations[-clockwise.turn, cells[rotations[counterclockwise.turn]]]
    np.testing.assert_array_equal(map_actions(original_actions, counterpart), mirrored_actions)

    clockwise.step(action)
    counterclockwise.step(int(map_actions(action, cells)))
    latest = clockwise.observe(history_limit=1, canonical=True)
    event = latest["history"][0]
    seen_outcomes.add(event[3])
    reveals_flag |= bool((event[4:8] >= 0).any())
    eliminates_seat |= bool(event[8])
    captures |= bool((latest["capture_counts"] > 1).any())

  assert clockwise.done and counterclockwise.done
  assert counterclockwise.winner == 1 - clockwise.winner
  assert seen_seats == set(range(SEATS)) and seen_outcomes == set(Outcome)
  assert reveals_flag and eliminates_seat and captures
