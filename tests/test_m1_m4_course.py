"""Check the practice route against the official floor geometry, outside submission code."""
from itertools import permutations
import unittest

import numpy as np

from custom.mission_3.gap_vision import MIDDLE_GAPS
from custom.mission_3.mission_3 import BEFORE, EAST_LANE, ENTRY_PRE, JUMP_X, OUTER_JUMPS, SCAN_Y, cone_departure
from custom.navigation.nav import GridMap
from custom.perception.cones import CONE_SLOTS, goal_for
from ros2_bridge.tools.cliff_course import GAP_WIDTHS, gap_bands, pieces


class CliffCourseTests(unittest.TestCase):
    def test_cone_exit_rejoins_from_recorded_m2_finish(self):
        """실패 좌표에서 원래 경로가 막히고 이탈점에서 다시 연결되는지 확인한다."""
        grid = GridMap()
        start = (15.55, 24.26)
        self.assertFalse(grid.segment_free(*start, *grid.plan(start, ENTRY_PRE)[1]))
        for slot in CONE_SLOTS:
            gx, gy = goal_for(slot)
            for dx in (-0.24, 0.05, 0.24):
                for dy in (-0.24, 0.21, 0.24):
                    x, y = gx + dx, gy + dy
                    departure = cone_departure(x, y)
                    self.assertEqual(departure[0], x)
                    clearances = [grid.clear[grid.to_cell(x, sy)]
                                  for sy in np.linspace(y, departure[1], 50)]
                    self.assertTrue(np.all(np.diff(clearances) >= -1e-6))
                    path = grid.plan(departure, ENTRY_PRE)
                    self.assertTrue(grid.segment_free(*departure, *path[1]))
        self.assertIsNone(cone_departure(12.93, 8.52))

    def test_jump_landings_and_bypass_have_floor_for_every_gap_order(self):
        """120개 순열에서 세 이착륙 지점, 관측 위치와 두 보행 구간을 확인한다."""
        for order in permutations(GAP_WIDTHS):
            bands = gap_bands(order)
            south, north = bands[2]
            self.assertIn((south, north), MIDDLE_GAPS)
            jumps = (OUTER_JUMPS[0], (3, north, south, 0.45, 0.17), OUTER_JUMPS[1])
            lines = []
            for gap, near, far, margin, _ in jumps:
                actual_far, actual_near = bands[gap - 1]
                self.assertGreaterEqual(near, actual_near)
                self.assertLessEqual(far, actual_far)
                lines.extend([(JUMP_X, near + BEFORE), (JUMP_X, far - margin)])
            for first, following in zip(jumps, jumps[1:]):
                lines.extend((EAST_LANE, y) for y in np.linspace(first[2] - first[3], following[1] + BEFORE, 70))
            lines.extend((EAST_LANE, y) for y in SCAN_Y)
            xy = np.concatenate([np.array(lines) + [dx, dy] for dx in (-0.12, 0.12) for dy in (-0.12, 0.12)])
            supported = np.zeros(len(xy), dtype=bool)
            for _, (left, right, bottom, top), _ in pieces(order):
                supported |= ((left <= xy[:, 0]) & (xy[:, 0] <= right)
                              & (bottom <= xy[:, 1]) & (xy[:, 1] <= top))
            self.assertTrue(supported.all(), order)
