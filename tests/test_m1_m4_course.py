"""Check the practice route against the official floor geometry, outside submission code."""
from itertools import permutations
import unittest

import numpy as np

from custom.mission_3.mission_3 import ENTRY_PRE, cone_departure, course_route
from custom.navigation.nav import GridMap
from custom.perception.cones import CONE_SLOTS, goal_for
from ros2_bridge.tools.cliff_course import GAP_WIDTHS, pieces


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

    def test_entire_route_has_floor_for_every_gap_order(self):
        """공식 120개 순열에서 실내 보행선과 좌우 12 cm가 모두 바닥인지 확인한다."""
        points = np.array([point for point, _ in course_route()])
        # The corridor past x=13 is outside the floor pieces built for the cliff room.
        points[-1, 0] = 12.85
        lines = [a + np.linspace(0, 1, 150)[:, None] * (b - a)
                 for a, b in zip(points, points[1:])]
        line = np.concatenate(lines)
        xy = np.concatenate([line + [dx, dy] for dx in (-0.12, 0.12) for dy in (-0.12, 0.12)])
        for order in permutations(GAP_WIDTHS):
            supported = np.zeros(len(xy), dtype=bool)
            for _, (left, right, bottom, top), _ in pieces(order):
                supported |= ((left <= xy[:, 0]) & (xy[:, 0] <= right)
                              & (bottom <= xy[:, 1]) & (xy[:, 1] <= top))
            self.assertTrue(supported.all(), order)
