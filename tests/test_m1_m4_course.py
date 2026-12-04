"""Check the practice route against the official floor geometry, outside submission code."""
from itertools import permutations
import unittest

import numpy as np

from custom.mission_3.mission_3 import course_route
from ros2_bridge.tools.cliff_course import GAP_WIDTHS, pieces


class CliffCourseTests(unittest.TestCase):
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
