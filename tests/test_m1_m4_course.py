"""Check the practice route against the official floor geometry, outside submission code."""
from itertools import permutations
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from custom.mission_3.mission_3 import BEFORE, ENTRY_PRE, JUMP_XS, PAST, WALK_X, Mission3, cone_departure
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

    def test_takeoff_remeasures_after_single_axis_correction(self):
        """Back off from a close edge with no yaw command, then use the settled pose."""
        m = Mock(respawns=0)
        yaw = -np.pi / 2
        settled = (12.25, 16.75, yaw)
        m.m_pose.side_effect = [(12.25, 16.58, yaw), settled]
        with patch("custom.mission_3.mission_3.send_cmd") as send:
            self.assertEqual(Mission3.place(m, *settled, tol_far=0.12), settled)
        self.assertTrue(send.called)
        for call in send.call_args_list:
            _, vx, vy, wz = call.args
            self.assertLess(vx, 0.0)
            self.assertAlmostEqual(vy, 0.0)
            self.assertEqual(wz, 0.0)
        m.nav.settle.assert_called_once_with(0.8)

    def test_jump_landings_and_bypass_have_floor_for_every_gap_order(self):
        """120개 순열에서 추정 순서로 계산한 도약 경계와 보행 구간을 공식 지형과 대조한다."""
        for order in permutations(GAP_WIDTHS):
            bands = gap_bands(order)
            jumps = Mission3.course(SimpleNamespace(order=order))
            self.assertEqual(len(jumps), 3)
            lines = []
            for (far, near, width), (actual_far, actual_near), x in zip(jumps, bands[::2], JUMP_XS):
                self.assertAlmostEqual(near, actual_near)
                self.assertAlmostEqual(far, actual_far)
                self.assertAlmostEqual(width, actual_near - actual_far)
                lines.extend([(x, near + BEFORE), (x, far - PAST)])
            for first, following in zip(jumps, jumps[1:]):
                lines.extend((WALK_X, y) for y in np.linspace(first[0] - PAST, following[1] + BEFORE, 70))
            xy = np.concatenate([np.array(lines) + [dx, dy] for dx in (-0.12, 0.12) for dy in (-0.12, 0.12)])
            supported = np.zeros(len(xy), dtype=bool)
            for _, (left, right, bottom, top), _ in pieces(order):
                supported |= ((left <= xy[:, 0]) & (xy[:, 0] <= right)
                              & (bottom <= xy[:, 1]) & (xy[:, 1] <= top))
            self.assertTrue(supported.all(), order)
