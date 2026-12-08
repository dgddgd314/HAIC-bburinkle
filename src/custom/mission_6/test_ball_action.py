"""접촉 직전 감속과 장애물·리스폰 중 보행 지속을 방지하는 회귀 검사."""
import math
import threading
import unittest
from unittest.mock import Mock, patch

from custom.mission_6.ball_action import WalkingPush, drive_line, recover_wall
from custom.navigation.nav import GridMap, Navigator


class ContactTests(unittest.TestCase):
    def test_wall_route_keeps_clearance_for_observed_lateral_drift(self):
        """벽 쪽 7.4cm 편차가 있어도 회수 구간의 안전 경계를 넘지 않아야 한다."""
        nav = Navigator(Mock())
        with patch.object(nav, "go_to", return_value=True), \
             patch.object(nav, "turn_to", return_value=True), \
             patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
            self.assertTrue(recover_wall(nav, (5.722, 4.732)))
        walker, stance = drive.call_args_list[0].args[:2]
        self.assertTrue(walker.grid.free(*walker.grid.to_cell(stance[0] - 0.074, stance[1])))

    def test_wall_tracking_corrects_both_sides_of_the_fixed_line(self):
        """접근 오차가 있어도 비스듬한 새 선을 만들지 않고 벽 평행선으로 복귀한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.side_effect = [(5.8, 4, 0), (5.8, 4, 0), (5.65, 4.5, 0), (5.69, 5.39, 0)]
        with patch('custom.mission_6.ball_action.time.sleep'):
            self.assertTrue(drive_line(nav, (5.69, 5.4), 0, 0.35,
                                       min_correction=0.3, origin=(5.69, 4)))
        commands = [call.args for call in nav.m.cmd_vel.call_args_list]
        self.assertLessEqual(commands[0][0], -0.15)
        self.assertGreaterEqual(commands[1][0], 0.15)

    def test_shot_stops_the_robot_before_the_keeper_corridor(self):
        """공을 보낸 뒤 골키퍼가 돌아올 구역에 발을 남기지 않도록 끝점을 제한한다."""
        for y in (3.0, 3.2, 3.37, 3.5):
            with patch('custom.mission_6.ball_action.drive_line', return_value=True) as drive:
                WalkingPush().cross(Mock(), (8.0, y), (0.0, -1.0))
                end = drive.call_args.args[1]
                self.assertGreaterEqual(end[1], 3.35 - 1e-9)

    def test_contact_keeps_speed_until_the_endpoint(self):
        """공을 치기 직전에도 지정 속도를 유지하고 끝점을 지나면 정지한다."""
        nav = Mock(grid=GridMap(), interrupted=None)
        nav.pose.side_effect = [(8, 4, -math.pi / 2), (8, 3.8, -math.pi / 2),
                                (8, 3.3, -math.pi / 2), (8, 3.19, -math.pi / 2)]
        with patch('custom.mission_6.ball_action.time.sleep'):
            self.assertTrue(drive_line(nav, (8, 3.2), -math.pi / 2, 0.8))
        velocities = [call.args for call in nav.m.cmd_vel.call_args_list]
        self.assertEqual(len(velocities), 2)
        for vx, vy, wz in velocities:
            self.assertAlmostEqual(vx, 0.4)  # walk_fast 입력 배율 2
            self.assertAlmostEqual(vy, 0)
            self.assertAlmostEqual(wz, 0)
        nav.m.stop.assert_called_once()

    def test_blocked_contact_never_starts(self):
        """벽을 가로지르는 접촉 경로에는 속도 명령을 보내지 않는다."""
        nav = Mock(grid=GridMap(), interrupted=None)
        nav.pose.return_value = (6.5, 5, math.pi)
        self.assertFalse(drive_line(nav, (5.5, 5), math.pi, 0.4))
        nav.m.cmd_vel.assert_not_called()

    def test_respawn_interrupt_stops_contact(self):
        """리스폰 알림이 오면 예전 공 위치를 향한 접촉을 중단한다."""
        interrupted = threading.Event()
        interrupted.set()
        nav = Mock(grid=GridMap(), interrupted=interrupted)
        nav.pose.return_value = (8, 4, -math.pi / 2)
        self.assertFalse(drive_line(nav, (8, 3.2), -math.pi / 2, 0.8))
        nav.m.cmd_vel.assert_not_called()
        nav.m.stop.assert_called_once()


if __name__ == '__main__':
    unittest.main()
