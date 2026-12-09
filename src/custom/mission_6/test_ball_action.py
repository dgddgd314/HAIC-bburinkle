"""접촉 직전 감속과 장애물·리스폰 중 보행 지속을 방지하는 회귀 검사."""
import math
import threading
import unittest
from unittest.mock import Mock, patch

from custom.mission_6.ball_action import WalkingPush, drive_line, escape_wall_boundary, recover_wall, recover_wall_kick
from custom.navigation.nav import GridMap, Navigator


class ContactTests(unittest.TestCase):
    def test_north_corner_selects_the_side_with_preparation_room(self):
        """북서 구석에서 옆 벽을 가로지르는 대칭 스캔이나 막힌 준비 방향을 피한다."""
        grid = GridMap(cell=0.02)
        for ball in ((6.37, 9.60), (6.25, 9.65)):
            nav = Navigator(Mock())
            with patch.object(nav, 'go_to', return_value=True) as go, \
                 patch.object(nav, 'turn_to', return_value=True) as turn, \
                 patch.object(nav, 'settle'), \
                 patch('custom.mission_6.ball_action.drive_line', return_value=True) as drive:
                self.assertTrue(recover_wall(nav, ball))
            stage = go.call_args_list[0].args
            self.assertGreater(stage[0], ball[0])
            self.assertGreaterEqual(grid.clear[grid.to_cell(*stage)], 0.55)
            self.assertEqual(turn.call_args_list[0].args[0], -math.pi / 2)
            self.assertLess(drive.call_args_list[2].args[1][1], ball[1])

    def test_north_boundary_escape_moves_only_south_without_turning(self):
        """북쪽 경계 직후에는 벽 평행 보행을 반복하지 않고 남쪽 안쪽으로만 복귀한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.12
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.side_effect = [(8.75, 10.345, -math.pi / 2), (8.75, 9.995, -math.pi / 2)]
        with patch('custom.mission_6.ball_action.drive_line', return_value=True) as drive:
            self.assertTrue(escape_wall_boundary(nav, -1, -math.pi / 2, axis=1))
        self.assertEqual(drive.call_args.args[1][0], 8.75)
        self.assertLess(drive.call_args.args[1][1], 10.345)
        self.assertEqual(drive.call_args.args[2], -math.pi / 2)

    def test_recovered_wall_pose_needs_no_extra_escape_command(self):
        """실패 직후 새 위치가 원래 경계 안으로 갱신되면 추가 탈출 보행을 생략한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.return_value = (5.66, 9.04, 0)
        with patch("custom.mission_6.ball_action.drive_line") as drive:
            self.assertTrue(escape_wall_boundary(nav, 1, 0))
        drive.assert_not_called()

    def test_wall_boundary_escape_moves_only_inward_and_preserves_the_tracking_grid(self):
        """경계 한 셀 밖에서는 안쪽 탈출만 허용하고 원래 추종 경계를 넓히지 않는다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        start = (5.614, 9.044, 0)
        nav.pose.side_effect = [start, (5.964, 9.044, 0)]
        with patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
            self.assertTrue(escape_wall_boundary(nav, 1, 0))
        escaped_nav, end = drive.call_args.args[:2]
        self.assertGreater(end[0], start[0])
        self.assertEqual(end[1], start[1])
        self.assertTrue(escaped_nav.grid.segment_free(*start[:2], *end))
        self.assertFalse(grid.free(*grid.to_cell(*start[:2])))

    def test_wall_boundary_escape_rejects_deeper_or_misaligned_poses(self):
        """벽 안쪽으로 더 벗어났거나 방향이 틀어졌으면 탈출 보행도 보내지 않는다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        for pose in ((5.58, 9.04, 0), (5.614, 9.04, math.pi / 2)):
            nav = Mock(grid=grid, interrupted=None)
            nav.pose.return_value = pose
            with patch("custom.mission_6.ball_action.drive_line") as drive:
                self.assertFalse(escape_wall_boundary(nav, 1, 0))
            drive.assert_not_called()

    def test_north_corner_preparation_leaves_room_for_turning_and_walking(self):
        """구석에서 회수 준비 간격을 줄여 위 벽과 몸 사이에 여유를 남긴다."""
        fine = GridMap(cell=0.02)
        for ball in ((5.84, 9.46),):
            nav = Navigator(Mock())
            with patch.object(nav, "go_to", return_value=True) as go, \
                 patch.object(nav, "turn_to", return_value=True), \
                 patch.object(nav, "settle"), \
                 patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
                self.assertTrue(recover_wall(nav, ball))
            staging = go.call_args_list[0].args
            r, c = fine.to_cell(*staging)
            self.assertGreaterEqual(fine.clear[r, c], 0.55)
            stance = drive.call_args_list[0].args[1]
            self.assertGreater(stance[1], ball[1])
            self.assertLess(stance[1] - ball[1], 0.7)

    def test_north_wall_recovery_faces_south_and_leaves_the_ball_toward_the_goal(self):
        """북쪽 벽의 양쪽 공은 옆 벽 회수 대신 남향 정렬·탈출을 선택한다."""
        grid = GridMap(cell=0.02)
        for ball in ((7.456, 9.498), (8.63, 9.77), (10.0, 9.77)):
            nav = Navigator(Mock())
            with patch.object(nav, 'go_to', return_value=True) as go, \
                 patch.object(nav, 'turn_to', return_value=True) as turn, \
                 patch.object(nav, 'settle'), \
                 patch('custom.mission_6.ball_action.drive_line', return_value=True) as drive:
                self.assertTrue(recover_wall(nav, ball))
            self.assertEqual(turn.call_args_list[0].args[0], -math.pi / 2)
            stance = drive.call_args_list[0].args[1]
            self.assertGreater(stance[1], ball[1])
            # 접근과 옆걸음 뒤의 밀림을 포함해 벽보다 공 가까이에서 준비한다.
            self.assertGreaterEqual(grid.clear[grid.to_cell(*stance)], 0.30)
            self.assertLessEqual(stance[1] - ball[1], 0.30 + 1e-9)
            self.assertGreaterEqual(grid.clear[grid.to_cell(*go.call_args_list[0].args)], 0.55)
            self.assertLess(drive.call_args_list[2].args[1][1], ball[1])

    def test_wall_recovery_reverses_before_the_north_corner(self):
        """북쪽에 공의 굴림 여유가 없으면 남쪽으로 훑어 구석에 몰지 않는다."""
        nav = Navigator(Mock())
        ball = (5.722, 9.46)
        with patch.object(nav, "go_to", return_value=True), \
             patch.object(nav, "turn_to", return_value=True), \
             patch.object(nav, "settle"), \
             patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
            self.assertTrue(recover_wall(nav, ball))
        stance = drive.call_args_list[0].args[1]
        end = drive.call_args_list[1].args[1]
        self.assertGreater(stance[1], ball[1])
        self.assertLess(end[1], ball[1])

    def test_contact_rechecks_initial_wall_pose_before_rejecting_segment(self):
        """접촉 시작 직전의 일시적 경계 이탈도 정지 관측으로 확인한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.side_effect = [(5.618, 4, 0), (5.71, 4, 0),
                                (5.71, 4.2, 0), (5.71, 4.80, 0)]
        with patch("custom.mission_6.ball_action.time.sleep"):
            self.assertTrue(drive_line(nav, (5.71, 4.8), 0, 0.35))
        nav.settle.assert_called_once_with(1.0)
        self.assertEqual(nav.m.cmd_vel.call_count, 1)

    def test_contact_rechecks_transient_wall_pose_without_moving_outside(self):
        """벽 쪽 위치 추정이 순간적으로 벗어나면 먼저 정지하고 새 관측을 확인한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.side_effect = [(5.71, 4, 0), (5.618, 4.58, 0),
                                (5.71, 4.58, 0), (5.71, 4.80, 0)]
        with patch("custom.mission_6.ball_action.time.sleep"):
            self.assertTrue(drive_line(nav, (5.71, 4.8), 0, 0.35))
        nav.settle.assert_called_once_with(1.0)
        self.assertEqual(nav.m.cmd_vel.call_count, 1)

    def test_contact_does_not_continue_with_persistently_blocked_pose(self):
        """정지 후에도 위치가 막힌 셀이면 추가 보행 없이 실패한다."""
        grid = GridMap(cell=0.02)
        grid.blocked &= grid.clear < 0.08
        nav = Mock(grid=grid, interrupted=None)
        nav.pose.side_effect = [(5.71, 4, 0), (5.618, 4.58, 0), (5.618, 4.58, 0)]
        self.assertFalse(drive_line(nav, (5.71, 4.8), 0, 0.35))
        nav.m.cmd_vel.assert_not_called()

    def test_completed_wall_contact_allows_visual_search_after_view_turn_failure(self):
        """회수와 탈출을 마쳤으면 관측 방향 회전 실패는 후속 탐색으로 넘긴다."""
        nav = Navigator(Mock())
        with patch.object(nav, "go_to", return_value=True), \
             patch.object(nav, "turn_to", side_effect=[True, False]), \
             patch.object(nav, "settle"), \
             patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
            self.assertTrue(recover_wall(nav, (5.722, 4.732)))
        self.assertEqual(drive.call_count, 3)

    def test_learned_wall_contact_keeps_body_inside_and_wall_on_right(self):
        """양쪽 벽에서 몸은 경기장 안쪽에 두고 벽 쪽 오른발로 접촉한다."""
        for ball, inward in (((5.722, 4.732), 1), ((12.778, 4.732), -1)):
            mission = Mock()
            mission.pose.return_value = (ball[0] + inward * 0.18,
                                         ball[1] + inward * 0.35, -inward * math.pi / 2)
            nav = Navigator(mission)
            kick = Mock()
            kick.execute_aligned.return_value = True
            with patch.object(nav, "go_to", return_value=True), \
                 patch.object(nav, "turn_to", return_value=True), \
                 patch.object(nav, "settle"), \
                 patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
                self.assertTrue(recover_wall_kick(nav, ball, kick))
            _, target, heading = drive.call_args_list[0].args[:3]
            self.assertGreater(inward * (target[0] - ball[0]), 0.06)
            self.assertAlmostEqual(heading, -inward * math.pi / 2)
            kick.execute_aligned.assert_called_once_with(nav, ball)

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
                end = drive.call_args_list[0].args[1]
                self.assertGreaterEqual(end[1], 3.8 - 1e-9)
                self.assertLessEqual(end[1], y + 0.8)
                self.assertGreaterEqual(end[0] - 8.0, 0.08)
                self.assertLessEqual(end[0] - 8.0, 0.16)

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
