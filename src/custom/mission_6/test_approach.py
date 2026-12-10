"""Regression for an observation stance whose stop tolerance crossed the wall margin."""
import math
import itertools
import threading
from pathlib import Path
import numpy as np
import unittest
from unittest.mock import Mock, patch

from custom.mission_6.walking_mission import BallNavigator, Mission6, approach, approach_goal_view, camera_pitch_correction, contact_plan, keeper_peak, retreat, KEEPER_PERIOD
from custom.mission_6.ball_vision import locate_ball
from custom.mission_6.learned_kick import LearnedKick
from custom.mission_6.ball_action import WalkingPush
from custom.navigation.nav import GridMap, Navigator


class ApproachTests(unittest.TestCase):
    def test_second_goal_view_keeps_robot_on_goal_side(self):
        """골 안의 공을 재확인할 때에도 골키퍼 통로 밖에서 공을 향한다."""
        nav = Mock()
        nav.grid = GridMap()
        nav.pose.return_value = (10.1, 1.65, -math.pi / 2)
        ball = (10.08, 0.72)
        self.assertTrue(approach_goal_view(nav, ball, behind_keeper=True))
        x, y = nav.go_to.call_args.args
        self.assertLess(y, 2.0)
        self.assertGreater(math.dist((x, y), ball), 1.5)
        self.assertAlmostEqual(nav.turn_to.call_args.args[0], math.atan2(ball[1] - y, ball[0] - x))

    def test_goal_line_push_takes_short_path_inside_posts(self):
        """양쪽 골선 앞에서 보행 마무리는 통로를 비스듬하게 횡단하지 않는다."""
        push = WalkingPush()
        for x, lane in [(7.7, 8.0), (10.1, 10.5)]:
            self.assertEqual(contact_plan((x, 2.05), push, push, lane), (push, (0.0, -1.0)))
            finisher = object()
            self.assertIs(contact_plan((x, 2.05), push, finisher, lane)[0], finisher)

    def test_keeper_does_not_launch_in_a_missed_window(self):
        """영상보다 현재 시계가 앞서거나 시작 시점을 놓치면 다음 왕복까지 기다린다."""
        mission, nav = Mock(), Mock()
        mission.reset.is_set.return_value = False
        mission.observe.side_effect = [(90 + i * 0.4, 9.25) for i in range(20)]
        mission.get_clock().now.side_effect = [Mock(nanoseconds=int(t * 1e9))
                                               for t in (100, 103.77, 106.02)]
        delay = 1.7 + (3.35 - 2.4) / 1.1
        with patch('custom.mission_6.walking_mission.keeper_peak', return_value=91 + delay - 1.5):
            self.assertTrue(Mission6.wait_for_keeper(mission, nav, (8.0, 3.35), (0.0, -1.0)))
        messages = [call.args[0] for call in mission.log.call_args_list]
        self.assertTrue(any('window missed' in s for s in messages))
        self.assertEqual(messages[-1], '[M6] Keeper timed start: t=106.02')

    def test_interior_stance_does_not_accept_unresolved_stopping_drift(self):
        """벽에서 먼 준비점도 정지 후 공 관측 거리를 벗어나면 접촉을 시작하지 않는다."""
        nav = Mock(grid=GridMap())
        nav.pose.return_value = (10.0, 6.5, math.pi)
        nav.follow.return_value = nav.turn_to.return_value = True
        nav.stop_at.return_value = 0.30
        ball, direction = (8.22, 3.88), (0.0, -1.0)
        self.assertIsNone(approach(nav, ball, direction, 2.1))
        nav.stop_at.return_value = 0.05
        self.assertIsNotNone(approach(nav, ball, direction, 2.1))

    def test_sub_step_side_errors_keep_advancing_toward_the_goal(self):
        """한 번 밀기보다 작은 가로 오차에서는 좌우 왕복 대신 골대로 계속 전진한다."""
        push = object()
        for ball, lane in (((9.98, 3.95), 10.5), ((8.6, 4.0), 8.0), ((7.3, 5.9), 8.0)):
            _, direction = contact_plan(ball, push, push, lane)
            self.assertLess(direction[1], -0.9)

    def test_near_wall_approach_checks_stopped_pose_after_turning(self):
        """준비점에 들어온 뒤 벽 쪽 밀림을 보정하지 못하면 접촉을 시작하지 않는다."""
        nav = Mock(grid=GridMap())
        nav.pose.return_value = (10.78, 8.5, math.pi)
        nav.follow.return_value = nav.turn_to.return_value = True
        nav.stop_at.return_value = 0.30
        self.assertIsNone(approach(nav, (8.38, 8.58), (0.0, -1.0), 2.1))
        nav.stop_at.assert_called_once()

    def test_goal_confirmation_moves_closer_without_entering_the_keeper_corridor(self):
        """골 뒤쪽 공도 가까운 공개 영상으로 확인하고 로봇은 골키퍼 통로 밖에 둔다."""
        nav = Mock(grid=GridMap())
        nav.go_to.return_value = nav.turn_to.return_value = True
        for ball in ((10.46, 0.77), (7.0, 1.0), (11.5, 1.8)):
            self.assertTrue(approach_goal_view(nav, ball))
            view = nav.go_to.call_args.args
            self.assertGreaterEqual(view[1], 4.0)
            self.assertLess(math.dist(view, ball), 3.5)
            self.assertGreaterEqual(nav.grid.clear[nav.grid.to_cell(*view)], 0.5)
            self.assertAlmostEqual(nav.turn_to.call_args.args[0], -math.pi / 2)

    def test_keeper_stage_leaves_a_step_before_the_early_contact_stop(self):
        """조기 정지 끝점에 이미 도착한 채 시작하지 않도록 보행 준비 거리를 둔다."""
        for y in (2.9, 3.17, 3.37, 3.49):
            nav = Mock()
            nav.go_to.return_value = False
            Mission6.wait_for_keeper(Mock(), nav, (8.0, y), (0.0, -1.0))
            stage = nav.go_to.call_args.args
            with patch("custom.mission_6.ball_action.drive_line", return_value=True) as drive:
                WalkingPush().cross(nav, (8.0, y), (0.0, -1.0))
            end = drive.call_args_list[0].args[1]
            self.assertGreaterEqual(stage[1] - end[1], 0.25 - 1e-9)

    def test_north_close_stance_keeps_posture_room_or_requests_recovery(self):
        """북쪽 공의 짧은 접근에서도 자세 보정 여유가 없는 지점은 선택하지 않는다."""
        nav = Mock(grid=GridMap())
        nav.pose.return_value = (7.38, 6.77, 0.0)
        nav.follow.return_value = True
        nav.turn_to.return_value = True
        nav.stop_at.return_value = 0.0
        stance = approach(nav, (7.4423, 9.3093), (0.487077, -0.873359), 2.1)
        if stance is None:
            nav.follow.assert_not_called()
        else:
            row, col = nav.grid.to_cell(*stance)
            self.assertGreaterEqual(nav.grid.clear[row, col], 0.55)

    def test_kick_alignment_measures_stopped_pose_before_accepting_target(self):
        """이동 중 목표에 들어와도 실제 정지 후 밀린 위치를 다시 보정한다."""
        kick = LearnedKick.__new__(LearnedKick)
        kick.m = Mock()
        nav = Mock(interrupted=threading.Event())
        poses = [(0.0, 0.0, 0.0)]
        nav.pose.side_effect = lambda: poses[0]
        stopped = iter(((0.1, 0.0, 0.0), (0.0, 0.0, 0.0)))

        def stop_and_measure(_nav):
            """정지 대기 뒤 관측되는 자세를 재현한다."""
            poses[0] = next(stopped)
            return True

        kick.wait_still = Mock(side_effect=stop_and_measure)
        with patch("custom.mission_6.learned_kick.time.sleep"):
            self.assertTrue(kick.align(nav, (0.0, 0.0), 0.0))
        self.assertEqual(kick.wait_still.call_count, 2)
        self.assertLess(kick.m.cmd_vel.call_args.args[0], 0)

    def test_configured_camera_pitch_matches_real_rgbd(self):
        """35도 센서 영상은 기본 고정 TF를 보정해야 알려진 초기 공을 복원한다."""
        with np.load(Path(__file__).with_name("testdata") / "ball_camera35.npz") as frame:
            args = (frame["depth"], frame["intrinsics"])
            self.assertIsNone(locate_ball(*args, frame["rotation"], frame["translation"], frame["rgb"]))
            with patch("custom.perception.camera.load_sensors",
                       return_value={"g1": {"camera": {"pitch_deg": 35.0}}}):
                rotation = frame["rotation"] @ camera_pitch_correction()
            ball = locate_ball(*args, rotation, frame["translation"], frame["rgb"])
            np.testing.assert_allclose(ball, (8.401, 7.805), atol=0.03)

    def test_stalled_turn_increases_input_and_stops_at_goal(self):
        """정상 위치 피드백 속 회전이 멎으면 입력을 올리고 목표에서 정지한다."""
        mission = Mock()
        mission.pose.side_effect = [(8.3, 8.5, 0.0)] * 24 + [(8.3, 8.5, -0.3)] * 2
        nav = BallNavigator(mission)
        with patch("custom.mission_6.walking_mission.time.monotonic", side_effect=itertools.count(0, 0.5)), \
             patch("custom.mission_6.walking_mission.time.sleep") as pauses:
            self.assertTrue(nav.turn_to(-0.3, timeout=60))
        commands = [abs(call.args[2]) for call in mission.cmd_vel.call_args_list]
        self.assertGreater(max(commands), commands[0])
        self.assertLessEqual(max(commands), 0.75 + 1e-9)
        self.assertTrue(any(call.args[0] >= 0.25 for call in pauses.call_args_list))
        mission.stop.assert_called_once()

    def test_turn_rechecks_heading_after_stopping(self):
        """목표를 통과한 뒤 관성으로 더 돌면 정렬 성공으로 보고하지 않는다."""
        mission = Mock()
        mission.pose.side_effect = [(8, 5, 0.5), (8, 5, 0.8),
                                    (8, 5, 0.8), (8, 5, 0.5), (8, 5, 0.5)]
        nav = BallNavigator(mission)
        with patch.object(nav, "settle") as settle, patch("custom.mission_6.walking_mission.time.sleep"):
            self.assertTrue(nav.turn_to(0.5))
        self.assertLess(mission.cmd_vel.call_args.args[2], 0)
        self.assertGreaterEqual(settle.call_count, 2)

    def test_turn_recovery_respects_placement_interrupt(self):
        """배치가 초기화되면 추가 회전 없이 정지한다."""
        reset = threading.Event()
        reset.set()
        mission = Mock()
        self.assertFalse(BallNavigator(mission, interrupted=reset).turn_to(1.0))
        mission.cmd_vel.assert_not_called()
        mission.stop.assert_called_once()

    def test_approach_and_retreat_receive_live_status(self):
        """접근·후퇴 중에도 구독 콜백이 갱신한 위치 상태를 즉시 읽어야 한다."""
        mission = Mock()
        mission.pose.return_value = (12.1, 9.1, 0.0)
        nav = Navigator(mission)
        grid, near, look = nav.grid, nav.NEAR, nav.look

        def receives_update(walker, *args, **kwargs):
            """주행 중 원본 구독에 도착한 메시지가 주행 객체에도 반영되는지 확인한다."""
            nav._on_status(Mock(data='{"ok": true}'))
            return walker._status is nav._status

        with patch.object(Navigator, "follow", autospec=True, side_effect=receives_update), \
             patch.object(Navigator, "turn_to", return_value=True), \
             patch.object(Navigator, "stop_at", return_value=0.0):
            self.assertIsNotNone(approach(nav, (9.25, 8.15), (0.0, -1.0), 2.1))
            self.assertIs(nav.grid, grid)
            self.assertTrue(retreat(nav, (12.1, 9.0)))
            self.assertEqual(nav.NEAR, near)
            self.assertEqual(nav.look, look)

    def test_retreat_keeps_endpoint_visible_after_contact_drift(self):
        """접촉 후 옆으로 밀린 자세에서도 확인된 직선 후퇴의 끝점을 유지한다."""
        mission = Mock()
        mission.pose.return_value = (10.5, 3.4, -math.pi / 2)
        nav = Navigator(mission)
        stance = (10.5, 5.1)

        def follows_clear_segment(walker, path, **kwargs):
            """짧은 기본 전방주시 반경 밖으로 벗어난 자세에서도 후퇴 목표를 확인한다."""
            self.assertEqual(walker._lookahead(path, 0, 11.2, 3.4), stance)
            return True

        with patch.object(Navigator, "follow", autospec=True, side_effect=follows_clear_segment):
            self.assertTrue(retreat(nav, stance))
        self.assertEqual(nav.look, 0.6)

    def test_keeper_phase_with_partial_visibility(self):
        """왕복 끝이 시야 밖이어도 가시 구간 길이를 주기로 오인하지 않는다."""
        times = np.arange(100.0, 109.0, 0.05)
        maximum = 100.7
        xs = 9.25 + 2.2 * np.cos(2 * np.pi * (times - maximum) / KEEPER_PERIOD)
        visible = (xs > 7.8) & (xs < 9.8)
        samples = np.column_stack((times[visible], xs[visible] + 0.01 * np.sin(times[visible] * 13)))
        for side in (-1, 1):
            peak = keeper_peak(samples, side)
            expected = maximum + (KEEPER_PERIOD / 2 if side < 0 else 0)
            error = (peak - expected + KEEPER_PERIOD / 2) % KEEPER_PERIOD - KEEPER_PERIOD / 2
            self.assertLess(abs(error), 0.1)

    def test_waiting_stance_stays_in_front_of_keeper_for_a_ball_at_goal_line(self):
        """골선 직전 공을 다시 밀 때 골키퍼 통로 안으로 먼저 들어가지 않는다."""
        nav = Mock()
        nav.go_to.return_value = False
        for dx in (-0.4, 0.4):
            Mission6.wait_for_keeper(Mock(), nav, (7.76, 1.97), (dx, -math.sqrt(0.84)))
            _, y = nav.go_to.call_args.args
            self.assertGreaterEqual(y, 3.2 - 1e-9)

    def test_goal_front_alignment_keeps_stance_in_front_of_keeper(self):
        """A sideways correction must not require standing behind the ball at the keeper."""
        push, finisher = object(), object()
        action, direction = contact_plan((8.78, 3.38), push, finisher, 7.05)
        self.assertIs(action, push)
        self.assertLess(direction[0], 0)
        self.assertAlmostEqual(direction[1], 0)

    def test_aligned_ball_advances_down_its_chosen_goal_side(self):
        """After side alignment, the shot stays outside the goal centre."""
        push, finisher = object(), object()
        action, direction = contact_plan((11.45, 3.0), push, finisher, 11.45)
        self.assertIs(action, finisher)
        self.assertAlmostEqual(direction[0], 0)
        self.assertLess(direction[1], 0)

    def test_small_side_error_does_not_trigger_a_full_lateral_push(self):
        """A sub-step correction must keep progressing into the goal instead of overshooting."""
        push = object()
        for ball, lane in (((11.1, 3.4), 11.45), ((7.4, 3.4), 7.05)):
            with self.subTest(ball=ball):
                _, direction = contact_plan(ball, push, push, lane)
                self.assertLess(direction[1], -0.9)

    def test_stopping_tolerance_stays_in_free_cells(self):
        """A valid stop near the north wall must allow the next approach to start."""
        nav = Mock()
        nav.grid = GridMap()
        nav.pose.return_value = (12.1, 9.1, 0.0)
        nav.follow.return_value = True
        nav.turn_to.return_value = True
        nav.stop_at.return_value = 0.0
        stance = approach(nav, (9.25, 8.15), (0.0, -1.0), 2.1)
        self.assertIsNotNone(stance)
        for dx in (-0.12, 0.0, 0.12):
            for dy in (-0.12, 0.0, 0.12):
                self.assertTrue(nav.grid.free(*nav.grid.to_cell(
                    stance[0] + dx, stance[1] + dy)))


if __name__ == "__main__":
    unittest.main()
