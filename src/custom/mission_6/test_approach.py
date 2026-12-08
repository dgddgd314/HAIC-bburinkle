"""Regression for an observation stance whose stop tolerance crossed the wall margin."""
import math
import numpy as np
import unittest
from unittest.mock import Mock

from custom.mission_6.mission_6 import Mission6, approach, contact_plan, keeper_peak, KEEPER_PERIOD
from custom.navigation.nav import GridMap


class ApproachTests(unittest.TestCase):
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
        stance = approach(nav, (9.25, 8.15), (0.0, -1.0), 2.1)
        self.assertIsNotNone(stance)
        for dx in (-0.12, 0.0, 0.12):
            for dy in (-0.12, 0.0, 0.12):
                self.assertTrue(nav.grid.free(*nav.grid.to_cell(
                    stance[0] + dx, stance[1] + dy)))


if __name__ == "__main__":
    unittest.main()
