"""Regression coverage for the M4 delivery-room to M6 pitch transition."""
import unittest
from unittest.mock import Mock

from custom.mission_6.mission_6 import Mission6


class DeliveryEntryTests(unittest.TestCase):
    def test_delivery_rooms_exit_through_their_door_before_turning(self):
        """Each room must reach the corridor along its doorway centre line."""
        for door_y in (3.59, 10.5, 17.5):
            with self.subTest(door_y=door_y):
                mission = Mock()
                mission.nav.pose.return_value = (18.85, door_y + 0.1, 0.0)
                self.assertTrue(Mission6.enter_from_delivery_room(mission))
                self.assertEqual(mission.walk.call_args_list[0].args[1:], (16.3, door_y))
                self.assertEqual(mission.walk.call_args_list[-1].args[1:], (16.3, 10.5))

    def test_corridor_spawn_does_not_retrace_a_delivery_exit(self):
        """An M6-only run from the public spawn should keep its original approach."""
        mission = Mock()
        mission.nav.pose.return_value = (16.0, 11.0, 0.0)
        self.assertTrue(Mission6.enter_from_delivery_room(mission))
        mission.walk.assert_not_called()

    def test_blocked_exit_reports_failure_before_ball_search(self):
        """Stopping at the doorway must never be reported as a completed kick."""
        mission = Mock(MISSION=6)
        mission.enter_from_delivery_room.return_value = False
        result = Mission6.run(mission)
        self.assertEqual(result.status, 'fail')
        mission.walk_and_look.assert_not_called()

    def test_no_ball_does_not_report_a_goal(self):
        """A camera search that sees no ball should report failure to the runner."""
        mission = Mock(MISSION=6)
        mission.walk_and_look.return_value = mission.look_for_ball.return_value = None
        self.assertEqual(Mission6.run(mission).status, 'fail')
        mission.shoot.assert_not_called()
