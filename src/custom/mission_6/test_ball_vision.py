"""Guard ball recognition with real depth crops and rendered wall/net regressions."""
from pathlib import Path
import unittest

import numpy as np

from custom.mission_6.ball_vision import locate_ball, locate_keeper


class BallVisionTests(unittest.TestCase):
    def locate_fixture(self, name, height_bias=0.0):
        """Load a cropped sensor frame with its adjusted camera calibration."""
        with np.load(Path(__file__).with_name("testdata") / name) as frame:
            return locate_ball(frame["depth"], frame["intrinsics"], frame["rotation"],
                               frame["translation"] + [0.0, 0.0, height_bias],
                               frame["rgb"] if "rgb" in frame else None)

    def test_visible_keeper_motion_and_empty_goal_front(self):
        """Near-ball depth resolves lateral motion without mistaking net or posts for a keeper."""
        for x in (11.4, 10.8, 9.0):
            with self.subTest(keeper_x=x), np.load(
                    Path(__file__).with_name("testdata") / f"keeper_{x}.npz") as frame:
                observed = locate_keeper(frame["depth"], frame["intrinsics"],
                                         frame["rotation"], frame["translation"])
                if x == 9.0:  # Keeper has left the camera's field of view.
                    self.assertIsNone(observed)
                else:
                    self.assertAlmostEqual(observed, x, delta=0.1)

    def test_scored_ball_separates_from_projected_goal_net(self):
        """Depth boundaries separate a scored ball from touching net pixels at three views."""
        for index in range(3):
            with self.subTest(view=index):
                ball = self.locate_fixture(f"goal_ball_{index}.npz")
                self.assertIsNotNone(ball)
                np.testing.assert_allclose(ball, (11.53, 1.55), atol=0.03)

    def test_ball_remains_detectable(self):
        """The actual ball remains detectable before the first push."""
        ball = self.locate_fixture("ball_depth.npz")
        self.assertIsNotNone(ball)
        np.testing.assert_allclose(ball, (9.25, 8.15), atol=0.03)

    def test_goal_structure_is_not_a_ball(self):
        """The goal-base crop must not become a ball when its upper part is visible."""
        self.assertIsNone(self.locate_fixture("goal_depth.npz"))

    def test_sparse_net_with_height_error_is_not_a_ball(self):
        """Centimetre-scale camera-height errors must not turn goal mesh into a sphere."""
        for bias in (-0.04, -0.02, 0.0, 0.02, 0.04):
            with self.subTest(height_bias=bias):
                self.assertIsNone(self.locate_fixture("goal_net.npz", bias))

    def test_ball_touching_wall_at_near_and_far_views(self):
        """RGB separation and interior depth preserve a ball touching the green wall."""
        for name in ("wall_ball_0.npz", "wall_ball_4.npz"):
            with self.subTest(fixture=name):
                ball = self.locate_fixture(name)
                self.assertIsNotNone(ball)
                np.testing.assert_allclose(ball, (12.798, 2.73), atol=0.03)


if __name__ == "__main__":
    unittest.main()
