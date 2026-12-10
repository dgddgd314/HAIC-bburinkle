"""M2가 고정 TF와 다른 카메라 하향각에서도 실제 콘 위치를 읽는지 확인한다."""
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from custom.perception.cones import CONE_SLOTS, ConeDetector


class ConeCameraPitchTests(unittest.TestCase):
    def test_color_windows_at_35_degrees(self):
        """북쪽을 보는 35° 카메라에 콘을 투영하고 15° TF로부터 세 색을 복원한다."""
        mission = Mock()
        camera = (15.5, 20.15, 1.2)
        tf = mission._tf.return_value.lookup_transform.return_value.transform
        tf.translation.x, tf.translation.y, tf.translation.z = camera
        level = Rotation.from_matrix([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        nominal = level * Rotation.from_euler("x", -15, degrees=True)
        tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w = nominal.as_quat()
        with patch("custom.perception.camera.load_sensors",
                   return_value={"g1": {"camera": {"pitch_deg": 35.0}}}):
            detector = ConeDetector(mission)
        detector.K = np.array([[350, 0, 320], [0, 350, 240], [0, 0, 1]])
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        tilt = math.radians(35)
        colors = {"left": (26, 89, 199), "middle": (33, 153, 71), "right": (242, 89, 13)}
        for slot, (x, y) in CONE_SLOTS.items():
            forward, drop = y - camera[1], camera[2] - 0.25
            depth = forward * math.cos(tilt) + drop * math.sin(tilt)
            down = drop * math.cos(tilt) - forward * math.sin(tilt)
            u = round(320 + 350 * (x - camera[0]) / depth)
            v = round(240 + 350 * down / depth)
            image[v-4:v+5, u-4:u+5] = colors[slot]
        detector.img = (image, 0.0)
        observed = detector.classify_once()
        self.assertEqual({s: c for s, (c, _) in observed.items()},
                         {"left": "blue", "middle": "green", "right": "orange"})

    def test_visible_blue_cone_without_complete_colour_order(self):
        """Keep a clearly visible target when the other windows are empty or ambiguous."""
        detector = Mock()
        detector.img = (None, 0)
        detector.classify_once.return_value = {
            "left": ("blue", np.array([0, 80, 0])),
            "middle": ("orange", np.array([52, 0, 60])),
            "right": (None, np.zeros(3)),
        }

        def next_frame(_seconds):
            """Advance the camera timestamp between independent observations."""
            detector.img = (None, detector.img[1] + 1)

        with patch("custom.perception.cones.time.sleep", side_effect=next_frame):
            self.assertEqual(ConeDetector.observe(detector, frames=3), {"left": "blue"})
