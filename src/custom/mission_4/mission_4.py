#!/usr/bin/env python3

from __future__ import annotations

import io
import os
import sys
import threading
from http.client import HTTPException
from pathlib import Path

from PIL import Image
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Empty

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.gpu.gpu_link import wait_for_server
from custom.mission_4.room_scores import assign_rooms, request_scores
from custom.navigation.nav import Navigator
from mission_api import FAIL, Mission, MissionResult, run_standalone

# Public doorway geometry in north-to-south order (world metres).
DOOR_Y = (17.5, 10.5, 3.59)


class Mission4(Mission):
    MISSION = 4

    def __init__(self) -> None:
        """Listen for RGB frames and layout resets during exploration."""
        super().__init__()
        self.frame_ready = threading.Condition()
        self.frame = None
        self.respawned = threading.Event()
        self.create_subscription(RosImage, "/camera/color/image_raw", self.on_frame,
                                 qos_profile_sensor_data)
        self.create_subscription(Empty, "/g1/respawned", self.on_respawn, 10)

    def on_frame(self, message):
        """Keep the latest color frame for the next doorway observation."""
        with self.frame_ready:
            self.frame = message
            self.frame_ready.notify_all()

    def on_respawn(self, _message):
        """Interrupt the current survey if the simulator resets the layout."""
        with self.frame_ready:
            self.respawned.set()
            self.frame_ready.notify_all()

    def capture(self):
        """Encode a fresh stationary camera view, respecting the ROS row stride."""
        with self.frame_ready:
            previous = self.frame
            if not self.frame_ready.wait_for(
                lambda: self.frame is not previous or self.respawned.is_set(), timeout=4
            ) or self.respawned.is_set():
                raise ValueError("No fresh doorway frame")
            msg = self.frame
        if msg.encoding != "rgb8":
            raise ValueError(f"Unexpected camera encoding: {msg.encoding}")
        image = Image.frombytes("RGB", (msg.width, msg.height), bytes(msg.data),
                                "raw", "RGB", msg.step, 1)
        jpeg = io.BytesIO()
        image.save(jpeg, format="JPEG", quality=90)
        return jpeg.getvalue()

    def run(self) -> MissionResult:
        """Survey the doors and repeat from scratch after a respawn."""
        self.begin_mission(4)
        nav = Navigator(self, w_max=1.2, interrupted=self.respawned)
        url = os.environ.get("M4_VLM_URL", "http://127.0.0.1:8044/scores")
        if not wait_for_server(url, log=self.log):
            return MissionResult(self.MISSION, status=FAIL, detail="VLM service unavailable")
        while True:
            self.respawned.clear()
            try:
                return_value = self.survey(nav, url)
            except (ValueError, OSError, HTTPException) as exc:
                return_value = MissionResult(self.MISSION, status=FAIL, detail=str(exc))
            finally:
                self.stop()
            if not self.respawned.is_set():
                return return_value
            self.log("[M4] Respawned. Repeating the doorway survey.")

    def doorway_views(self, nav):
        """Yield the same stationary JPEGs to the mission and practice recorder."""
        # Spawn is beside the middle door. Visit middle, north, then south.
        for y in (DOOR_Y[1], DOOR_Y[0], DOOR_Y[2]):
            if not self.stand_at_door(nav, y):
                raise ValueError(f"Doorway y={y} unreachable")
            nav.settle()
            yield y, self.capture()

    def stand_at_door(self, nav, y):
        """빠른 보행 정책의 팔·어깨가 벽에 걸리지 않도록 복도 중앙을 통해 문에 접근한다."""
        if not nav.wait_localized():
            return False
        pose = nav.pose()
        if pose is None:
            return False
        if abs(pose[1] - y) > 1.0:
            # Back away from the camera position before turning beside the door jamb.
            if pose[0] > 17.0 and not nav.go_to(16.85, pose[1], tol=0.09):
                return False
            if not nav.go_to(16.3, pose[1], tol=0.18):
                return False
            if not nav.go_to(16.3, y, tol=0.18):
                return False
        return nav.go_to(17.4, y, tol=0.12, final_yaw=0.0)

    def survey(self, nav, url):
        """Classify each view, solve the layout and enter the identified classroom."""
        scores = {}
        for y, jpeg in self.doorway_views(nav):
            scores[y] = request_scores(url, jpeg)
            self.log(f"[M4] Door y={y}: {scores[y]}")
        rooms = assign_rooms([scores[y] for y in DOOR_Y])
        y = DOOR_Y[rooms.index("classroom")]
        if not self.stand_at_door(nav, y) or not nav.go_to(18.85, y, tol=0.15):
            return MissionResult(self.MISSION, status=FAIL, detail="Classroom entry failed",
                                 data={"rooms": rooms})
        nav.settle()
        return self.result(rooms=rooms)


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
