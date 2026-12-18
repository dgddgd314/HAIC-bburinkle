#!/usr/bin/env python3

from __future__ import annotations

import io
import math
import os
import sys
import threading
import time
from http.client import HTTPException
from pathlib import Path

from PIL import Image
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image as RosImage
from std_msgs.msg import Empty

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from custom.mission_4.room_scores import ROOMS, assign_rooms, request_scores
from custom.navigation.nav import Navigator
from custom.navigation.stance_turn import turn_to_stopped
from mission_api import FAIL, Mission, MissionResult, run_standalone

# Public doorway geometry in north-to-south order (world metres).
DOOR_Y = (17.5, 10.5, 3.59)
V_DOOR = 0.5          # m/s near the doors (arms clear of the jambs)
V_PITCH = 1.0         # m/s from the pitch out through the soccer door
SOCCER_IN, SOCCER_DOOR, SOCCER_OUT = (12.4, 8.5), (12.9, 9.2), (14.0, 9.0)
V_HALL = float(os.environ.get("M4_V_HALL", "1.5"))   # m/s along the hallway centre x 16.3 (was 0.5)
# skip the last door when both views already name different rooms this clearly (score margin)
FACE_DEG = float(os.environ.get("M4_FACE_DEG", "20"))   # turn in place first above this heading error
SKIP_MARGIN = float(os.environ.get("M4_SKIP_MARGIN", "1.5"))


def clear_pair(scores, margin):
    """Two views whose best rooms differ and each beat their runner-up by at least margin."""
    best = []
    for sc in scores.values():
        top = sorted(sc.values(), reverse=True)
        if len(top) < 2 or top[0] - top[1] < margin:
            return False
        best.append(max(sc, key=sc.get))
    return len(set(best)) == len(best)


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
        nav = Navigator(self, v_max=V_DOOR, w_max=1.2, interrupted=self.respawned)
        url = os.environ.get("M4_VLM_URL", "http://127.0.0.1:8044/scores")
        from custom.gpu.gpu_link import wait_for_server
        wait_for_server(url, log=self.log)
        while True:
            self.respawned.clear()
            try:
                return_value = self.survey(nav, url)
            except (ValueError, OSError, HTTPException) as exc:
                return_value = MissionResult(self.MISSION, status=FAIL, detail=str(exc))
            finally:
                self.stop()
            # giving up while lying on the floor: the respawn comes 5 s (sim) after the fall
            if not self.respawned.is_set() and (return_value.status != FAIL or not self.respawned.wait(12.0)):
                return return_value
            self.log("[M4] Respawned. Repeating the doorway survey.")

    def doorway_views(self, nav):
        """Yield the same stationary JPEGs to the mission and practice recorder."""
        # Always sweep from the nearer end of the hallway to the other end, never from the middle
        # (from the middle the third door is 14 m back across it). Spawn y 11.0 -> north first;
        # after the pitch (y 2-9) -> south first.
        pose = nav.pose() if nav.wait_localized() else None
        south_first = pose is not None and pose[1] < DOOR_Y[1]
        order = (DOOR_Y[2], DOOR_Y[1], DOOR_Y[0]) if south_first else DOOR_Y
        self.log(f"[M4] door order {order} from y={'?' if pose is None else f'{pose[1]:.1f}'}")
        for y in order:
            if not self.stand_at_door(nav, y):
                raise ValueError(f"Doorway y={y} unreachable")
            nav.settle()
            yield y, self.capture()

    def _face(self, nav, x, y):
        """Turn in place toward (x, y) before a straight leg. The follower turns while walking
        once within 46 deg, so a leg begun 90 deg off (facing the door after a photo) walks an
        arc; at 1.5 m/s along the hallway the arc was wide."""
        pose = nav.pose()
        if pose is None or math.dist(pose[:2], (x, y)) <= nav.NEAR:
            return                                  # short legs step sideways, heading kept
        if not nav.grid.segment_free(pose[0], pose[1], x, y):
            return                                  # bent path (e.g. via the soccer door)
        heading = math.atan2(y - pose[1], x - pose[0])
        if abs(math.remainder(heading - pose[2], 2 * math.pi)) > math.radians(FACE_DEG):
            turn_to_stopped(nav, heading, tol_deg=8.0, timeout=10.0, label="M4")

    def _go(self, nav, x, y, **kw):
        """go_to, replanned from where G1 stopped: from the pitch the path bends through the
        soccer door and the follower can leave it (12/16 order 1-2-3-6-4-5: 2 of 3 M4 FAILs)."""
        for k in range(3):
            self._face(nav, x, y)
            if nav.go_to(x, y, **kw):
                return True
            if self.respawned.is_set():
                return False
            self.log(f"[M4] go_to ({x:.2f}, {y:.2f}) stopped; replanning ({k + 1}/3)")
            nav.settle(0.6)
        return False

    def stand_at_door(self, nav, y):
        """빠른 보행 정책의 팔·어깨가 벽에 걸리지 않도록 복도 중앙을 통해 문에 접근한다."""
        if not nav.wait_localized():
            return False
        pose = nav.pose()
        if pose is None:
            return False
        if pose[0] < 13.0:
            # in the pitch (order ...-6-4-...): a planned path bends ~110 deg through the soccer
            # door in many short steps, too sharp for 1.5 m/s and slow at 0.5 m/s. Walk it as
            # straight legs at 1.0 m/s: (inner door corner) -> door -> open corridor (14.0, 9.0).
            legs = []
            if pose[1] < 4.2:
                # by the goal after a kick (12/16: from (7.2, 1.9) G1 fell crossing the keeper's
                # line y 2.9 on a diagonal): leave straight north first
                legs.append((min(max(pose[0], 7.5), 11.0), 4.6))
            start = legs[-1] if legs else pose[:2]
            if not nav.grid.segment_free(start[0], start[1], *SOCCER_DOOR):
                legs.append(SOCCER_IN)
            legs += [SOCCER_DOOR, SOCCER_OUT]
            nav.v_max = V_PITCH
            try:
                self._face(nav, *legs[0])
                if not nav.go_to(*legs[0], tol=0.25, then=legs[1:]) and not self._go(nav, *SOCCER_OUT, tol=0.25):
                    return False
            finally:
                nav.v_max = V_DOOR
            pose = nav.pose()
            if pose is None:
                return False
        if pose[0] < 16.0 and math.dist(pose[:2], (16.3, y)) > 1.5 \
                and nav.grid.segment_free(pose[0], pose[1], 16.3, y):
            # open corridor or cliff exit: straight to the hallway centre fast
            nav.v_max = V_HALL
            try:
                if not self._go(nav, 16.3, y, tol=0.18):
                    return False
            finally:
                nav.v_max = V_DOOR
        elif abs(pose[1] - y) > 1.0:
            # Back away from the camera position before turning beside the door jamb.
            if pose[0] > 17.0 and not self._go(nav, 16.85, pose[1], tol=0.09):
                return False
            if not self._go(nav, 16.3, pose[1], tol=0.18):
                return False
            nav.v_max = V_HALL                       # the long leg along the hallway centre
            try:
                if not self._go(nav, 16.3, y, tol=0.18):
                    return False
            finally:
                nav.v_max = V_DOOR
        elif math.dist(pose[:2], (16.3, y)) > 1.5 and nav.grid.segment_free(pose[0], pose[1], 16.3, y):
            # from the cliff exit (13.6, 11.4): cross to the hallway fast, slow only at the door.
            # Only on a straight open leg: from the pitch the path bends ~110 deg through the
            # soccer door, and at 1.5 m/s G1 ran 0.8 m past the bend (12/16, 2 FAILs).
            nav.v_max = V_HALL
            try:
                if not self._go(nav, 16.3, y, tol=0.18):
                    return False
            finally:
                nav.v_max = V_DOOR
        return self._go(nav, 17.4, y, tol=0.12, final_yaw=0.0)

    def ask(self, url, jpeg):
        """Room scores of one photo; if the server drops, wait for it (gpu_link restarts it) and ask again."""
        from custom.gpu.gpu_link import wait_for_server
        for attempt in range(3):
            try:
                return request_scores(url, jpeg)
            except (OSError, HTTPException) as exc:
                if attempt == 2:
                    raise
                self.log(f"[M4] VLM request failed ({type(exc).__name__}: {exc}); asking again")
                time.sleep(2.0)
                wait_for_server(url, log=self.log)

    def survey(self, nav, url):
        """Classify each view, solve the layout and enter the identified classroom."""
        scores = {}
        for y, jpeg in self.doorway_views(nav):
            scores[y] = self.ask(url, jpeg)
            self.log(f"[M4] Door y={y}: {scores[y]}")
            if len(scores) == 2 and clear_pair(scores, SKIP_MARGIN):
                last = next(d for d in DOOR_Y if d not in scores)
                seen = {d: max(sc, key=sc.get) for d, sc in scores.items()}
                rest = next(r for r in ROOMS if r not in seen.values())
                self.log(f"[M4] two clear views {seen}: door y={last} is the {rest}, not visited")
                scores[last] = {r: (0.0 if r == rest else -10.0) for r in ROOMS}
                break
        rooms = assign_rooms([scores[y] for y in DOOR_Y])
        y = DOOR_Y[rooms.index("classroom")]
        if not self.stand_at_door(nav, y) or not nav.go_to(18.85, y, tol=0.15):
            return MissionResult(self.MISSION, status=FAIL, detail="Classroom entry failed",
                                 data={"rooms": rooms})
        nav.settle()
        return self.result(rooms=rooms)


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission4))
