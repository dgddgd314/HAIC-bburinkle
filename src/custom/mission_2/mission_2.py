#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import math  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from std_msgs.msg import Empty  # noqa: E402

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.stance_turn import turn_to_stopped  # noqa: E402
from custom.perception.cones import CONE_SLOTS, ConeDetector, goal_for, slot_of  # noqa: E402

DOOR_VIEW = (15.5, 20.15)        # mission 2 start, in front of the cone-room door, facing +y
INSIDE_VIEW = (15.5, 22.3)       # closer look if the first one is unsure
GOAL_TOL = 0.10                  # success box is 0.5 x 0.5 m (+-0.25)
RETRY_TOL = 0.18
V_MAX, W_MAX = 1.8, 1.6          # real m/s, rad/s (fast walking policy, navigation/walk_cmd.py)
V_ROOM = 1.0                      # m/s inside the cone room: G1 coasts on after a stop (sensor walk node, 12/16)


class Mission2(Mission):
    MISSION = 2

    def __init__(self) -> None:
        """이동·색상 인식과 공개 리스폰 알림을 연결한다."""
        super().__init__()
        self.respawned = threading.Event()
        self.create_subscription(Empty, "/g1/respawned", lambda _: self.respawned.set(), 10)
        self.nav = Navigator(self, v_max=V_MAX, w_max=W_MAX, interrupted=self.respawned)
        self.cones = ConeDetector(self)

    def look(self, where):
        """관측 위치·방향에 도달하면 새 카메라 영상에서 콘을 찾는다."""
        # A large initial heading error makes the follower turn without stepping.
        # Use the observed-yaw recovery before the long approach in that case.
        if not self.nav.wait_localized():
            return {}
        pose = self.nav.pose()
        if pose is None:
            return {}
        if math.dist(pose[:2], where) > self.nav.NEAR:
            heading = math.atan2(where[1] - pose[1], where[0] - pose[0])
            error = math.remainder(heading - pose[2], 2 * math.pi)
            if abs(error) > 0.8 and not turn_to_stopped(self.nav, heading, tol_deg=20, label="mission 2"):
                return {}
        # Record the approach pose so a timeout can be traced to a specific point and heading.
        if not self.nav.go_to(*where, tol=0.15, timeout=120.0, final_yaw=math.radians(90), log_every=5):
            return {}
        self.nav.settle(0.3)
        return self.cones.observe(timeout=8.0, frames=5)

    def run(self) -> MissionResult:
        """리스폰 시 관측을 폐기하고 현재 배치에서 목표 콘을 다시 찾는다."""
        self.begin_mission(2)
        while True:
            self.respawned.clear()
            result = self.approach_cone()
            # giving up while lying on the floor: the respawn comes 5 s (sim) after the fall
            if not self.respawned.is_set() and (result.status != FAIL or not self.respawned.wait(12.0)):
                return result

    def approach_cone(self) -> MissionResult:
        """현재 배치에서 명령 색상의 콘 앞 판정 영역까지 이동한다."""
        color = (self.params.get("color") or self.m2_color or "").lower()
        self.log(f"[mission 2] target cone: {color}")
        if not color:
            return self.result()
        t0 = time.monotonic()

        order = self.look(DOOR_VIEW)
        slot = slot_of(order, color)
        if slot is None:
            self.log("[mission 2] not sure from the door, looking from inside")
            order = self.look(INSIDE_VIEW)
            slot = slot_of(order, color)
        if slot is None:
            p = self.nav.pose()
            if p and math.dist(p[:2], INSIDE_VIEW) < 0.4:
                for candidate, (x, y) in CONE_SLOTS.items():
                    if candidate in order or self.respawned.is_set():
                        continue
                    if self.nav.turn_to(math.atan2(y - p[1], x - p[0])):
                        self.nav.settle(0.5)
                        seen = self.cones.observe(timeout=4.0, frames=3)
                        slot = slot_of(seen, color)
                        if slot is not None:
                            break
        if slot is None:
            self.stop()
            return MissionResult(self.MISSION, status=FAIL, detail=f"{color} cone not observed")

        gx, gy = goal_for(slot)
        self.log(f"[mission 2] {color} cone is {slot} -> go to ({gx:.2f}, {gy:.2f})")
        # Brake and turn clear of the cone. Follow the final short, straight approach
        # with the same slow step-and-settle feedback used for navigation stop drift.
        staging = (gx, gy - 0.65)
        self.nav.v_max = min(self.nav.v_max, V_ROOM)
        for _ in range(2):
            self.nav.go_to(*staging, tol=0.15, timeout=120.0, final_yaw=math.pi / 2)
            self.nav.settle(0.6)
            p = self.nav.pose()
            if self.respawned.is_set():
                break
            if (p and math.dist(p[:2], (gx, gy)) < 1.1
                    and self.nav.grid.segment_free(*p[:2], gx, gy)):
                break
        else:
            return MissionResult(self.MISSION, status=FAIL, detail="Cone approach point unreachable")
        if self.respawned.is_set():
            return MissionResult(self.MISSION, status=FAIL, detail="Respawn during cone approach")
        distance = self.nav.stop_at(gx, gy, tol=GOAL_TOL, tries=5)
        self.log(f"[mission 2] settled {distance:.2f} m from target after {time.monotonic() - t0:.0f} s")
        self.stop()
        if distance > RETRY_TOL:
            return MissionResult(self.MISSION, status=FAIL, detail=f"Cone stop error {distance:.2f} m")
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
