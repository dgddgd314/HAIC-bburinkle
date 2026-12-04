#!/usr/bin/env python3
"""Cross all five gaps using the inside walkways and the team's walking policy.

The five widths can be permuted. Each horizontal leg is centred on the overlap
of that walkway in every allowed order. The fixed western/eastern links join
successive walkways. Localization uses the robot's own LiDAR and IMU.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import math  # noqa: E402
import time  # noqa: E402
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Empty

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.walk_cmd import MIN_MOVE, send as send_cmd  # noqa: E402

ENTRY_PRE = (14.6, 20.13)         # corridor side of the entrance
ENTRY_IN = (12.3, 20.2)           # inside the northern walkway
# Crossing lines in the common part of each walkway, from entrance to exit (metres).
CROSSINGS_Y = (20.125, 18.425, 16.65, 14.85, 13.075, 11.375)
WEST_LINK_X, EAST_LINK_X = 6.075, 12.425
EXIT_OUT = (13.6, 11.375)
SOUTH = -math.pi / 2
MAX_ATTEMPTS = 2
V_CORRIDOR = 1.8
V_DRIVE, VY_DRIVE, W_DRIVE = 0.55, 0.4, 1.0
VX_BACK = 0.25


def course_route():
    """무작위 배치에 공통인 가로 발판과 교대로 놓인 연결로의 경유점을 만든다."""
    route = [(ENTRY_IN, math.pi)]
    for i, (north, south) in enumerate(zip(CROSSINGS_Y, CROSSINGS_Y[1:])):
        west = i % 2 == 0
        x = WEST_LINK_X if west else EAST_LINK_X
        route.extend([((x, north), math.pi if west else 0.0), ((x, south), SOUTH)])
    route.append((EXIT_OUT, 0.0))
    return route


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Mission3(Mission):
    MISSION = 3

    def __init__(self) -> None:
        """보행 제어기와 공개 리스폰 신호를 연결하고 진행 경유점을 기억한다."""
        super().__init__()
        self.nav = Navigator(self, v_max=V_CORRIDOR, w_max=1.6)
        self.respawns = 0
        self.route_step = 0
        self.route_respawns = 0
        self.create_subscription(Empty, "/g1/respawned", self._on_respawned, qos_profile_sensor_data)

    def _on_respawned(self, _msg):
        self.respawns += 1

    def log(self, text: str) -> None:
        t0 = getattr(self, "_t0", None)             # prefix: seconds since the mission began
        super().log(text if t0 is None else f"{time.monotonic() - t0:6.1f}s {text}")

    # ------------------------------------------------------------------ motion helpers
    def drive(self, x, y, yaw, timeout=50.0) -> bool:
        """자체 위치 추정을 사용해 한 직선 구간에서 감속하고 다음 회전 전에 정지한다."""
        t_start = time.monotonic()
        deadline = t_start + timeout
        r0 = self.respawns
        try:
            while time.monotonic() < deadline:
                if self.respawns != r0:              # fell: the pose we steer by is gone
                    return False
                if not self.localized():             # never walk on a stale / wrong pose near a gap
                    self.stop()
                    time.sleep(0.1)
                    continue
                p = self.m_pose()
                if p is None:
                    continue
                ex, ey, eyaw = x - p[0], y - p[1], wrap(yaw - p[2])
                d = math.hypot(ex, ey)
                if d < 0.07 and abs(eyaw) < math.radians(10):
                    return True
                c, s = math.cos(p[2]), math.sin(p[2])
                bx, by = c * ex + s * ey, -s * ex + c * ey
                sp = max(MIN_MOVE[0], min(V_DRIVE, 1.5 * d))
                sp = min(sp, 0.3 + 0.6 * (time.monotonic() - t_start))
                if abs(eyaw) > math.radians(15.0):
                    sp = min(sp, 0.3)
                vx, vy = bx / max(d, 1e-6) * sp, by / max(d, 1e-6) * sp
                scale = max(vx / V_DRIVE, -vx / VX_BACK, abs(vy) / VY_DRIVE, 1.0)  # straight line, inside the speed box
                vx, vy = vx / scale, vy / scale
                wz = max(-W_DRIVE, min(W_DRIVE, 1.5 * eyaw))
                send_cmd(self, vx, vy, wz)          # real m/s, rad/s
                time.sleep(0.05)
            return False
        finally:
            self.stop()

    def localized(self) -> bool:
        """Our localizer's own verdict (fresh /localization/status: ok and not re-searching)."""
        st = self.nav._status
        return st is not None and time.monotonic() - st[0] < 1.0 and bool(st[1].get("ok")) \
            and not st[1].get("searching")

    def m_pose(self):
        p = self.nav.pose(0.5)
        if p is None:
            time.sleep(0.05)
        return p

    # ------------------------------------------------------------------ course
    def walk_course(self, start_respawns) -> str:
        """모든 절벽 순열에 공통으로 남는 발판과 안쪽 연결로를 따라 걷는다."""
        def fell():
            """공개 리스폰 알림으로 이전 위치에서의 이동을 중단한다."""
            return self.respawns != start_respawns

        if self.route_respawns != start_respawns:
            self.route_step = 0
            self.route_respawns = start_respawns
        course = course_route()
        if not self.nav.wait_localized():
            return "respawned" if fell() else "failed"
        if self.route_step == 0:
            pose = self.nav.pose()
            at_door = pose and 12.0 < pose[0] < ENTRY_PRE[0] + 0.3 and abs(pose[1] - ENTRY_PRE[1]) < 0.35
            if not at_door and not self.nav.go_to(*ENTRY_PRE, tol=0.15, timeout=150.0, abort=fell):
                return "respawned" if fell() else "failed"
        while self.route_step < len(course) and not fell():
            point, heading = course[self.route_step]
            self.log(f"[mission 3] walkway {self.route_step + 1}/{len(course)}: {point}")
            if not self.nav.turn_to(heading, tol_deg=10, timeout=25.0) or fell():
                return "respawned" if fell() else "failed"
            if not self.drive(*point, heading):
                return "respawned" if fell() else "failed"
            self.nav.settle(0.5)
            self.route_step += 1
        return "respawned" if fell() else "ok"

    def run(self) -> MissionResult:
        """공식 입구에서 출구까지 시도하고 심판에 최종 상태를 반환한다."""
        self.begin_mission(3)
        t0 = self._t0 = time.monotonic()
        for k in range(MAX_ATTEMPTS):
            r = self.walk_course(self.respawns)
            self.log(f"[mission 3] attempt {k + 1}: {r} ({time.monotonic() - t0:.0f} s)")
            if r == "ok":
                break
            if r == "failed":                         # retry the unfinished leg after localization settles
                self.stop()
                self.nav.settle(1.0)
                self.nav.wait_localized(timeout=10.0)
                continue
            self.nav.settle(1.0)                     # localizer re-seeds at (16, 11)
            self.nav.wait_localized(timeout=20.0)
            end = time.monotonic() + 20.0             # TF can still hold the pre-respawn pose
            while time.monotonic() < end:
                p = self.nav.pose(1.0)
                if p is not None and math.hypot(p[0] - 16.0, p[1] - 11.0) < 1.0:
                    break
                time.sleep(0.2)
        self.stop()
        return self.result()


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
