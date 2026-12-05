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
from itertools import permutations
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty
from tf2_ros import TransformException

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.perception.cones import CONE_SLOTS, goal_for
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.walk_cmd import MIN_MOVE, send as send_cmd  # noqa: E402

ENTRY_PRE = (14.6, 20.13)         # corridor side of the entrance
ENTRY_IN = (12.3, 20.2)           # inside the northern walkway
# Crossing lines in the common part of each walkway, from entrance to exit (metres).
CROSSINGS_Y = (20.125, 18.425, 16.65, 14.85, 13.075, 11.375)
WEST_LINK_X, EAST_LINK_X = 6.075, 12.425
EXIT_OUT = (13.6, 11.375)
SOUTH = -math.pi / 2
MAX_ATTEMPTS = 3
V_CORRIDOR = 1.8
V_DRIVE, VY_DRIVE, W_DRIVE = 0.55, 0.4, 1.0
VX_BACK = 0.25


def cone_departure(x, y):
    """M2 판정 상자에서 출발하면 콘 반대쪽으로 직진할 짧은 이탈점을 반환한다."""
    for slot in CONE_SLOTS:
        gx, gy = goal_for(slot)
        if abs(x - gx) <= 0.25 and abs(y - gy) <= 0.25:
            return x, gy - 0.40
    return None


def course_route():
    """무작위 배치에 공통인 가로 발판과 교대로 놓인 연결로의 경유점을 만든다."""
    route = [(ENTRY_IN, math.pi)]
    for i, (north, south) in enumerate(zip(CROSSINGS_Y, CROSSINGS_Y[1:])):
        west = i % 2 == 0
        x = WEST_LINK_X if west else EAST_LINK_X
        route.extend([((x, north), math.pi if west else 0.0), ((x, south), SOUTH)])
    route.append((EXIT_OUT, 0.0))
    return route


def possible_crossings():
    """공개 폭 다섯 개의 순열마다 네 내부 가로 발판의 중심을 계산한다."""
    layouts = []
    for order in permutations((0.35, 0.50, 0.65, 0.75, 0.85)):
        north = 19.60
        centres = []
        for width in order[:-1]:
            centres.append(north - width - 1.15 / 2)
            north -= width + 1.15
        layouts.append(centres)
    return np.asarray(layouts)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def floor_centre(depth, intrinsics, rotation, translation, centres, direction):
    """깊이 관측과 일치하는 후보 발판을 찾아 한쪽 가장자리만 보이는 경우도 처리한다."""
    ys = np.arange(centres.min() - 0.83, centres.max() + 0.84, 0.025)
    xs = translation[0] + direction * np.linspace(1.7, 4.0, 32)
    x, y = np.meshgrid(xs, ys)
    world = np.stack((x, y, np.zeros_like(x)), axis=-1)
    camera = (world - translation) @ rotation
    uvz = camera @ np.asarray(intrinsics).reshape(3, 3).T
    uv = np.rint(uvz[..., :2] / np.maximum(uvz[..., 2:], 1e-6)).astype(int)
    u, v = uv[..., 0], uv[..., 1]
    valid = (camera[..., 2] > 0) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    dz = np.full(x.shape, np.nan)
    dz[valid] = depth[v[valid], u[valid]] - camera[..., 2][valid]
    # Height error is independent of viewing distance and camera tilt.
    height = -dz * translation[2] / np.maximum(camera[..., 2], 1e-6)
    floor = (np.abs(height) < 0.07).sum(axis=1) >= 5
    pit = (height < -0.10).sum(axis=1) >= 5
    known = floor ^ pit
    if not np.any(floor & known) or not np.any(pit & known):
        return None
    scores = []
    for c in np.unique(centres.round(4)):
        offset = np.abs(ys - c)
        # Further away the neighbouring strip can reappear beyond a narrow gap.
        mask = known & (offset < 0.575 + 0.32)
        if mask.sum() < 18:
            continue
        wrong = np.mean((floor[mask] != (offset[mask] < 0.575)))
        scores.append((wrong, c))
    if not scores:
        return None
    best = min(loss for loss, _ in scores)
    plausible = [c for loss, c in scores if loss <= best + 0.025]
    if best > 0.23 or max(plausible) - min(plausible) > 0.16:
        return None
    return float(np.mean(plausible))


class Mission3(Mission):
    MISSION = 3

    def __init__(self) -> None:
        """보행 제어기와 공개 리스폰 신호를 연결하고 진행 경유점을 기억한다."""
        super().__init__()
        self.nav = Navigator(self, v_max=V_CORRIDOR, w_max=1.6)
        self.respawns = 0
        self.route_step = 0
        self.route_respawns = 0
        self.frame = self.intrinsics = None
        self.layouts = possible_crossings()
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Empty, "/g1/respawned", self._on_respawned, qos_profile_sensor_data)

    def _on_respawned(self, _msg):
        self.respawns += 1

    def on_depth(self, msg):
        """바닥 관측에 사용할 최신 깊이 프레임을 저장한다."""
        if msg.encoding == "32FC1":
            self.frame = msg

    def on_info(self, msg):
        """깊이 영상과 정합된 카메라 내부 파라미터를 저장한다."""
        self.intrinsics = msg.k

    def crossing_centre(self, centres, direction):
        """정지 후 새 깊이 프레임들의 중앙값으로 가로 통로 목표를 보정한다."""
        values = []
        last = self.frame
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and len(values) < 3:
            msg = self.frame
            if msg is None or msg is last or self.intrinsics is None:
                time.sleep(0.05)
                continue
            last = msg
            try:
                tf = self._tf().lookup_transform("map", msg.header.frame_id, Time()).transform
            except TransformException:
                continue
            t, q = tf.translation, tf.rotation
            rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            depth = np.ndarray((msg.height, msg.width), dtype=">f4" if msg.is_bigendian else "<f4",
                               buffer=bytes(msg.data), strides=(msg.step, 4))
            y = floor_centre(depth, self.intrinsics, rotation, [t.x, t.y, t.z], centres, direction)
            if y is not None:
                values.append(y)
        if len(values) >= 2 and max(values) - min(values) < 0.12:
            return float(np.median(values))
        return None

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
                if d < 0.07:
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
            departure = cone_departure(*pose[:2]) if pose is not None else None
            if departure is not None:
                # Hold the measured heading until clear of the cone; turn on the normal grid route.
                self.log(f"[mission 3] leaving cone box from {pose[:2]} towards {departure}")
                if not self.drive(*departure, pose[2], timeout=12.0) or fell():
                    return "respawned" if fell() else "failed"
                self.nav.settle(0.5)
                pose = self.nav.pose()
            at_door = pose and 12.0 < pose[0] < ENTRY_PRE[0] + 0.3 and abs(pose[1] - ENTRY_PRE[1]) < 0.35
            if not at_door and not self.nav.go_to(*ENTRY_PRE, tol=0.15, timeout=150.0, abort=fell):
                return "respawned" if fell() else "failed"
        while self.route_step < len(course) and not fell():
            point, heading = course[self.route_step]
            if 2 <= self.route_step <= 9:
                strip = (self.route_step - 2) // 2
                centres = self.layouts[:, strip]
                point = (point[0], float((centres.min() + centres.max()) / 2))
            self.log(f"[mission 3] walkway {self.route_step + 1}/{len(course)}: {point}")
            # Exact turning at rest can stall the walking policy. It finishes aligning
            # during translation; floor projection uses the measured camera orientation.
            if not self.nav.turn_to(heading, tol_deg=18, timeout=25.0) or fell():
                self.log(f"[mission 3] heading alignment stopped at {self.nav.pose()}")
                return "respawned" if fell() else "failed"
            if self.route_step in (3, 5, 7, 9):
                self.nav.settle(0.4)
                observed = self.crossing_centre(centres, 1 if heading == 0 else -1)
                if observed is not None:
                    fits = np.abs(centres - observed) <= 0.10
                    if np.any(fits):
                        self.layouts = self.layouts[fits]
                centres = self.layouts[:, strip]
                target_y = float((centres.min() + centres.max()) / 2)
                self.log(f"[mission 3] crossing y={target_y:.2f}, depth={observed}, "
                         f"{len(self.layouts)} possible layouts")
                pose = self.nav.pose()
                if pose is None or fell():
                    return "respawned" if fell() else "failed"
                if abs(target_y - pose[1]) > 0.10 and not self.drive(pose[0], target_y, heading):
                    return "respawned" if fell() else "failed"
                point = (point[0], target_y)
            if not self.drive(*point, heading):
                self.log(f"[mission 3] segment to {point} stopped at {self.nav.pose()}")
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
                self.stop()
                return self.result()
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
        return MissionResult(self.MISSION, status=FAIL,
                             detail=f"Could not reach walkway {self.route_step + 1} after {MAX_ATTEMPTS} attempts")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
