#!/usr/bin/env python3
"""Cross the shuffled cliff course using the team walking and jumping policies.

The first northern lip and last southern lip never move. For those jumps, use the
widest possible opening and land on the shared floor. The east lane bypasses gaps 2
and 4 in every layout. Measure gap 3 from the head camera before jumping it.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import math  # noqa: E402
import time  # noqa: E402
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformException

from custom.mission_3.gap_vision import measure_middle_gap

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.perception.cones import CONE_SLOTS, goal_for
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.walk_cmd import MIN_MOVE, send as send_cmd  # noqa: E402
from custom.jump.jump_runner import JumpRunner  # noqa: E402

ENTRY_PRE = (14.6, 20.13)         # 0.85 m before the door on its centre line: the last leg is straight west
                                  # (a 75 deg turn at the door carried G1 into the north door post, sim NaN)
ENTRY_IN = (12.3, 20.2)           # just inside the door (strip y 19.60-20.75): turn south here, then walk
                                  # 0.3 m to gap 1 (heading is corrected while walking)
JUMP_X = 12.25
# (gap, northernmost lip, southernmost lip, landing margin, policy distance correction)
OUTER_JUMPS = ((1, 19.60, 18.75, 0.30, 0.08), (5, 12.75, 11.90, 0.45, 0.10))
# The scan point stays on the east bypass or its adjoining floor for every gap order.
EAST_LANE = 12.40
SCAN_Y = (18.15, 17.85)
BEFORE = 0.30
MAX_TARGET = 1.75
ROOM_X_MAX = 13.0                 # cliff room interior x < 13.0 (east wall with both doors)
ROOM_Y = (10.775, 20.75)          # south / north walls
EXIT_OUT = (13.6, 11.375)         # success box x 13.0-14.2, y 10.775-11.975 (strafe there facing south)
SOUTH = -math.pi / 2
MAX_ATTEMPTS = 3
# take-off placement (body frame, facing the gap).  The jump target is recomputed from the measured
# distance to the edge, so a few cm along the jump only shift the take-off, not the landing.
# Rough is fine ("go roughly there and jump"); only the safety limits stay.
POS_TOL = 0.20                    # too far back: a longer jump (MAX_TARGET may cut it a little short)
TOL_CLOSE = 0.08                  # too close to the edge (toe margin ~0.15 m at BEFORE)
TOL_SIDE = 0.10                   # sideways: landings stay >= ~0.15 m from the floor seams (JUMP_XS)
YAW_TOL = math.radians(4.0)       # the jump goes where G1 faces: 9 deg landed 0.57 m sideways (seam)
V_CORRIDOR = 1.8                  # m/s, corridor walk to the entrance (fast policy: 1.96 m/s offline)
V_DRIVE, VY_DRIVE, W_DRIVE = 0.6, 0.4, 1.0     # holonomic moves inside the cliff room (1.0 m/s overshot into gap 3)
V_COLUMN = 0.75                   # m/s, south along the east column to each take-off point (braking 0.6 m/s^2)
VX_BACK = 0.25                    # backwards walking is the least stable

BUNDLE = Path(__file__).resolve().parents[1] / "jump" / "models" / "haic_jump"


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def cone_departure(x, y):
    """M2 판정 상자에서 출발하면 콘 반대쪽으로 직진할 짧은 이탈점을 반환한다."""
    for slot in CONE_SLOTS:
        gx, gy = goal_for(slot)
        if abs(x - gx) <= 0.25 and abs(y - gy) <= 0.25:
            return x, gy - 0.40
    return None


class Mission3(Mission):
    MISSION = 3

    def __init__(self) -> None:
        """보행·점프 정책과 리스폰 후 재시작할 경로 상태를 준비한다."""
        super().__init__()
        self.nav = Navigator(self, v_max=V_CORRIDOR, w_max=1.6)
        bundle = self.policies.get("jump")
        bundle = Path(bundle).parent if bundle is not None else BUNDLE
        self.jr = JumpRunner(self, bundle)
        self.depth_frame = self.intrinsics = self.middle_jump = None
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.respawns = 0
        self.route_step = 0
        self.route_respawns = 0
        from std_msgs.msg import Empty
        self.create_subscription(Empty, "/g1/respawned", self._on_respawned, qos_profile_sensor_data)

    def on_info(self, message):
        """G1 깊이 영상과 정합된 카메라 내부 파라미터를 보관한다."""
        self.intrinsics = message.k

    def on_depth(self, message):
        """도약 구간 관측에 사용할 최신 깊이 프레임을 보관한다."""
        if message.encoding == "32FC1":
            self.depth_frame = message

    def observe_middle(self, start_respawns):
        """정지 상태에서 서로 다른 두 깊이 프레임의 틈 경계가 일치하는지 확인한다."""
        previous = self.depth_frame
        candidate = None
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and self.respawns == start_respawns:
            msg = self.depth_frame
            if msg is previous or msg is None or self.intrinsics is None or not self.localized():
                time.sleep(0.05)
                continue
            previous = msg
            try:
                transform = self._tf().lookup_transform("map", msg.header.frame_id, Time()).transform
            except TransformException:
                continue
            q, t = transform.rotation, transform.translation
            rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            dtype = ">f4" if msg.is_bigendian else "<f4"
            depth = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data),
                               strides=(msg.step, 4))
            edges = measure_middle_gap(depth, self.intrinsics, rotation, [t.x, t.y, t.z])
            if edges is not None and edges == candidate:
                south, north = edges
                self.middle_jump = (3, north, south, 0.45, 0.17)
                self.log(f"[mission 3] depth observed gap 3: y={south:.2f}..{north:.2f}")
                return True
            candidate = edges
        self.log("[mission 3] middle gap not resolved from depth")
        return False

    def _on_respawned(self, _msg):
        self.respawns += 1

    def log(self, text: str) -> None:
        t0 = getattr(self, "_t0", None)             # prefix: seconds since the mission began
        super().log(text if t0 is None else f"{time.monotonic() - t0:6.1f}s {text}")

    # ------------------------------------------------------------------ motion helpers
    def place(self, x, y, yaw, tol=POS_TOL, timeout=8.0) -> bool:
        """Precise stand-still placement: holonomic P control in the body frame."""
        deadline = time.monotonic() + timeout
        good = 0
        r0 = self.respawns
        try:
            while time.monotonic() < deadline:
                if self.respawns != r0:
                    return False
                if not self.localized():
                    self.stop()
                    good = 0
                    time.sleep(0.1)
                    continue
                p = self.m_pose()
                if p is None:
                    continue
                ex, ey, eyaw = x - p[0], y - p[1], wrap(yaw - p[2])
                c, s = math.cos(p[2]), math.sin(p[2])
                bx, by = c * ex + s * ey, -s * ex + c * ey
                if -TOL_CLOSE < bx < tol and abs(by) < TOL_SIDE and abs(eyaw) < YAW_TOL:
                    good += 1
                    if good >= 2:                    # ~0.1 s inside the tolerance
                        return True
                else:
                    good = 0
                vx = max(-0.3, min(0.3, 1.0 * bx))     # slow final approach: a fast stop spoils the jump
                vy = max(-0.25, min(0.25, 1.0 * by))
                wz = max(-0.8, min(0.8, 1.5 * eyaw))
                # the walking policy ignores small commands: push at least MIN_MOVE (short pulses)
                if not -TOL_CLOSE * 0.5 < bx < tol * 0.5 and abs(vx) < MIN_MOVE[0]:
                    vx = math.copysign(MIN_MOVE[0], bx)
                if abs(by) > TOL_SIDE * 0.5 and abs(vy) < MIN_MOVE[1]:
                    vy = math.copysign(MIN_MOVE[1], by)
                if abs(eyaw) > YAW_TOL * 0.5 and abs(wz) < MIN_MOVE[2]:
                    wz = math.copysign(MIN_MOVE[2], eyaw)
                send_cmd(self, vx, vy, wz)          # real m/s, rad/s
                time.sleep(0.05)
            return False
        finally:
            self.stop()

    def drive(self, x, y, yaw, tol=0.12, timeout=30.0, vmax=V_DRIVE, vy_max=VY_DRIVE,
              yaw_tol=math.radians(10.0), through=False) -> bool:
        """Fast holonomic move (no turning to face the goal): body-frame P control, slows near the goal.
        through=True: a waypoint -- no braking, return within tol and keep walking (no stop)."""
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
                if d < tol and (through or abs(eyaw) < yaw_tol):
                    return True
                c, s = math.cos(p[2]), math.sin(p[2])
                bx, by = c * ex + s * ey, -s * ex + c * ey
                # m/s; smaller commands do not move the policy. Braking profile above 0.6 m/s
                # (constant deceleration), the old P ramp below it
                sp = vmax if through else max(MIN_MOVE[0], min(1.5 * d, 0.6) if vmax <= 0.6 else
                         min(vmax, max(1.5 * d, math.sqrt(2.0 * 0.6 * max(0.0, d - 0.15)))))
                # gentle start (right after a landing G1 is still unsteady: starting at 0.9 m/s it
                # stumbled, turned 25 deg and fell beside gap 2) and slow while badly off heading
                sp = min(sp, 0.3 + 0.6 * (time.monotonic() - t_start))
                if abs(eyaw) > math.radians(15.0):
                    sp = min(sp, 0.3)
                vx, vy = bx / max(d, 1e-6) * sp, by / max(d, 1e-6) * sp
                scale = max(vx / vmax, -vx / VX_BACK, abs(vy) / vy_max, 1.0)  # straight line, inside the speed box
                vx, vy = vx / scale, vy / scale
                wz = max(-W_DRIVE, min(W_DRIVE, 1.5 * eyaw))
                send_cmd(self, vx, vy, wz)          # real m/s, rad/s
                time.sleep(0.05)
            return False
        finally:
            if not through:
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
    def jump_gap(self, gap, north, south, margin, bias, start_respawns):
        """추정한 도약 위치에 정렬한 뒤 팀 점프 정책으로 건너간다."""
        takeoff = north + BEFORE
        # Landings can drift west of the east bypass. Move sideways on the
        # landing strip before walking south over the next even-numbered gap.
        pose = self.nav.pose()
        if pose is None:
            return False
        if pose[0] < JUMP_X - TOL_SIDE and not self.drive(EAST_LANE, pose[1], SOUTH, tol=0.08):
            return False
        if not self.drive(JUMP_X, takeoff + 0.05, SOUTH, tol=0.08, vmax=V_COLUMN, yaw_tol=YAW_TOL):
            return False
        self.nav.settle(0.8)
        # For the widest observed gap trim the learned overshoot correction to stay in range.
        bias = min(bias, MAX_TARGET - (takeoff - south + margin) - 0.05)
        far = min(POS_TOL, MAX_TARGET - (takeoff - south + margin + bias))

        def ready(pose):
            """위치 추정과 점프 거리로 도약 가능한 자세인지 확인한다."""
            return (pose is not None and self.localized() and self.respawns == start_respawns
                    and -TOL_CLOSE <= pose[1] - takeoff <= far
                    and abs(pose[0] - JUMP_X) <= TOL_SIDE
                    and abs(wrap(SOUTH - pose[2])) <= YAW_TOL + math.radians(1))
        pose = self.nav.pose()
        if not ready(pose):
            if self.respawns != start_respawns:
                return False
            self.place(JUMP_X, takeoff, SOUTH, tol=far, timeout=6.0)
            self.nav.settle(0.8)
            pose = self.nav.pose()
            if not ready(pose):
                self.log(f"[mission 3] gap {gap}: takeoff alignment failed at {pose}")
                return False
        distance = pose[1] - south + margin + bias
        self.log(f"[mission 3] gap {gap}: jump {distance:.2f} m")
        result = self.jr.jump(distance)
        self.nav.settle(1.0)
        if not self.nav.wait_localized(timeout=20.0) or self.respawns != start_respawns:
            return False
        pose = self.nav.pose()
        self.log(f"[mission 3] gap {gap}: {result.reason}, localized landing {pose}")
        return result.ok and pose is not None and pose[1] < south - 0.05 and self.respawns == start_respawns

    def attempt(self, start_respawns) -> str:
        """공식 입구부터 출구까지 진행하고, 중단 시 마지막으로 완료한 구간을 기억한다."""
        def fell():
            """이번 시도 이후의 공개 리스폰 이벤트를 확인한다."""
            return self.respawns != start_respawns

        if self.route_respawns != start_respawns:
            self.route_step = 0
            self.route_respawns = start_respawns
            self.middle_jump = None
        if not self.nav.wait_localized(timeout=20.0):
            return "respawned" if fell() else "failed"
        exit_step = 5
        while self.route_step <= exit_step and not fell():
            step = self.route_step
            if step == 0:
                pose = self.nav.pose()
                departure = cone_departure(*pose[:2]) if pose is not None else None
                if departure is not None:
                    self.log(f"[mission 3] leaving cone box from {pose[:2]} towards {departure}")
                    if not self.drive(*departure, pose[2], tol=0.07, timeout=12.0) or fell():
                        return "respawned" if fell() else "failed"
                    self.nav.settle(0.5)
                    pose = self.nav.pose()
                at_door = (pose is not None and 12.0 < pose[0] < ENTRY_PRE[0] + 0.3
                           and abs(pose[1] - ENTRY_PRE[1]) < 0.35)
                ok = at_door or self.nav.go_to(*ENTRY_PRE, tol=0.15, timeout=150.0,
                                                final_yaw=math.pi, abort=fell)
                if ok and not fell():
                    ok = self.drive(*ENTRY_IN, math.pi, tol=0.10, vmax=0.45)
            elif step in (1, 3, 4):
                jump = {1: OUTER_JUMPS[0], 3: self.middle_jump, 4: OUTER_JUMPS[1]}[step]
                pose = self.nav.pose()
                # A delayed localization update after a landing can arrive on the next attempt.
                ok = (pose is not None and pose[0] < ROOM_X_MAX and ROOM_Y[0] < pose[1] < jump[2] - 0.05)
                if not ok:
                    ok = self.jump_gap(*jump, start_respawns)
            elif step == exit_step:
                ok = self.drive(*EXIT_OUT, SOUTH, tol=0.22, vy_max=0.45)
            else:
                ok = False
                pose = self.nav.pose()
                if pose is None or not self.drive(EAST_LANE, pose[1], SOUTH, tol=0.10):
                    return "respawned" if fell() else "failed"
                for y in SCAN_Y:
                    if not self.drive(EAST_LANE, y, SOUTH, tol=0.10, vmax=0.5) or fell():
                        break
                    self.nav.settle(0.7)
                    ok = self.observe_middle(start_respawns)
                    if ok:
                        break
            if not ok or fell():
                return "respawned" if fell() else "failed"
            self.route_step += 1
        self.nav.settle(0.4)
        return "respawned" if fell() else "ok"

    def run(self) -> MissionResult:
        """중단된 구간을 재시도하고 경로를 완료했을 때 공식 판정을 요청한다."""
        self.begin_mission(3)
        t0 = self._t0 = time.monotonic()
        for k in range(MAX_ATTEMPTS):
            r = self.attempt(self.respawns)
            self.log(f"[mission 3] attempt {k + 1}: {r} ({time.monotonic() - t0:.0f} s)")
            if r == "ok":
                self.stop()
                return self.result()
            if r == "failed":                         # e.g. the localizer did not re-lock after a landing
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
                             detail=f"Jump course stopped at step {self.route_step} after {MAX_ATTEMPTS} attempts")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
