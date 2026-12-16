#!/usr/bin/env python3
"""Mission 3: cliff course. Walk in through the entrance door, go south (-y) along the east
column (x 11.85-13), jump only the gaps at positions 1, 3 and 5, walk out through the exit door.

The gaps at positions 2 and 4 only span x 5.5-11.85 (README), so the east column has floor beside
them: walking south there (WALK_X) passes them without a jump.

12/4 hidden rule: the gap ORDER is random (widths fixed). The y band of every gap follows from the
order, which gap_finder.py fits to head-LiDAR points once G1 stands inside the entrance (re-fitted
after every landing with the new view). The stock numbers below are only the fallback.

Geometry (README, world m): gaps span y [lo, hi]; gaps 1, 3, 5 cover x 6.65-13 and gaps 2, 4
cover x 5.5-11.85. Between gaps there is a 1.15 m strip of floor. For each gap: stand with the
pelvis BEFORE m behind the near edge, facing -y, jump gap + BEFORE + PAST so the pelvis lands
PAST m beyond the far edge.

Each floor strip is built from two triangular collision prisms whose diagonal seam crosses
the strip; standing or landing on the seam makes a foot catch the edge (offline: gap 2 at
x = 11.0 failed 2/6 even without latency, 6/6 at x = 7.15). JUMP_XS puts every take-off and
landing >= 0.25 m away from a seam; between jumps G1 walks south at WALK_X.

A fall into a gap respawns G1 at (16, 11) (+30 s); we then start over from the entrance,
at most MAX_ATTEMPTS times in total (the whole run only allows 2 respawns). If a retry starts
with G1 still inside the room (no respawn), it carries on from there instead: a planned path back
to the entrance would cut across the gaps.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import math  # noqa: E402
import os  # noqa: E402
import numpy as np  # noqa: E402
import time  # noqa: E402

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.perception.cones import CONE_SLOTS, goal_for
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.walk_cmd import MIN_MOVE, send as send_cmd  # noqa: E402
from custom.navigation.stance_turn import turn_to_stopped  # noqa: E402
from custom.jump.jump_runner import JumpRunner  # noqa: E402
from custom.mission_3.gap_finder import (GapFinder, cloud_to_map, cloud_xyz, describe,  # noqa: E402
                                         gap_bands, jump_bias, GAP_WIDTHS)

ENTRY_PRE = (14.6, 20.13)         # 0.85 m before the door on its centre line: the last leg is straight west
                                  # (a 75 deg turn at the door carried G1 into the north door post, sim NaN)
V_ENTRY = float(os.environ.get("M3_V_ENTRY", "0.6"))   # m/s through the entrance door (was 0.45)
ENTRY_IN = (12.3, 20.2)           # just inside the door (strip y 19.60-20.75): turn south here, then walk
                                  # 0.3 m to gap 1 (heading is corrected while walking)
GAP_IDS = (1, 3, 5)                # positions jumped in the east column
SCAN_S = 1.2                      # s of LiDAR clouds for the gap-order fit at the entrance
JUMP_XS = (12.25, 12.25, 12.25)  # take-off x per gap, east column (gap 3 was 12.05 for a collision seam: the
                                  # walk there veered west towards gap 2, 12/4 trying 12.25)
WALK_X = 12.4                     # walk south here between jumps: >= 0.5 m east of gaps 2 / 4 (x <= 11.85)
BEFORE = 0.30                     # pelvis behind the near edge at take-off (toe ~0.15 m behind)
PAST = 0.45                       # planned pelvis landing beyond the far edge
MAX_TARGET = 1.75                 # trained up to 2.0 m; a 1.89 m jump landed too hard and tumbled (real sim)
# extra jump length per gap WIDTH: gap_finder.jump_bias (stock course: 0.35 m -> 0.40, 0.65 -> 0.17,
# 0.85 -> 0.10 with the IMU-synced runner)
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
MARCH_VX = float(os.environ.get("M3_MARCH_VX", "0.22"))  # m/s real = 0.11 policy units: gait phase on
MARCH_S = float(os.environ.get("M3_MARCH_S", "1.0"))   # s of marching in place when the feet stay apart
STAND_VX = 0.004                  # m/s real: above the wrapper idle deadband, far below any motion
STAND_S = float(os.environ.get("M3_STAND_S", "1.5"))   # s of standing mode before each jump (0: off)
SQUARE_OK_CM = 3.0                # left-right fore/aft offset accepted without a march
MARCH_TRIES = int(os.environ.get("M3_MARCH_TRIES", "1"))   # marches while apart (3 crept 0.5-0.8 m into gap 1, 12/16)
MARCH_MIN_S = 0.4                 # s: march at least this long (the gait has started stepping)
MARCH_MAX_S = float(os.environ.get("M3_MARCH_MAX_S", "1.0"))   # s: give up on one march
SQUARE_STOP_CM = float(os.environ.get("M3_SQUARE_STOP_CM", "1.5"))   # stop marching inside this
MARCH_DRIFT = 0.05                # m: stop marching once G1 has crept this far
STAND_S_AFTER = float(os.environ.get("M3_STAND_S_AFTER", "1.0"))     # s standing after a march
V_CORRIDOR = float(os.environ.get("M3_V_CORRIDOR", "1.0"))   # m/s (main 0.65; 1.5 overshot the cone-room exit 3/3 with the sensor walk node, 12/16)
V_DRIVE, VY_DRIVE, W_DRIVE = 0.6, 0.4, 1.0     # holonomic moves inside the cliff room (1.0 m/s overshot into gap 3)
V_COLUMN = 0.75                   # m/s, south along the east column to each take-off point (braking 0.6 m/s^2)
VX_BACK = 0.25                    # backwards walking is the least stable

BUNDLE = Path(__file__).resolve().parents[1] / "jump" / "models" / "haic_jump"


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def far_takeoff_tolerance(width, bias):
    """Allow the target distance to absorb a stand farther back up to MAX_TARGET."""
    spare = MAX_TARGET - (BEFORE + width + PAST + bias) - 0.02
    return max(0.04, min(POS_TOL, spare)) + 0.05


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
        """점프 정책과 절벽 배치를 관측할 LiDAR 구독을 준비한다."""
        super().__init__()
        self.nav = Navigator(self, v_max=V_CORRIDOR, w_max=1.6)
        bundle = self.policies.get("jump")
        bundle = Path(bundle).parent if bundle is not None else BUNDLE
        self.jr = JumpRunner(self, bundle)
        self.respawns = 0
        from std_msgs.msg import Empty
        from sensor_msgs.msg import PointCloud2
        from rclpy.qos import qos_profile_sensor_data
        self.create_subscription(Empty, "/g1/respawned", self._on_respawned, qos_profile_sensor_data)
        self._cloud = None                          # (monotonic, PointCloud2), latest head LiDAR scan
        self.create_subscription(PointCloud2, "/lidar/points", self._on_cloud, qos_profile_sensor_data)
        self.finder = GapFinder()                   # the gap order does not change on a respawn
        self.order = None                           # fitted gap order (entrance -> exit)
        self.first_gap_confirmed = False

    def _on_cloud(self, msg):
        """배치 추정에 사용할 최신 LiDAR 관측을 저장한다."""
        self._cloud = (time.monotonic(), msg)

    # ------------------------------------------------------------------ gap order
    def scan_gaps(self, seconds=SCAN_S, *, first_gap=False) -> None:
        """Add the LiDAR clouds of the next `seconds` (G1 standing, localized) and refit the order."""
        from rclpy.time import Time
        from rclpy.duration import Duration
        end = time.monotonic() + seconds
        last = self._cloud if first_gap else None
        while time.monotonic() < end:
            c = self._cloud
            if c is None or c is last or not self.localized():
                time.sleep(0.03)
                continue
            last = c
            msg = c[1]
            try:                                     # the pose when the cloud was taken
                tf = self._tf().lookup_transform("map", msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp),
                                                 timeout=Duration(seconds=0.2)).transform
            except Exception:                        # noqa: BLE001 - tf2 lookup errors
                self._tf_late = getattr(self, "_tf_late", 0) + 1
                try:
                    tf = self._tf().lookup_transform("map", msg.header.frame_id, Time(),
                                                     timeout=Duration(seconds=0.2)).transform
                except Exception:                    # noqa: BLE001
                    continue
            pts = cloud_to_map(cloud_xyz(msg), tf)
            origin = (tf.translation.x, tf.translation.y, tf.translation.z)
            self.finder.add(pts, origin=origin)
            dump = os.environ.get("GAP_DUMP")             # debug: save the clouds for offline fits
            if dump:
                self._dump_k = getattr(self, "_dump_k", 0) + 1
                np.savez_compressed(f"{dump}_{self._dump_k:03d}.npz", pts=pts.astype(np.float32),
                                    origin=np.array(origin))
        if self.finder.n_clouds == 0:
            self.log("[mission 3] gap scan: no clouds, keeping " +
                     ("the stock order" if self.order is None else "the last fit"))
            return
        order, c0, c1, n = self.finder.fit(focus_gap=0 if first_gap else None)
        if first_gap:
            self.first_gap_confirmed = self.finder.n_clouds >= 3 and c1 - c0 > 1
        if self.order is not None and tuple(order) != tuple(self.order):
            self.log(f"[mission 3] gap order changed: {describe(self.order)} -> {describe(order)}")
        self.order = tuple(order)
        comparison = "next first width" if first_gap else "next"
        self.log(f"[mission 3] gap order {describe(order)} (cost {c0:.0f}, {comparison} {c1:.0f}, "
                 f"{n:.0f} pts, {self.finder.n_clouds} clouds, {self.finder.n_dropped} dropped, "
                 f"{getattr(self, '_tf_late', 0)} latest-tf) floor/pit N->S: {self.finder.coverage()}")

    def course(self):
        """[(y lo, y hi, width)] of the gaps at positions 1, 3, 5 for the current order."""
        order = self.order or GAP_WIDTHS
        bands = gap_bands(order)
        return [(bands[i - 1][0], bands[i - 1][1], order[i - 1]) for i in GAP_IDS]

    def _on_respawned(self, _msg):
        self.respawns += 1

    def log(self, text: str) -> None:
        t0 = getattr(self, "_t0", None)             # prefix: seconds since the mission began
        super().log(text if t0 is None else f"{time.monotonic() - t0:6.1f}s {text}")

    # ------------------------------------------------------------------ motion helpers
    def _stance_fore(self):
        q = self.jr.last_q
        return None if q is None else 100.0 * self.jr.stance(q)["fore"]

    def _hold_cmd(self, vx, seconds):
        until = time.monotonic() + seconds
        r0 = self.respawns
        try:
            while time.monotonic() < until and self.respawns == r0:
                send_cmd(self, vx, 0.0, 0.0)
                time.sleep(0.04)
        finally:
            self.stop()

    def square_feet(self):
        """Square the feet before the jump ramp (the wrapper's idle hold freezes them where the gait
        stopped, left foot 3-14 cm ahead; squaring them in the ramp turns the pelvis and the jump goes
        diagonal). Standing mode first (a tiny command keeps the walking policy running, gait phase
        off); if still apart, one march in place (gait phase on, below the 0.2 m/s start-up dead zone)
        and standing mode again."""
        fmt = lambda f: "?" if f is None else f"{f:+.1f}"          # noqa: E731
        f0 = self._stance_fore()
        self._hold_cmd(STAND_VX, STAND_S)
        self.nav.settle(0.3)
        f1 = self._stance_fore()
        msg = f"[mission 3] squaring feet: left ahead {fmt(f0)} -> {fmt(f1)} cm"
        f = f1
        for _ in range(MARCH_TRIES if MARCH_S > 0 else 0):
            if f is None or abs(f) <= SQUARE_OK_CM:
                break
            # A fixed-length march stops at a random gait phase (12/16: 36 of 79 marches ended
            # further apart). March until the swing foot passes the other one, then stand.
            caught = self._march_until_square()
            self._hold_cmd(STAND_VX, STAND_S_AFTER)
            self.nav.settle(0.3)
            f = self._stance_fore()
            msg += f" -> march{'' if caught is None else f' (stop at {caught:+.1f})'} -> {fmt(f)} cm"
        self.log(msg)

    def _march_until_square(self):
        """March in place; stop as soon as the feet pass each other. -> offset at the stop, or None."""
        t0 = time.monotonic()
        r0 = self.respawns
        p0 = self.nav.pose(0.05)
        try:
            while time.monotonic() - t0 < MARCH_MAX_S and self.respawns == r0:
                send_cmd(self, MARCH_VX, 0.0, 0.0)
                time.sleep(0.02)
                p = self.nav.pose(0.05)
                if p0 is not None and p is not None and math.dist(p0[:2], p[:2]) > MARCH_DRIFT:
                    return None
                if time.monotonic() - t0 < MARCH_MIN_S:
                    continue
                f = self._stance_fore()
                if f is not None and abs(f) <= SQUARE_STOP_CM:
                    return f
            return None
        finally:
            self.stop()

    def place(self, x, y, yaw, tol_far, timeout=18.0):
        """Correct one take-off axis per short pulse and remeasure only after the gait settles."""
        deadline = time.monotonic() + timeout
        r0 = self.respawns
        stretch, last = 1.0, None        # pulses lengthen while G1 does not move (standing feet)
        while self.respawns == r0:
            p = self.m_pose() if self.localized() else None
            if p is None:
                if time.monotonic() >= deadline:
                    break
                self.nav.settle(0.2)
                continue
            dx, dy = x - p[0], y - p[1]
            eyaw = wrap(yaw - p[2])
            y_ok = -tol_far <= dy <= TOL_CLOSE
            x_ok = abs(dx) <= TOL_SIDE
            if y_ok and x_ok and abs(eyaw) <= YAW_TOL + math.radians(1):
                return p
            if time.monotonic() >= deadline:
                break  # Evaluate the final settled pose without sending another pulse.
            vx = vy = wz = 0.0
            turn_first = -tol_far - 0.12 <= dy <= TOL_CLOSE and abs(eyaw) > math.radians(20)
            if (y_ok and x_ok) or turn_first:
                # Turn first only near the take-off band. Repeated turns can drift
                # north, so recover distance from the wall before turning again.
                wz = math.copysign(MIN_MOVE[2], eyaw)
                duration = min(0.22, max(0.10, 0.55 * abs(eyaw) / abs(wz)))
            else:
                if not y_ok:
                    dx = 0.0
                    dy += (tol_far - TOL_CLOSE) / 2
                else:
                    dy = 0.0
                distance = math.hypot(dx, dy)
                c, sn = math.cos(p[2]), math.sin(p[2])
                speed = max(MIN_MOVE[:2])
                vx, vy = speed * (c * dx + sn * dy) / distance, speed * (-sn * dx + c * dy) / distance
                duration = min(0.35, max(0.14, 0.55 * distance / speed))
            if last is not None:
                moved = math.hypot(p[0] - last[0], p[1] - last[1]) > 0.02 or abs(wrap(p[2] - last[2])) > math.radians(2)
                stretch = 1.0 if moved else min(stretch * 1.6, 4.0)
            last = p
            duration *= stretch
            self.log(f"[mission 3] adjust ({p[0]:.2f}, {p[1]:.2f}, {math.degrees(p[2]):.1f} deg), "
                     f"pulse ({vx:.2f}, {vy:.2f}, {wz:.2f}) for {duration:.2f}s")
            until = min(deadline, time.monotonic() + duration)
            try:
                while self.respawns == r0 and time.monotonic() < until:
                    send_cmd(self, vx, vy, wz)
                    time.sleep(0.04)
            finally:
                self.stop()
            self.nav.settle(0.8)
        return None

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
    def attempt(self, start_respawns) -> str:
        """One try from wherever G1 is. Returns 'ok', 'respawned' or 'failed'."""
        def fell():
            """이번 시도 이후의 공개 리스폰 이벤트를 확인한다."""
            return self.respawns != start_respawns

        # decide inside / outside on a locked pose: before the lock pose() is None or stale, and
        # the fallback (plan to the entrance) is exactly the path across the gaps
        if not self.nav.wait_localized(timeout=20.0):
            return "respawned" if fell() else "failed"
        p = self.nav.pose()
        if p is not None and p[0] < ROOM_X_MAX and ROOM_Y[0] < p[1] < ROOM_Y[1]:
            # still inside (no respawn): never plan back to the entrance -- that path crosses the
            # gaps. Gaps are bands in y, so a move east at the same y stays on this strip; then
            # carry on with the gaps still south of G1.
            if self.order is None:
                self.scan_gaps()
            first = sum(1 for lo, hi, _w in self.course() if p[1] < 0.5 * (lo + hi))
            self.log(f"[mission 3] still inside at ({p[0]:.2f}, {p[1]:.2f}): "
                     f"carrying on from gap {GAP_IDS[first] if first < len(GAP_IDS) else 'exit'}")
            if first > 0 and not self.drive(WALK_X, p[1], SOUTH, tol=0.15):
                return "respawned" if fell() else "failed"
        else:
            first = 0
            departure = cone_departure(*p[:2]) if p is not None else None
            if departure is not None:
                self.log(f"[mission 3] leaving cone box from {p[:2]} towards {departure}")
                if not self.drive(*departure, p[2], tol=0.07, timeout=12.0) or fell():
                    return "respawned" if fell() else "failed"
                self.nav.settle(0.5)
                # Cross the cone-room doorway on its centre line before turning
                # west. The diagonal shortcut leaves only 0.30 m wall clearance.
                # one path through the doorway point to the entrance approach (no stop between:
                # nav brakes to ~0.5 m/s for the 90 deg corner)
                if not self.nav.go_to(15.5, 21.8, then=((15.5, 20.25), ENTRY_PRE), tol=0.15,
                                      final_yaw=math.pi, abort=fell):
                    return "respawned" if fell() else "failed"
                p = self.nav.pose()
            at_door = (p is not None and 12.0 < p[0] < ENTRY_PRE[0] + 0.3
                       and abs(p[1] - ENTRY_PRE[1]) < 0.35)
            if not at_door:
                reached = self.nav.go_to(*ENTRY_PRE, tol=0.15, timeout=150.0, final_yaw=math.pi, abort=fell)
                if not reached and start_respawns and not fell():
                    self.log("[mission 3] replanning the entrance approach after respawn")
                    self.nav.settle(0.6)
                    reached = self.nav.go_to(*ENTRY_PRE, tol=0.15, timeout=60.0, final_yaw=math.pi, abort=fell)
                if not reached:
                    return "respawned" if fell() else "failed"
            if fell() or not self.drive(*ENTRY_IN, math.pi, tol=0.10, vmax=V_ENTRY) or fell():
                return "respawned" if fell() else "failed"
            self.log("[mission 3] inside")
            self.nav.settle(0.5)
            if self.localized() and not fell():
                # The entrance rotation can coast out of tolerance. Confirm the
                # stopped heading before scanning, then let place() align the feet.
                turned = turn_to_stopped(self.nav, SOUTH, tol_deg=6.0, timeout=10.0, label="mission 3")
                pose = self.nav.pose()
                if pose is not None:
                    self.log(f"[mission 3] entrance turn {'settled' if turned else 'incomplete'} "
                             f"at {math.degrees(pose[2]):.1f} deg")
            if fell():
                return "respawned"
            self.scan_gaps(first_gap=True)            # standing on the first walkway, the room ahead
        for k, jx in enumerate(JUMP_XS):
            if k < first:
                continue
            lo, hi, width = self.course()[k]
            bias = jump_bias(width)
            i = GAP_IDS[k]
            ty = hi + BEFORE
            tol_far = far_takeoff_tolerance(width, bias)
            p = self.nav.pose()
            if p is None:
                return "respawned" if fell() else "failed"
            if k == 0:
                # The entrance is already on the take-off strip. A diagonal
                # through-waypoint here carries the walking gait towards gap 1.
                self.log(f"[mission 3] gap 1: aligning from rest at ({p[0]:.2f}, {p[1]:.2f})")
            else:
                if p[0] < WALK_X - 0.25:                   # keep clear of gaps 2 / 4 (x <= 11.85) going south
                    # step east and on without stopping (a waypoint 0.3 m south, same strip)
                    if not self.drive(WALK_X, p[1] - 0.3, SOUTH, tol=0.15, vmax=0.5, through=True):
                        return "respawned" if fell() else "failed"
                # Reach the back of the take-off band under the continuous gait.
                # Short standstill pulses often make no forward progress here.
                approach_y = ty + tol_far + 0.02
                if not self.drive(jx, approach_y, SOUTH, tol=0.08, vmax=V_COLUMN, yaw_tol=math.pi):
                    return "respawned" if fell() else "failed"
            self.nav.settle(0.8)

            p = self.place(jx, ty, SOUTH, tol_far)
            if fell():
                return "respawned"
            if k == 0 and not self.first_gap_confirmed:
                self.log("[mission 3] gap 1: checking uncertain width from the take-off stance")
                self.scan_gaps(seconds=2 * SCAN_S, first_gap=True)
                if fell() or not self.first_gap_confirmed:
                    self.log("[mission 3] gap 1: width still uncertain, holding position")
                    return "respawned" if fell() else "failed"
                lo, hi, width = self.course()[k]
                bias = jump_bias(width)
                p = self.place(jx, hi + BEFORE, SOUTH, far_takeoff_tolerance(width, bias))
            if p is None or fell():
                self.log(f"[mission 3] gap {i}: take-off pose outside limits, holding position")
                return "respawned" if fell() else "failed"
            before = p[1] - hi                       # measured distance behind the edge
            target = min(before + (hi - lo) + PAST + bias, MAX_TARGET)
            self.log(f"[mission 3] gap {i} ({hi - lo:.2f} m): at ({p[0]:.2f}, {p[1]:.2f}, "
                     f"{math.degrees(p[2]):.0f} deg), {before:.2f} m before edge -> jump {target:.2f} m")
            if STAND_S > 0 and not fell():
                # The wrapper's idle hold freezes the feet where the gait stopped (left foot 3-14 cm
                # ahead); squaring them in the jump ramp turns the pelvis and the jump goes diagonal.
                self.square_feet()
                q = self.nav.pose()
                if q is None or fell():
                    return "respawned" if fell() else "failed"
                if q[1] - hi < BEFORE - TOL_CLOSE or abs(q[0] - jx) > TOL_SIDE + 0.05:
                    self.log(f"[mission 3] gap {i}: moved to ({q[0]:.2f}, {q[1]:.2f}) while squaring, holding")
                    return "failed"
                p = q
                before = p[1] - hi
                target = min(before + (hi - lo) + PAST + bias, MAX_TARGET)
                self.log(f"[mission 3] gap {i}: after squaring at ({p[0]:.2f}, {p[1]:.2f}, "
                         f"{math.degrees(p[2]):.0f} deg), {before:.2f} m before edge -> jump {target:.2f} m")
            r = self.jr.jump(target)
            self.log(f"[mission 3] gap {i}: {r.reason}, max tilt {r.max_tilt_deg:.0f} deg")
            if self.jr.requested and r.reason != "no /joint_states or /imu":
                previous = None
                largest_gap = 0.0
                gap_phase = None
                for stamp, stage, phase, _, _, tilt, *_ in self.jr.trace:
                    if tilt > 45:
                        break
                    if stage != "policy" or stamp < self.jr.t_req:
                        continue
                    if previous is not None and stamp - previous > largest_gap:
                        largest_gap = stamp - previous
                        gap_phase = phase
                    previous = stamp
                self.log(f"[mission 3] gap {i}: after request before 45 deg, "
                         f"largest sample interval {largest_gap * 1000:.0f} ms (phase {gap_phase})")
            if fell() or not r.ok:
                # a fall respawns G1 after 5 s (sim) below 0.3 m, ~15 s wall at the sim's real-time
                # factor: wait for it rather than walk blind
                end = time.monotonic() + 30.0
                while not fell() and time.monotonic() < end:
                    self.stop()
                    time.sleep(0.1)
                if fell():
                    return "respawned"
            # the landing tilts the lidar (pitch ~20 deg): let the localizer re-lock, and the walking
            # policy settle after the jump policy hands back, before moving
            self.nav.settle(1.0)
            if not self.nav.wait_localized(timeout=20.0):
                return "respawned" if fell() else "failed"
            self.log(f"[mission 3] gap {i}: localized again")
            if k + 1 < len(JUMP_XS):
                self.scan_gaps(0.6)                   # closer view of the gaps still ahead
            p = self.nav.pose()
            if p is not None:
                self.log(f"[mission 3] gap {i}: landed at ({p[0]:.2f}, {p[1]:.2f}), "
                         f"{lo - p[1]:.2f} m past the edge (planned {PAST:.2f})")
                if lo - p[1] < 0.30:
                    # short landing, heels near the edge: first step straight south onto the strip
                    # (a 1.15 m strip; straight south keeps clear of gaps 2 / 4 beside it)
                    self.log(f"[mission 3] gap {i}: close to the edge, stepping south first")
                    if not self.drive(p[0], lo - PAST, SOUTH, tol=0.10):
                        return "respawned" if fell() else "failed"
            if fell():
                return "respawned"
        self.log("[mission 3] last jump done, to the exit")
        # last strip -> exit door
        # strafe east through the exit door at the policy's full sideways speed; the exit box is
        # 1.2 m wide in x, so stop on entering it
        if not self.drive(*EXIT_OUT, SOUTH, tol=0.22, vy_max=0.45):
            return "respawned" if fell() else "failed"
        self.nav.settle(0.3)
        return "ok"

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
            self.nav.settle(1.0)
            # A pose can return before the localizer has locked again, or still
            # refer to the old location. Wait for both before using another attempt.
            end = time.monotonic() + 75.0
            while time.monotonic() < end:
                p = self.nav.pose(1.0) if self.localized() else None
                if p is not None and math.hypot(p[0] - 16.0, p[1] - 11.0) < 1.0:
                    break
                self.nav.settle(0.2)
        self.stop()
        return MissionResult(self.MISSION, status=FAIL,
                             detail=f"Jump course stopped after {MAX_ATTEMPTS} attempts")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission3))
