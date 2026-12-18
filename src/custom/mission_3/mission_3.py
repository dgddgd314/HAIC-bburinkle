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
BEFORE = float(os.environ.get("M3_BEFORE", "0.30"))   # pelvis behind the near edge at take-off (toe ~0.15 m behind; 0.30 -> 0.35 on 12/17)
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
MIN_BEFORE = float(os.environ.get("M3_MIN_BEFORE", "0.25"))                  # m: absolute nearest take-off (toe ~0.07 m from the edge); the march
                                  # in place creeps 3-6 cm forward (12/17: the old BEFORE - TOL_CLOSE
                                  # limit moved to 0.27 with BEFORE 0.35 and held every take-off)
TOL_CLOSE = float(os.environ.get("M3_TOL_CLOSE", "0.05"))  # 12/17: band 0.25..0.35 (user)                  # too close to the edge (toe margin ~0.15 m at BEFORE)
SIDE_STEP = float(os.environ.get("M3_SIDE_STEP", "9"))   # m: x off by more -> short side step first
SLOW_V = float(os.environ.get("M3_SLOW_V", "0.21"))   # m/s near the band (gait stays on >= 0.2 m/s real)
SLOW_D = float(os.environ.get("M3_SLOW_D", "0.30"))   # m: slow down this close to the goal
SLOW_AFTER = float(os.environ.get("M3_SLOW_AFTER", "0.3"))  # 12/17: 0.5 -> 0.3                  # s at full speed first (starting from standing needs >= 0.25 m/s)
RIGHT_LAST = os.environ.get("M3_RIGHT_LAST", "0") == "1"   # forward creep: stop with the right foot ahead
RIGHT_CM = 0.0                    # cm the right foot must be ahead of the left at the stop (any amount)
RIGHT_WIN = 0.07                  # m: may stop this much early to catch the right step (gait 0.6 s,
                                  # ~13 cm per cycle at 0.21 m/s); the band's near limit stays a hard stop
ONE_ALIGN = os.environ.get("M3_ONE_ALIGN", "1") == "1"   # one walk in, then jump from any safe spot
ONE_FAR = float(os.environ.get("M3_ONE_FAR", "0.35"))   # m: farthest take-off accepted after one walk
SHORT_MIN_S = 0.3                 # s of stepping before a short walk in may stop
MAX_ALIGN = int(os.environ.get("M3_MAX_ALIGN", "3"))   # alignment walks before jumping anyway
FEET_MAX_CM = float(os.environ.get("M3_FEET_MAX_CM", "6.0"))   # cm fore/aft: more -> walk in again
HARD_MIN = -1.0                   # 12/17 user: always jump, even very near the edge (was 0.20)
BACKUP_REL = 0.20                 # m back from where it stands when it walked in too near the edge
SIDE_STEPS = 2                    # at most this many side steps per take-off
TOL_SIDE = 0.10                   # sideways: landings stay >= ~0.15 m from the floor seams (JUMP_XS)
LAND_CHECK = os.environ.get("M3_LAND_CHECK", "0") == "1"   # predicted-landing re-approach (off)
MARCH_ONCE = os.environ.get("M3_MARCH_ONCE", "0") == "1"   # one march in place at the take-off (12/17: tried, removed by user)
LAND_SIDE_TOL = 0.15              # m: predicted landing x off the take-off column -> come in again
FEET = os.environ.get("M3_FEET", "0") == "1"   # foot squaring in creep (12/17: off by user choice)
# gap 1 (right after the entrance turn): take-offs faced -85.7 deg on average (49 jumps) and landed
# 6 cm east; gaps 3 / 5 faced -90. Turn a little further for the first jump only.
FIRST_YAW = math.radians(float(os.environ.get("M3_FIRST_YAW_DEG", "0")))   # 12/17: 4 -> 0 (user)
YAW_TOL = math.radians(4.0)       # the jump goes where G1 faces: 9 deg landed 0.57 m sideways (seam)
BACKUP_M = float(os.environ.get("M3_BACKUP_M", "0.125"))   # m: creep back-up before coming in again
CREEP_FAR = float(os.environ.get("M3_CREEP_FAR", "0.05"))                  # m: creep aims at a take-off at most this far behind BEFORE
CREEP = os.environ.get("M3_CREEP", "1") == "1"   # continuous slow take-off alignment before pulses
MARCH_VX = float(os.environ.get("M3_MARCH_VX", "0.22"))  # m/s real = 0.11 policy units: gait phase on
MARCH_S = float(os.environ.get("M3_MARCH_S", "1.0"))   # s of marching in place when the feet stay apart
STAND_VX = 0.004                  # m/s real: above the wrapper idle deadband, far below any motion
JUMP_CMD = [float(v) for v in os.environ.get("M3_JUMP_CMD", "").split(",") if v]   # testing only
STAND_S = float(os.environ.get("M3_STAND_S", "0"))   # s of standing mode before each jump (0: off)
SQUARE_OK_CM = float(os.environ.get("M3_SQUARE_OK_CM", "5.0"))   # left-right fore/aft offset accepted (12/17: 3.0 -> 5.0; ~1.45 deg turn per cm)
MARCH_TRIES = int(os.environ.get("M3_MARCH_TRIES", "0" if os.environ.get("M3_CREEP", "1") == "1" else "1"))   # marches while apart (3 crept 0.5-0.8 m into gap 1, 12/16)
MARCH_MIN_S = 0.4                 # s: march at least this long (the gait has started stepping)
MARCH_MAX_S = float(os.environ.get("M3_MARCH_MAX_S", "1.0"))   # s: give up on one march
SQUARE_STOP_CM = float(os.environ.get("M3_SQUARE_STOP_CM", "2.5"))   # stop marching inside this
MARCH_DRIFT = 0.05                # m: stop marching once G1 has crept this far
STAND_S_AFTER = float(os.environ.get("M3_STAND_S_AFTER", "1.0"))     # s standing after a march
V_CORRIDOR = float(os.environ.get("M3_V_CORRIDOR", "1.0"))   # m/s (main 0.65; 1.5 overshot the cone-room exit 3/3 with the sensor walk node, 12/16)
V_DRIVE, VY_DRIVE, W_DRIVE = 0.6, 0.4, 1.0     # holonomic moves inside the cliff room (1.0 m/s overshot into gap 3)
V_COLUMN = 0.75                   # m/s, south along the east column to each take-off point (braking 0.6 m/s^2)
VX_BACK = 0.25                    # backwards walking is the least stable

BUNDLE = Path(__file__).resolve().parents[1] / "jump" / "models" / "haic_jump"


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# Jump command -> pelvis travel with the sensor walking node (12/17: 72 jumps, all five widths,
# commands 1.35-1.75 m, incl. 18 fixed-command calibration jumps): travel = 1.49 * command - 0.94
# (sd 5.8 cm, no width effect). Short commands fall short (1.40 -> 1.17, 1.50 -> 1.29). Replaces the
# per-width jump_bias (tuned with the TA walker), which made every jump ~1.7 m and narrow gaps
# land 0.66-0.82 m past the edge.
JUMP_K, JUMP_C = 1.49, -0.94
MIN_CMD = float(os.environ.get("M3_MIN_CMD", "1.70"))   # 12/17: commands <= 1.65: 5 falls in 186 jumps; 1.70-1.75: 0 in 110                    # shortest calibrated command (no extrapolation below)
TRAVEL_MAX = JUMP_K * MAX_TARGET + JUMP_C


# 12/17 falls per gap position and command (all logs): gap 1 at 1.50 0/37, at 1.70 4/67 (one-foot
# landings ~0.9 m past); gaps 3 / 5 at <= 1.65 2/79, at 1.70-1.75 0/220
# 12/17 by width (all logs): 0.35 m gaps at 1.70+ 9/79 not recovered (lands ~0.9 m past), at 1.50
# 3/136 (old 1.35-1.40 versions); wider gaps at 1.70+ 4/392 -> the 1.50 floor for the first and narrow gaps
MIN_CMD_FIRST = float(os.environ.get("M3_MIN_CMD_FIRST", "1.50"))


def jump_command(travel, first=False):
    """Command for a wanted pelvis travel (m), within the calibrated 1.35-1.75 m."""
    lo_cmd = MIN_CMD_FIRST if first else MIN_CMD
    return min(MAX_TARGET, max(lo_cmd, (travel - JUMP_C) / JUMP_K))


def far_takeoff_tolerance(width, bias=0.0):
    """Allow the target distance to absorb a stand farther back up to MAX_TARGET."""
    spare = TRAVEL_MAX - (BEFORE + width + PAST) - 0.02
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

    def creep(self, x, y, yaw, tol_far, tries=7):
        """In-place alignment without short pulses (12/17): the walking node ignores pulses
        below ~0.3 s and a standing turn coasts back 4-5 deg, so walk continuously at the slowest
        gait speed towards the middle of the take-off band, steering the heading while walking,
        with the pose watched every 40 ms; stop early by the coast measured on the previous stop.
        Heading only off: step 8 cm back and come forward again (the gait turns, standing does not).
        Never steps closer to the edge than the band's near limit. -> settled pose or None."""
        r0 = self.respawns
        coast = 0.04                      # m the gait carries on after the stop command (learned)
        coast_b = 0.06                    # the same walking backwards
        # take off near BEFORE, not at the back of a wide band: a longer jump lands harder
        # (12/17: 0.50 m gap from 0.55 m back, 1.64 m, tumbled forward; 1.35-1.50 m: 18/18 fine)
        tol_wide = tol_far                # farthest take-off the jump still reaches (safe)
        tol_far = min(tol_far, CREEP_FAR)
        y_mid = y + (tol_far - TOL_CLOSE) / 2          # middle of the band y - TOL_CLOSE .. y + tol_far
        y_near = y - TOL_CLOSE + 0.02                   # never stop nearer the edge than this
        resquares = 0
        sides = 0
        coast_s = 0.04                    # side-step coast (learned)
        moves = 0                         # forward/back walks done (ONE_ALIGN: one, then jump)
        for k in range(tries):
            p = self.m_pose() if self.localized() else None
            if p is None or self.respawns != r0:
                return None
            dx, dy = x - p[0], y - p[1]
            eyaw = wrap(yaw - p[2])
            fore = self._stance_fore()
            if FEET:
                feet_ok = fore is None or abs(fore) <= SQUARE_OK_CM or resquares >= 1
            elif not LAND_CHECK:
                # 12/17 batch 7 (v33): left foot 10.1 cm ahead -> pelvis turned -18.5 deg in the ramp,
                # fell. 349 jumps: 0-3 cm -> -1.5 deg, 6-8 cm -> -9.3, 8-12 cm -> -13.1 (min -18.5).
                # Feet more than FEET_MAX_CM apart: back up and walk in again (re-places the feet)
                feet_ok = fore is None or abs(fore) <= FEET_MAX_CM or resquares >= 2
                if not feet_ok:
                    self.log(f"[mission 3] creep: feet {fore:+.1f} cm apart (> {FEET_MAX_CM:.0f}), "
                             f"walking in again")
            else:
                # no squaring, but predict the sideways landing from the stance (157 jumps, 12/17:
                # dx = -3.0 cm per cm left foot ahead + 2.3 cm per deg facing east of south,
                # sd 3.3 cm) and come in once more if it would land far off the column
                dx_land = (0.0 if fore is None else -0.030 * fore) + 0.023 * (math.degrees(p[2]) + 90.0)
                feet_ok = abs(p[0] + dx_land - x) <= LAND_SIDE_TOL or resquares >= 1
                if not feet_ok:
                    self.log(f"[mission 3] creep: landing predicted {dx_land:+.2f} m sideways "
                             f"(left ahead {'?' if fore is None else f'{fore:+.1f}'} cm); coming in again")
            in_place = -tol_far <= dy <= TOL_CLOSE and abs(dx) <= TOL_SIDE
            if in_place and abs(eyaw) <= YAW_TOL + math.radians(1) and feet_ok:
                return p
            # one alignment only (12/17, user): after one walk, or when the band is only a few cm
            # ahead (too short to walk), jump from anywhere safe; the jump formula takes the
            # distance. Only nearer than the near limit or out of the jump's reach walks again.
            # after a walk in, jump from up to ONE_FAR before the edge (12/17: 0.37-0.41 m take-offs,
            # one tumbled); a few cm behind the band (too short to walk) backs up 20 cm instead
            safe = (-min(tol_wide, ONE_FAR - BEFORE) <= dy <= TOL_CLOSE and abs(dx) <= TOL_SIDE
                    and abs(eyaw) <= YAW_TOL + math.radians(2))
            if ONE_ALIGN and moves >= MAX_ALIGN + (2 if resquares else 0):
                # at most MAX_ALIGN alignment walks (12/17, user): then jump from where it stands
                self.log(f"[mission 3] creep: one alignment, jumping from {p[1] - (y - BEFORE):.2f} m "
                         f"before the edge")
                return p
            if abs(eyaw) > math.radians(20):
                turn_to_stopped(self.nav, yaw, tol_deg=8.0, timeout=8.0, label="mission 3")
                self.nav.settle(0.5)
                continue
            if abs(dx) > SIDE_STEP and sides < SIDE_STEPS:
                # well off the column (usually east after the entrance turn): a short side step
                # (right when east), body y only, holding the heading
                sides += 1
                self.log(f"[mission 3] creep: side step {'right' if dx < 0 else 'left'} "
                         f"{abs(dx) * 100:.0f} cm at ({p[0]:.2f}, {p[1]:.2f})")
                t_end = time.monotonic() + 1.5
                stop_p = None
                try:
                    while time.monotonic() < t_end and self.respawns == r0:
                        q = self.nav.pose(0.2)
                        if q is None:
                            break
                        ex = x - q[0]
                        if abs(ex) <= coast_s + 0.01 or ex * dx <= 0:
                            stop_p = q
                            break
                        c, sn = math.cos(q[2]), math.sin(q[2])
                        wz = max(-0.6, min(0.6, 1.5 * wrap(yaw - q[2])))
                        vy = math.copysign(MIN_MOVE[1], -sn * ex)
                        send_cmd(self, 0.0, vy, wz)
                        time.sleep(0.04)
                finally:
                    self.stop()
                self.nav.settle(0.8)
                q = self.m_pose()
                if stop_p is not None and q is not None:
                    carried = abs(q[0] - stop_p[0])
                    if abs(p[0] - stop_p[0]) >= 0.03:
                        coast_s = min(0.10, 0.5 * coast_s + 0.5 * carried)
                    self.log(f"[mission 3] creep: side step stopped at x {stop_p[0]:.2f}, settled "
                             f"({q[0]:.2f}, {q[1]:.2f}, {math.degrees(q[2]):.1f} deg)")
                continue
            goal_y = y_mid
            yaw_bad = abs(eyaw) > YAW_TOL + math.radians(1)
            # a few cm ahead only: the stop (coast) comes before the gait starts -> no move
            # (12/17 h4: three tries at 13.12 -> 12.97 stood still); back up for a run-up
            short = 0.0 < p[1] - y_mid < coast + 0.06
            if ONE_ALIGN and short:
                pass                              # a few cm behind: walk in anyway (start-up walk below)
            elif ONE_ALIGN and moves >= 1 and dy > TOL_CLOSE:
                # walked in too near the edge: from here, back 20 cm, then come in once more
                goal_y = p[1] + BACKUP_REL
            elif short or (abs(p[1] - y_mid) < 0.12 and (yaw_bad or not feet_ok)):
                # near the band but turned / feet apart: back up, come forward again
                # back up 12.5 cm (25 cm walked too far back, 12/17); with the backward coast
                # (~8-12 cm) the run back in still gives the feet a pass inside the band
                goal_y = y_mid + BACKUP_M
                if not feet_ok and not short:
                    resquares += 1
            self.log(f"[mission 3] creep {k + 1}: at ({p[0]:.2f}, {p[1]:.2f}, {math.degrees(p[2]):.1f} deg), "
                     f"band y {y - TOL_CLOSE:.2f}..{y + tol_far:.2f}, left ahead "
                     f"{'?' if fore is None else f'{fore:+.1f}'} cm -> y {goal_y:.2f}")
            forward = goal_y < p[1]
            moves += 1
            speed = max(MIN_MOVE[:2])
            # a short walk in (12/17, user: no back-up for 0.35-0.41 m): start at the slowest
            # speed that steps from standing and keep stepping SHORT_MIN_S before any stop
            short_in = ONE_ALIGN and forward and p[1] - goal_y < 0.15
            if short_in:
                speed = MIN_MOVE[0]
            t_end = time.monotonic() + 4.0
            stop_p = None
            stop_f = None
            start_q = p
            t_start = time.monotonic()
            try:
                while time.monotonic() < t_end and self.respawns == r0:
                    q = self.nav.pose(0.2)
                    if q is None:
                        break
                    ex, ey = x - q[0], goal_y - q[1]
                    dist = max(1e-3, math.hypot(ex, ey))
                    slow = dist < SLOW_D and time.monotonic() - t_start > SLOW_AFTER
                    if short_in and time.monotonic() - t_start < SHORT_MIN_S and q[1] - coast > y_near:
                        pass                      # let the gait start before the stop check
                    elif forward and RIGHT_LAST and slow and q[1] - coast > y_near:
                        # last step with the right foot: inside the window, stop once the right
                        # foot is ahead; past the goal keep going until it is (or the near limit)
                        # window: settles about 0.25..0.37 m before the edge (goal 0.30 + 7 cm)
                        if dist <= coast + 0.01 + RIGHT_WIN or q[1] - coast <= goal_y:
                            # the gait sets one more foot down after the stop (12/17: stopped on the
                            # right foot ahead, settled left ahead 3/3) -> stop on the left foot
                            # ahead so the last step is the right one
                            f = self._stance_fore()
                            if f is not None and f > RIGHT_CM:
                                stop_p = q
                                stop_f = f
                                break
                    elif dist <= (coast + 0.01 if forward else min(coast_b + 0.01, 0.5 * BACKUP_M)) or (forward and q[1] - coast <= y_near):
                        stop_p = q
                        break
                    # coming forward through the band: stop when the feet pass each other
                    # (the walking node freezes the feet where the gait stops)
                    ys = q[1] - coast
                    if (FEET and forward and y_near <= ys <= y + tol_far and abs(x - q[0]) <= TOL_SIDE - 0.03
                            and abs(wrap(yaw - q[2])) <= YAW_TOL):
                        f = self._stance_fore()
                        if f is not None and abs(f) <= SQUARE_STOP_CM:
                            stop_p = q
                            break
                    c, sn = math.cos(q[2]), math.sin(q[2])
                    wz = max(-0.6, min(0.6, 1.5 * wrap(yaw - q[2])))
                    # slow near the goal: the coast after the stop shrinks with the speed
                    v = SLOW_V if slow else speed
                    send_cmd(self, v * (c * ex + sn * ey) / dist, v * (-sn * ex + c * ey) / dist, wz)
                    time.sleep(0.04)
            finally:
                self.stop()
            self.nav.settle(0.8)
            q = self.m_pose()
            if stop_p is not None and q is not None:
                carried = math.dist(stop_p[:2], q[:2])
                if math.dist(start_q[:2], stop_p[:2]) < 0.05:
                    pass                          # hardly walked: not a coast sample
                elif forward:
                    coast = min(0.12, max(0.0, 0.5 * coast + 0.5 * carried))
                else:
                    coast_b = min(0.12, max(0.0, 0.5 * coast_b + 0.5 * carried))
                f = self._stance_fore()
                self.log(f"[mission 3] creep {k + 1}: to y {goal_y:.2f}, stopped at ({stop_p[0]:.2f}, "
                         f"{stop_p[1]:.2f}), settled ({q[0]:.2f}, {q[1]:.2f}, {math.degrees(q[2]):.1f} deg), "
                         f"coast {carried:.2f} m, left ahead {'?' if f is None else f'{f:+.1f}'} cm"
                         + ("" if stop_f is None else f" (at the stop {stop_f:+.1f})"))
        return None

    def place(self, x, y, yaw, tol_far, timeout=18.0):
        """Correct one take-off axis per short pulse and remeasure only after the gait settles."""
        if CREEP:
            p = self.creep(x, y, yaw, tol_far)
            if p is not None:
                return p
        deadline = time.monotonic() + timeout
        r0 = self.respawns
        # pulses lengthen per axis while that axis's error does not shrink (standing feet ignore
        # short pulses; a jittering pose on another axis must not reset the stretch)
        stretch, last = {"x": 1.0, "y": 1.0, "yaw": 1.0}, {}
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
            err = {"x": abs(dx), "y": abs(dy + (tol_far - TOL_CLOSE) / 2), "yaw": abs(eyaw)}
            turn_first = -tol_far - 0.12 <= dy <= TOL_CLOSE and abs(eyaw) > math.radians(20)
            if (y_ok and x_ok) or turn_first:
                axis = "yaw"
                # Turn first only near the take-off band. Repeated turns can drift
                # north, so recover distance from the wall before turning again.
                wz = math.copysign(MIN_MOVE[2], eyaw)
                duration = min(0.22, max(0.10, 0.55 * abs(eyaw) / abs(wz)))
            else:
                axis = "y" if not y_ok else "x"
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
            if axis in last:            # this axis's error since its own last pulse
                gained = last[axis] - err[axis] > (math.radians(1.5) if axis == "yaw" else 0.015)
                stretch[axis] = 1.0 if gained else min(stretch[axis] * 1.6, 4.0)
            last[axis] = err[axis]
            duration *= stretch[axis]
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

            p = self.place(jx, ty, SOUTH - (FIRST_YAW if k == 0 else 0.0), tol_far)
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
                p = self.place(jx, hi + BEFORE, SOUTH - FIRST_YAW, far_takeoff_tolerance(width, bias))
            # band 0.25..0.35 m; one alignment only, outside it jump anyway (12/17, user) unless the
            # toes would be at the edge (HARD_MIN)
            if p is not None and not fell() and not MIN_BEFORE - 0.005 <= p[1] - hi <= ONE_FAR + 0.005:
                if p[1] - hi < HARD_MIN:
                    self.log(f"[mission 3] gap {i}: {p[1] - hi:.2f} m before the edge, too near")
                    p = None
                else:
                    self.log(f"[mission 3] gap {i}: {p[1] - hi:.2f} m before the edge, outside "
                             f"{MIN_BEFORE:.2f}..{ONE_FAR:.2f}; jumping anyway")
            if p is None or fell():
                self.log(f"[mission 3] gap {i}: take-off pose outside limits, holding position")
                return "respawned" if fell() else "failed"
            before = p[1] - hi                       # measured distance behind the edge
            target = jump_command(before + (hi - lo) + PAST, first=(k == 0 or hi - lo < 0.45))
            self.log(f"[mission 3] gap {i} ({hi - lo:.2f} m): at ({p[0]:.2f}, {p[1]:.2f}, "
                     f"{math.degrees(p[2]):.0f} deg), {before:.2f} m before edge -> jump {target:.2f} m")
            if (STAND_S > 0 or MARCH_ONCE) and not fell():
                # The wrapper's idle hold freezes the feet where the gait stopped (left foot 3-14 cm
                # ahead); squaring them in the jump ramp turns the pelvis and the jump goes diagonal.
                if STAND_S > 0:
                    self.square_feet()
                else:
                    f0 = self._stance_fore()
                    caught = self._march_until_square()     # one march in place, stops when the feet pass
                    self.nav.settle(0.3)
                    f1 = self._stance_fore()
                    fmt = lambda f: "?" if f is None else f"{f:+.1f}"          # noqa: E731
                    self.log(f"[mission 3] march in place: left ahead {fmt(f0)} -> {fmt(f1)} cm"
                             + ("" if caught is None else f" (stopped at {caught:+.1f})"))
                q = self.nav.pose()
                if q is None or fell():
                    return "respawned" if fell() else "failed"
                if (q[1] - hi < MIN_BEFORE or abs(q[0] - jx) > TOL_SIDE + 0.05) and not fell():
                    # the march crept too near the edge (or aside): align once more, no march
                    self.log(f"[mission 3] gap {i}: moved to ({q[0]:.2f}, {q[1]:.2f}) while marching; "
                             f"aligning again")
                    q = self.place(jx, ty, SOUTH - (FIRST_YAW if k == 0 else 0.0), tol_far)
                    if q is None or fell():
                        return "respawned" if fell() else "failed"
                if q[1] - hi < MIN_BEFORE or abs(q[0] - jx) > TOL_SIDE + 0.05:
                    self.log(f"[mission 3] gap {i}: at ({q[0]:.2f}, {q[1]:.2f}), too near the edge, holding")
                    return "failed"
                p = q
                before = p[1] - hi
                target = jump_command(before + (hi - lo) + PAST, first=(k == 0 or hi - lo < 0.45))
                self.log(f"[mission 3] gap {i}: after squaring at ({p[0]:.2f}, {p[1]:.2f}, "
                         f"{math.degrees(p[2]):.0f} deg), {before:.2f} m before edge -> jump {target:.2f} m")
            if JUMP_CMD:                              # testing only: fixed command per gap (calibration)
                target = JUMP_CMD[min(k, len(JUMP_CMD) - 1)]
                self.log(f"[mission 3] gap {i}: calibration command {target:.2f} m")
            r = self.jr.jump(target)
            self.log(f"[mission 3] gap {i}: {r.reason}, max tilt {r.max_tilt_deg:.0f} deg")
            if r.ok and r.reason.startswith("handover"):
                # 12/17: the walking policy took over from an unfinished landing; let it stand and
                # catch itself before any step (batch 10: stepped at once and fell)
                self.stop()
                time.sleep(1.5)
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
                expect = lo - (JUMP_K * target + JUMP_C - (before + (hi - lo)))
                self.log(f"[mission 3] gap {i}: landed at ({p[0]:.2f}, {p[1]:.2f}), "
                         f"{lo - p[1]:.2f} m past the edge (planned {PAST:.2f}, jump model "
                         f"{lo - expect:.2f}{'; ESTIMATE OFF' if abs(p[1] - expect) > 0.25 else ''})")
                past = lo - p[1]
                if abs(p[1] - expect) > 0.25:
                    # 12/17: three times the estimate said 0.1 m past (or in the gap) while the robot stood
                    # on the strip as the jump model said; stepping south "from the edge" then walked
                    # off the far side / into the next pit (3/3 falls). Look again, then trust the model
                    self.nav.settle(1.0)
                    self.nav.wait_localized(timeout=10.0)
                    q = self.nav.pose()
                    if q is not None and abs(q[1] - expect) <= 0.25:
                        p, past = q, lo - q[1]
                        self.log(f"[mission 3] gap {i}: estimate again ({p[0]:.2f}, {p[1]:.2f}), {past:.2f} m past")
                    else:
                        past = lo - expect
                        self.log(f"[mission 3] gap {i}: estimate still off "
                                 f"({'none' if q is None else f'{q[1]:.2f}'}), using the jump model {past:.2f} m past")
                if past < 0.30:
                    # short landing, heels near the edge: first step straight south onto the strip
                    # (a 1.15 m strip; straight south keeps clear of gaps 2 / 4 beside it)
                    # 12/17 batch 9: a braking drive to lo - PAST overshot and walked back north
                    # (8 s, fell into the pit behind): walk through, south only, never back
                    self.log(f"[mission 3] gap {i}: close to the edge, stepping south first")
                    if not self.drive(p[0], lo - PAST - 0.10, SOUTH, tol=0.15, through=True, vmax=0.35):
                        return "respawned" if fell() else "failed"
            if fell():
                return "respawned"
        self.log("[mission 3] last jump done, to the exit")
        # last strip -> exit door
        # strafe east through the exit door at the policy's full sideways speed; the exit box is
        # 1.2 m wide in x, so stop on entering it
        # 12/17 batch 34: a long last jump landed at y 10.65, south of the door (y 10.78..11.98);
        # the diagonal strafe pressed into the jamb for 30 s. Step back north to the door's y first
        p = self.nav.pose()
        if p is not None and p[1] < EXIT_OUT[1] - 0.25:
            self.log(f"[mission 3] south of the exit door at y {p[1]:.2f}: back north first")
            if not self.drive(p[0], EXIT_OUT[1], SOUTH, tol=0.15, vmax=0.4):
                if fell():
                    return "respawned"
        if not self.drive(*EXIT_OUT, SOUTH, tol=0.22, vy_max=0.45):
            return "respawned" if fell() else "failed"
        self.nav.settle(0.3)
        return "ok"

    def run(self) -> MissionResult:
        """중단된 구간을 재시도하고 경로를 완료했을 때 공식 판정을 요청한다."""
        self.begin_mission(3)
        t0 = self._t0 = time.monotonic()
        k, failed = -1, 0                             # respawns do not use up the attempts
        while failed < MAX_ATTEMPTS and k < 2 * MAX_ATTEMPTS:
            k += 1
            r0 = self.respawns
            r = self.attempt(self.respawns)
            self.log(f"[mission 3] attempt {k + 1}: {r} ({time.monotonic() - t0:.0f} s)")
            if r == "ok":
                self.stop()
                return self.result()
            if r == "failed":                         # e.g. the localizer did not re-lock after a landing
                self.stop()
                self.nav.settle(1.0)
                # lying on the floor? then the respawn comes 5 s (sim) after the fall: wait for it
                # instead of burning the attempts there (12/18)
                end = time.monotonic() + 12.0
                while self.respawns == r0 and not self.localized() and time.monotonic() < end:
                    self.nav.settle(0.2)
                if self.respawns == r0:
                    failed += 1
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
