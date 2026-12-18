#!/usr/bin/env python3
"""미션 6 축구: 공을 찾아 한 번에 차 넣는다.

1. 경기장 문 안쪽 관측점으로 빠르게 걸어가 깊이 카메라로 공을 찾는다(없으면 좌우로 돌아보며).
2. 공 뒤 준비점(2.2 m)으로 가서 공을 가까이서 다시 재고, 차는 자리(학습 배치)로 곧게 다가가 정렬.
3. 골키퍼(3초 주기 사인 왕복)의 위상을 깊이 영상으로 맞춰, 공이 골키퍼 줄을 지날 때 골키퍼가
   양 끝에 있도록 시작 시각을 고른 뒤 골 중앙으로 8 m/s 킥.
4. 골 안에 공이 보이면 끝, 아니면 공을 다시 찾아 반복.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import copy  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402

import numpy as np  # noqa: E402

from std_msgs.msg import Empty  # noqa: E402

from mission_api import FAIL, Mission, MissionResult, run_standalone  # noqa: E402
from custom.navigation.nav import Navigator  # noqa: E402
from custom.navigation.walk_cmd import send  # noqa: E402
from custom.mission_6.ball_vision import inside_goal
from custom.mission_6.field_vision import BALL_R, FieldVision, GOAL_BOX  # noqa: E402
from custom.navigation.stance_turn import turn_to_stopped
from custom.mission_6.kick import Kick, t_cross  # noqa: E402

GOAL = (9.25, 1.4)
AIM = (9.25, 1.4)               # 골 중앙: 골키퍼가 양 끝에 있을 때 가장 멀다
VIEW = (12.0, 9.0)              # 경기장 문 안쪽, 공 배치 범위(x 7.25-11.25, y 5.5-8.5) 전체가 보임
VIEW_TARGET = (9.25, 7.0)
VIEW2 = (12.3, 6.5)             # 두 번째 관측점: 공이 VIEW 바로 앞(카메라 아래)에 있을 때
TURN_W = 1.2                    # 제자리 회전 명령(rad/s): 0.8-0.9는 서 있는 상태에서 거의 안 돈다
SCAN_W = TURN_W                 # 돌면서 찾는 회전 속도
SCAN_HALF = 1.3                 # 기준 방향 좌우로 이만큼(rad)
GOAL_CORNERS = ((7.6, 1.2), (10.9, 1.2))   # inside the goal near each post (world)
GOAL_VIEW = (9.25, 5.2)         # 골 안 공 재확인 자리(골키퍼 줄 y 2.9에서 2.3 m 뒤)
KEEPER_PERIOD = 3.0             # README: 3초에 한 번 왕복
KICK_SPEED = 8.0                # m/s (오프라인 648회: 2.5-7 m 전부 골, 넘어짐 0)
PRE_DIST = (2.2, 1.8, 1.4, 1.0)  # 준비점: 차는 자리 뒤 거리 후보(공이 화면에 다 들어오게; 벽이 가까우면 짧게)
PRE_V_NEAR_WALL = float(os.environ.get("M6_PRE_V_WALL", "1.0"))   # m/s to a spot < 1 m from a wall
PRE_CLEAR = float(os.environ.get("M6_PRE_CLEAR", "0.6"))   # m: 준비점 벽 여유(0.35에서 c08 북쪽 벽에 부딪힘, 12/16)
YAW_TOL = 4.0
ALIGN_TRIES = 6                 # 4 with the TA walker; a re-approach costs ~80 s
POS_LATE = 0.075                # accepted in the last two tries
POS_OK = 0.05                   # 이 안이면 찬다(킥은 ±5 cm까지 성능 유지)
POSTS = (6.82, 11.68)
AIM_MARGIN_PER_M = float(os.environ.get("M6_AIM_MARGIN", "0.18"))   # was 0.1 with the TA walker
KEEPER_Y = 2.6                  # 골키퍼 줄(y 2.25~2.94) 가운데
REMEASURE_MIN = 2.0             # 이보다 가까운 재측정은 공이 크게 움직였을 때만 믿는다
MIN_KEEPER = 8                  # 골키퍼 표본 이만큼 모이면 위상 맞추기
DEBUG = os.environ.get("M6_DEBUG") == "1"
KEEPER_CLEAR = 1.3              # 공이 지날 때 골키퍼 중심이 조준점에서 이만큼 멀면 OK(반폭 0.35+공 0.11+여유)
V_MAX, W_MAX = 1.8, 1.6
V_HALL = 1.5                    # m/s along the hallway centre x 16.3 (as M4; 0.65 took 29 s for 7 m)


def aim_ok(ball, ax):
    """조준 x가 골 안에 충분히 들어오나: 멀수록 킥 방향 오차(약 ±5°)만큼 기둥에서 더 떨어져야 한다."""
    if ax is None:
        return False
    # sensor walking node (12/16, 40 kicks): ball ends ~1.1 m (sd) from the aim at 4-7 m, and the
    # misses aimed 10.2-10.6 (right post 11.68) -> keep the aim nearer the centre
    margin = 0.35 + AIM_MARGIN_PER_M * math.dist(ball, (ax, GOAL[1]))
    return POSTS[0] + margin <= ax <= POSTS[1] - margin


def keeper_line_x(ball, ax):
    """공이 골키퍼 줄(y KEEPER_Y)을 지나는 x. 비스듬한 슛이면 조준 x와 다르다."""
    if ball[1] <= KEEPER_Y + 0.1:
        return ax
    return ball[0] + (ax - ball[0]) * (KEEPER_Y - ball[1]) / (GOAL[1] - ball[1])


def keeper_start(samples, now, cross, aim_x=GOAL[0]):
    """골키퍼 x(t) = 9.25 + a sin(wt) + b cos(wt)를 맞추고, 시작 후 cross 초(공이 골키퍼 줄을 지날 때)에
    골키퍼가 조준점 aim_x에서 충분히 멀리 있는 가장 이른 시작 시각. 표본이 모자라면 (None, 진폭)."""
    if len(samples) < 5:
        return None, None
    t = np.array([s[0] for s in samples])
    x = np.array([s[1] for s in samples]) - GOAL[0]
    w = 2 * math.pi / KEEPER_PERIOD
    A = np.column_stack((np.sin(w * t), np.cos(w * t)))
    (a, b), *_ = np.linalg.lstsq(A, x, rcond=None)
    amp = math.hypot(a, b)
    if amp < 1.0:
        return None, amp
    ts = now + np.arange(0.0, KEEPER_PERIOD, 0.02)
    gap = np.abs(GOAL[0] + a * np.sin(w * (ts + cross)) + b * np.cos(w * (ts + cross)) - aim_x)
    need = min(KEEPER_CLEAR, gap.max() - 0.1)
    return float(ts[np.argmax(gap >= need)]), amp


class Mission6(Mission):
    MISSION = 6

    def __init__(self) -> None:
        super().__init__()
        # a respawn puts G1 back at (16, 11) and draws a new ball position: drop everything and start over
        self.respawned = threading.Event()
        self.create_subscription(Empty, "/g1/respawned", lambda _m: self.respawned.set(), 10)
        self.nav = Navigator(self, v_max=V_MAX, w_max=W_MAX, interrupted=self.respawned)
        # 빠른 걷기는 서 있다가 0.8-0.9 rad/s로 돌리면 거의 안 돈다(시계 방향 0.17-0.23 rad/s, 경로 따라가기가
        # 120 s 멈춘 원인). 1.2면 양쪽 0.6 rad/s. 넓은 경기장이라 ICP 제한(0.9)을 이 미션에서만 올린다.
        self.nav.W_ICP = TURN_W
        self.vision = FieldVision(self)
        self.kick = Kick(self)
        self.keeper_samples = []          # (sim s, 골키퍼 x): 공에 다가가는 동안 계속 모은다
        self._watch = None

    # ------------------------------------------------------------------ keeper watcher
    def _watch_keeper(self, stop):
        t_wall = 0.0
        while not stop.is_set():
            k = self.vision.keeper(newer_than=t_wall)
            t_wall = time.monotonic()
            if k is not None:
                self.keeper_samples.append(k)
            time.sleep(0.02)

    def watch_keeper(self, on: bool):
        """공 뒤로 걸어가는 동안(골 쪽을 볼 때) 골키퍼를 미리 관찰해 둔다. 위상은 3초 주기라 오래된 표본도 유효."""
        if on and self._watch is None:
            self.keeper_samples = []
            stop = threading.Event()
            th = threading.Thread(target=self._watch_keeper, args=(stop,), daemon=True)
            th.start()
            self._watch = (stop, th)
        elif not on and self._watch is not None:
            self._watch[0].set()
            self._watch[1].join(timeout=1.0)
            self._watch = None

    def log(self, text: str) -> None:
        t0 = getattr(self, "_t0", None)
        super().log(text if t0 is None else f"{text}  [t+{time.monotonic() - t0:.1f}s]")

    # ------------------------------------------------------------------ helpers
    def _scan(self, base):
        """기준 방향 좌우 SCAN_HALF를 돌면서 계속 찾는다(영상 시각의 카메라 자세를 써서 도는 중에도 몇 mm).
        같은 자리(0.15 m 안)에 두 번 보이면 그 평균."""
        hits, last = [], [0.0]

        def check():
            b = self.vision.ball(frames=1, newer_than=last[0])
            last[0] = time.monotonic()
            if b is not None:
                for h in hits:
                    if math.dist(h, b) < 0.15:
                        return ((h[0] + b[0]) / 2, (h[1] + b[1]) / 2)
                hits.append(b)
            return None

        r = check()
        if r is not None:
            return r
        p = self.nav.pose()
        if p is None:
            return None
        o = math.atan2(math.sin(p[2] - base), math.cos(p[2] - base))   # 지금 방향이 기준에서 어느 쪽
        sgn = 1.0 if o >= 0 else -1.0
        if abs(o) > SCAN_HALF:                                          # 범위 밖이면 가까운 끝으로 먼저
            self.nav.turn_to(base + sgn * SCAN_HALF, tol_deg=8.0)
            r = check()
            if r is not None:
                return r
        # 가까운 끝까지 쓸고, 반대 끝까지 쓴다
        for goal_yaw, w in ((base + sgn * SCAN_HALF, sgn * SCAN_W), (base - sgn * SCAN_HALF, -sgn * SCAN_W)):
            t_end = time.monotonic() + 2 * SCAN_HALF / SCAN_W * 2.5 + 3.0
            while time.monotonic() < t_end:
                if self.respawned.is_set():      # turning now would hide the known start heading
                    self.stop()
                    return None
                p = self.nav.pose()
                if p is None:
                    break
                d = math.atan2(math.sin(goal_yaw - p[2]), math.cos(goal_yaw - p[2]))
                if d * w <= 0:
                    break
                send(self, 0.0, 0.0, w)
                r = check()
                if r is not None:
                    self.stop()
                    return r
            self.stop()
        return None

    def enter_from_delivery_room(self):
        """Leave the delivery room through its door before turning towards the pitch."""
        if not self.nav.wait_localized():
            return False
        pose = self.nav.pose()
        if pose is None:
            return False
        if pose[0] < 18.25:
            return True
        # Public east-room doorway centres, also used by the M4 survey.
        door_y = min((3.59, 10.5, 17.5), key=lambda y: abs(y - pose[1]))
        self.log(f"[M6] leaving delivery room at y={door_y:.2f} via the central corridor")
        for x, y, v in ((16.3, door_y, 0.65), (16.3, 10.5, V_HALL)):
            if abs(y - door_y) < 0.3 and v == V_HALL:
                continue                                  # already on y 10.5
            if not self.walk(self.nav.grid, x, y, tol=0.16, v_max=v):
                return False
            self.nav.settle(0.5)
        return True

    def walk_and_look(self, spot, timeout=120.0):
        """spot으로 걸어가면서 계속 공을 찾는다. 같은 자리(0.15 m 안)에 두 번 보이면 그 자리에서 멈추고 그 평균."""
        hits, found = [], [None]
        stop = threading.Event()

        def look():
            t = 0.0
            while not stop.is_set() and found[0] is None:
                b = self.vision.ball(frames=1, newer_than=t)
                t = time.monotonic()
                if b is not None:
                    near = [h for h in hits if math.dist(h, b) < 0.15]
                    if near:
                        found[0] = ((near[0][0] + b[0]) / 2, (near[0][1] + b[1]) / 2)
                    else:
                        hits.append(b)
                time.sleep(0.02)

        th = threading.Thread(target=look, daemon=True)
        th.start()
        old_v = self.nav.v_max
        p = self.nav.pose()
        if p is not None and math.dist(p[:2], spot) < 4.0:
            # short bent leg from the cliff exit (13.6, 11.4): at 1.8 m/s G1 ran 1.4 m past the
            # corner and lost the path (12/16, order 1-2-3-6-4-5)
            self.nav.v_max = min(old_v, 1.0)
        try:
            self.nav.go_to(*spot, tol=0.3, timeout=timeout, abort=lambda: found[0] is not None,
                           log_every=5.0 if DEBUG else 0.0)
        finally:
            self.nav.v_max = old_v
            stop.set()
            th.join(timeout=2.0)
        if found[0] is not None:
            self.stop()
            b = found[0]
            self.log(f"[M6] ball seen while walking at ({b[0]:.2f}, {b[1]:.2f})")
        return found[0]

    def look_for_ball(self):
        """VIEW에서 돌며 찾고, 없으면 VIEW2(공이 VIEW 바로 앞일 때)에서 다시."""
        for spot in (None, VIEW2):
            if self.respawned.is_set():
                return None
            if spot is not None:
                b = self.walk_and_look(spot, timeout=60.0)
                if b is not None:
                    return b
            p = self.nav.pose()
            if p is None:
                return None
            b = self._scan(math.atan2(VIEW_TARGET[1] - p[1], VIEW_TARGET[0] - p[0]))
            if b is not None:
                self.log(f"[M6] ball seen at ({b[0]:.2f}, {b[1]:.2f})")
                return b
            self.log(f"[M6] no ball from ({p[0]:.2f}, {p[1]:.2f})")
        return None

    def grid_without(self, ball):
        """공 주변 0.45 m를 막은 경로 계획용 지도."""
        g = copy.copy(self.nav.grid)
        g.blocked = g.blocked.copy()
        r, c = g.to_cell(*ball)
        rr, cc = np.ogrid[:g.blocked.shape[0], :g.blocked.shape[1]]
        g.blocked |= ((rr - r) ** 2 + (cc - c) ** 2) * g.cell ** 2 <= 0.45 ** 2
        return g

    def walk(self, grid, x, y, tol, yaw=None, v_max=None):
        old_grid, old_v = self.nav.grid, self.nav.v_max
        self.nav.grid = grid
        if v_max is not None:
            self.nav.v_max = v_max
        try:
            return self.nav.go_to(x, y, tol=tol, timeout=90.0, final_yaw=yaw)
        finally:
            self.nav.grid, self.nav.v_max = old_grid, old_v

    def align(self, ball, yaw):
        """몸 방향은 대충(골 안 조준이면 OK), 위치는 그 방향에 맞는 서는 자리로 정확히.
        빠른 걷기는 최소 회전 0.8 rad/s라 2-3°로 돌려 맞추기 어렵지만 옆·앞걸음 위치는 1-4 cm로 맞는다.
        -> (위치 오차 m, 실제 yaw, 조준 x) 또는 None."""
        for k in range(ALIGN_TRIES):
            p = self.nav.pose()
            if p is None:
                return None
            ax = self.kick.aim_x(ball, p[2])
            if not aim_ok(ball, ax):
                # A moving heading can be 20 degrees off by the time the feet stop.
                turn_to_stopped(self.nav, yaw, tol_deg=YAW_TOL)
                p = self.nav.pose()
                if p is None:
                    return None
                if not aim_ok(ball, self.kick.aim_x(ball, p[2])):
                    continue
            tx, ty = self.kick.stance_for_yaw(ball, p[2])
            # Once the settled stance is kickable, another minimum-speed step can overshoot it.
            self.nav.stop_at(tx, ty, tol=POS_OK, tries=2, rest=0.8, pulse_radius=0.12)
            self.nav.settle(0.3)
            p = self.nav.pose()
            if p is None:
                return None
            ax = self.kick.aim_x(ball, p[2])
            tx, ty = self.kick.stance_for_yaw(ball, p[2])
            err = math.hypot(tx - p[0], ty - p[1])
            ok = aim_ok(ball, ax)
            self.log(f"[M6] align {k + 1}: position error {err:.3f} m, aim x "
                     f"{'none' if ax is None else f'{ax:.2f}'}, yaw off centre "
                     f"{math.degrees(math.atan2(math.sin(p[2] - yaw), math.cos(p[2] - yaw))):+.1f} deg")
            # the sensor walking node steps 5-10 cm at its shortest: late tries settle for a little more
            if ok and err <= (POS_OK if k < ALIGN_TRIES - 2 else POS_LATE):
                return err, p[2], ax
        return None

    def shoot(self, ball):
        """공 하나 차기. True면 차기를 마침(골 여부는 따로 확인)."""
        tx, ty, yaw = self.kick.stance(ball, AIM)
        dx, dy = math.cos(yaw), math.sin(yaw)
        grid = self.grid_without(ball)
        pre = None
        for dist in PRE_DIST:
            cand = (tx - dist * dx, ty - dist * dy)
            r, c = grid.to_cell(*cand)
            if grid.free(r, c) and grid.clear[r, c] >= PRE_CLEAR:
                pre = cand
                break
        self.watch_keeper(True)
        if pre is None:
            self.log("[M6] no free spot behind the ball; walking straight to the kick stance")
        else:
            r, c = grid.to_cell(*pre)
            # near a wall a 1.8 m/s leg drifted 0.4 m sideways into it (12/16 c08, 2 of 3 runs)
            self.walk(grid, *pre, tol=0.15, yaw=yaw, v_max=PRE_V_NEAR_WALL if grid.clear[r, c] < 1.0 else None)
            self.nav.settle(0.3)
            # 다시 재기: 2 m보다 가까우면 공 아래쪽이 화면 밖으로 잘려 중심이 틀어진다(1.6 m에서 27 cm)
            p = self.nav.pose()
            near = p is not None and math.dist(p[:2], ball) < REMEASURE_MIN
            b = self.vision.ball(frames=3)
            if b is not None and math.dist(b, ball) < 0.6 and not (near and math.dist(b, ball) < 0.35):
                self.log(f"[M6] ball re-measured ({b[0]:.2f}, {b[1]:.2f}), moved {math.dist(b, ball):.2f} m")
                ball = b
                tx, ty, yaw = self.kick.stance(ball, AIM)
            elif b is not None:
                self.log(f"[M6] re-measure ({b[0]:.2f}, {b[1]:.2f}) ignored (too close: "
                         f"{math.dist(p[:2], ball):.1f} m); keeping ({ball[0]:.2f}, {ball[1]:.2f})")
        # 차는 자리로: 마지막 0.7 m는 방향을 유지한 채 옆·앞으로(Navigator NEAR)
        self.walk(self.grid_without(ball), tx, ty, tol=0.06, v_max=0.6)
        al = self.align(ball, yaw)
        if al is None:
            self.watch_keeper(False)
            self.log("[M6] could not reach a kick stance; retrying the approach")
            return False
        _, yaw, aim_x = al
        self.kick.wait_still()
        # Allow two keeper cycles plus camera latency when the approach yielded few samples.
        t_end = time.monotonic() + 2 * KEEPER_PERIOD + 2.0
        while time.monotonic() < t_end and len(self.keeper_samples) < MIN_KEEPER:
            time.sleep(0.05)
        self.watch_keeper(False)
        samples = list(self.keeper_samples)
        if not self.kick.wait_still(timeout=3.0, min_rest=0.0):
            # standing on the walking policy the robot sways a little: settle once more in place
            # instead of walking the whole approach again (2 min, 12/16)
            self.stop()
            self.nav.settle(0.8)
            if not self.kick.wait_still(timeout=3.0, min_rest=0.0):
                self.log("[M6] stance still moving; rechecking before shooting")
                return False
        now = self.kick.now()
        if now is None:
            self.log("[M6] no simulation clock for the keeper window; observing again")
            return False
        cross = t_cross(math.dist(ball, (aim_x, GOAL[1])))
        kx = keeper_line_x(ball, aim_x)
        start, amp = keeper_start(samples, now + 0.15, cross, kx)
        self.log(f"[M6] keeper: {len(samples)} samples, amplitude {amp if amp is None else round(amp, 2)}"
                 + ("" if start is None else f", kick at sim {start:.2f} (wait {start - now:.2f} s)"))
        if start is None:
            self.log("[M6] keeper window unavailable; observing again before shooting")
            return False
        if self.respawned.is_set():
            return False
        self._goal_seen = None           # each kick: goal looks start fresh
        return self.kick.run(speed=KICK_SPEED, start_at=start)

    def in_goal(self):
        """골키퍼 한 주기 동안 서로 다른 두 프레임에서 골 안 공 위치를 확인한다."""
        end = time.monotonic() + 3.2                 # 골키퍼 한 주기(3 s)보다 길게
        t = time.monotonic()                         # 지금부터 찍힌 새 영상만, 한 번씩
        n = 0
        previous = None
        while time.monotonic() < end:
            b = self.vision.ball(frames=1, box=GOAL_BOX, min_pts=5, newer_than=t)
            t = time.monotonic()
            n += 1
            if b is not None and inside_goal(b):
                self.log(f"[M6] goal candidate ({b[0]:.2f}, {b[1]:.2f}), frame {n}")
                # still rolling inside the goal: 8.82/1.75 then 8.48/1.75 one frame later was refused
                # and 95 s went into searching (12/18); both sightings are inside, so 0.6 m is enough
                if previous is not None and math.dist(previous, b) <= 0.6:
                    return True
                # a ball in a goal corner is seen in one frame per look (12/16: 6.91/1.07 then
                # 6.87/1.27 a look later, then 60 s of searching): a still ball across looks counts
                last = getattr(self, "_goal_seen", None)
                if previous is None and last is not None and math.dist(last, b) <= 0.3:
                    self.log("[M6] same goal candidate as the previous look")
                    return True
                previous = b
        if previous is not None:                     # keep the last sighting across empty looks
            self._goal_seen = previous
        self.log(f"[M6] no ball in the goal ({n} frames)")
        return False

    # ------------------------------------------------------------------ mission
    def run(self) -> MissionResult:
        """Play from scratch after every respawn (12/18: after a fall G1 went on to the old ball
        position and kicked at nothing, 90 s)."""
        self.begin_mission(6)
        self._t0 = time.monotonic()
        while True:
            self.respawned.clear()
            result = self.play()
            self.watch_keeper(False)
            # giving up while lying on the floor: the respawn comes 5 s (sim) after the fall
            if not self.respawned.is_set() and (result.status != FAIL or not self.respawned.wait(12.0)):
                return result
            self._goal_seen = None
            self.log("[M6] respawned: starting over from (16, 11)")
            self.nav.settle(0.5)

    def play(self) -> MissionResult:
        """Find the ball, kick, confirm the goal."""
        t0 = time.monotonic()
        if not self.enter_from_delivery_room():
            self.stop()
            return MissionResult(self.MISSION, status=FAIL, detail="Could not reach the corridor")
        ball = None
        confirmed = False
        for attempt in range(4):
            if self.respawned.is_set():
                break
            if ball is None:
                ball = self.walk_and_look(VIEW) or self.look_for_ball()
            if ball is None:
                self.log("[M6] ball not found")
                break
            # A moving view guides the search. Align the kick from fresh stationary depths.
            p = self.nav.pose()
            if p is None:
                break
            # come to rest from the walk first (12/18: braking from 1.3 m/s while turning, G1 fell once)
            self.nav.settle(0.4)
            self.nav.turn_to(math.atan2(ball[1] - p[1], ball[0] - p[0]), tol_deg=8.0)
            self.nav.settle(0.65)
            seen = ball
            ball = self.vision.ball(frames=3, newer_than=time.monotonic())
            if ball is None:
                continue
            if math.dist(ball, seen) > 0.3:
                # right after the turn the body can still sway (12/16: 0.6 m off, kicked wide):
                # settle, measure again and keep the two that agree
                self.nav.settle(0.8)
                again = self.vision.ball(frames=3, newer_than=time.monotonic())
                if again is not None:
                    pairs = sorted(((math.dist(a, b), a, b) for a, b in
                                    ((ball, again), (seen, again), (ball, seen))), key=lambda x: x[0])
                    _, a, b = pairs[0]
                    self.log(f"[M6] ball measurements disagree: seen ({seen[0]:.2f}, {seen[1]:.2f}), "
                             f"stopped ({ball[0]:.2f}, {ball[1]:.2f}), again ({again[0]:.2f}, {again[1]:.2f})")
                    ball = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            self.log(f"[M6] attempt {attempt + 1}: ball ({ball[0]:.2f}, {ball[1]:.2f}), "
                     f"{math.dist(ball, GOAL):.2f} m to the goal, {time.monotonic() - t0:.0f} s")
            kicked = self.shoot(ball)
            if self.respawned.is_set():
                break
            if kicked and self.in_goal():
                self.log(f"[M6] ball in the goal, {time.monotonic() - t0:.0f} s")
                confirmed = True
                break
            self.nav.settle(0.3)
            ball = self.vision.ball(frames=3)          # 남은 공을 지금 자리에서 먼저 찾는다
            if ball is None and kicked:
                # 멀리서 골키퍼·각도 때문에 골 안 공을 못 봤을 수 있다: 골 앞 4 m에서 다시 확인
                self.nav.go_to(*GOAL_VIEW, tol=0.3, timeout=60.0, final_yaw=-math.pi / 2)
                self.nav.settle(0.3)
                if self.in_goal():
                    self.log(f"[M6] ball in the goal (seen from the goal view), {time.monotonic() - t0:.0f} s")
                    confirmed = True
                    break
                last = getattr(self, "_goal_seen", None)
                # a ball by a post sits at the edge of the view (12/16 c01: 11.56/1.09, then
                # 60 s of searching the pitch): face the earlier sighting and look again. With no
                # sighting face each goal corner (12/18 random r2: ball at 7.74/0.93, the look
                # straight ahead from the goal view missed it and 60 s went into searching the
                # pitch; facing that corner it is seen in every frame)
                for spot, why in (((last, "the earlier sighting"),) if last is not None else
                                  ((GOAL_CORNERS[0], "the left goal corner"),
                                   (GOAL_CORNERS[1], "the right goal corner"))):
                    p = self.nav.pose()
                    if p is None or self.respawned.is_set():
                        break
                    self.nav.turn_to(math.atan2(spot[1] - p[1], spot[0] - p[0]), tol_deg=8.0)
                    self.nav.settle(0.5)
                    if self.in_goal():
                        self.log(f"[M6] ball in the goal (facing {why}), {time.monotonic() - t0:.0f} s")
                        confirmed = True
                        break
                if confirmed:
                    break
                ball = self.vision.ball(frames=3)
            if ball is None:
                ball = self.look_for_ball()
        self.stop()
        if confirmed:
            return self.result()
        return MissionResult(self.MISSION, status=FAIL, detail="No goal confirmed by the camera")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
