#!/usr/bin/env python3

from __future__ import annotations

import copy
import math
import os
import sys
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
from message_filters import Subscriber, TimeSynchronizer
from rclpy.duration import Duration
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty
from tf2_ros import TransformException

from custom.mission_6.learned_kick import LearnedKick
from custom.mission_6.ball_action import PUSH_FOOT_OFFSET, STANCE_WALL_CLEARANCE, WalkingPush, recover_wall, recover_wall_kick
from custom.mission_6.ball_vision import locate_ball, locate_keeper
from custom.navigation.nav import Navigator
from custom.navigation.walk_cmd import LIMITS, MIN_MOVE, send
from ros2_bridge.tools.sensors import load_sensors
from mission_api import FAIL, Mission, MissionResult, run_standalone

GOAL = (9.25, 1.4)
FINISH_RADIUS = 2.0
KEEPER_PERIOD = 3.0  # 공개된 v3 규칙의 왕복 주기. 위상은 센서로만 구한다.
# Keep over a metre of goal-mouth margin for measured lateral walking-contact scatter.
GOAL_LANES = (8.0, 10.5)


def camera_pitch_correction():
    """센서 설정과 제공 URDF의 고정 카메라 각도 차이를 광학 좌표계에서 보정한다."""
    urdf = SRC_ROOT / "environment/robots/description/g1_description/g1_sensors.urdf"
    origin = ET.parse(urdf).find("./joint[@name='camera_link_joint']/origin")
    nominal = float(origin.attrib["rpy"].split()[1])
    configured = load_sensors(SRC_ROOT / "custom/robot.yaml")["g1"]["camera"]["pitch_deg"]
    return Rotation.from_euler("x", nominal - math.radians(configured)).as_matrix()


class BallNavigator(Navigator):
    """공 접근 후 발 자세에 따라 멎는 회전을 센서 피드백으로 복구한다."""

    def turn_to(self, yaw_goal, tol_deg=5.0, timeout=15.0):
        """방향 변화가 4초간 없으면 이번 회전의 최소 입력을 제한적으로 높인다."""
        deadline = time.monotonic() + timeout
        progress_yaw = None
        progress_at = time.monotonic()
        turn_floor = MIN_MOVE[2]
        try:
            while time.monotonic() < deadline:
                if self.interrupted is not None and self.interrupted.is_set():
                    return False
                pose = self.m.pose(timeout=0.2)
                if pose is None:
                    self.m.stop()
                    continue
                yaw = pose[2]
                error = math.atan2(math.sin(yaw_goal - yaw), math.cos(yaw_goal - yaw))
                if abs(math.degrees(error)) < tol_deg:
                    self.settle(0.5)
                    stopped = self.m.pose(timeout=0.2)
                    if stopped is not None:
                        remaining = math.atan2(math.sin(yaw_goal - stopped[2]),
                                               math.cos(yaw_goal - stopped[2]))
                        if abs(math.degrees(remaining)) < tol_deg:
                            return True
                        self.log(f"[M6] Turn coast: target={math.degrees(yaw_goal):.1f}, "
                                 f"stopped={math.degrees(stopped[2]):.1f}")
                    continue
                now = time.monotonic()
                pulse_seconds = 0.12
                progress = (None if progress_yaw is None else
                            math.atan2(math.sin(yaw - progress_yaw), math.cos(yaw - progress_yaw)))
                if progress is None or abs(progress) > math.radians(3):
                    progress_yaw, progress_at = yaw, now
                elif now - progress_at > 4:
                    turn_floor = min(MIN_MOVE[2] + 0.4, LIMITS[2][1], turn_floor + 0.2)
                    progress_at = now
                    pulse_seconds = 0.30
                    self.log(f"[M6] Turn recovery: yaw={math.degrees(yaw):.1f}, "
                             f"target={math.degrees(yaw_goal):.1f}, minimum={turn_floor:.2f}")
                speed = max(turn_floor, min(self.w_max, self.W_ICP, 1.5 * abs(error)))
                send(self.m, 0.0, 0.0, math.copysign(speed, error))
                if abs(error) < math.radians(25):
                    time.sleep(pulse_seconds)
                    self.settle(0.45)
                else:
                    time.sleep(0.05)
            self.log(f"[M6] Turn timeout: target={math.degrees(yaw_goal):.1f}, pose={self.pose()}")
            return False
        finally:
            self.m.stop()


def contact_plan(ball, push, finisher, lane):
    """Align with a goal-side lane before advancing past the moving goalkeeper."""
    goal = (lane, GOAL[1])
    # 골키퍼 통로에 남은 공이 이미 두 포스트 안쪽이면 가장 짧게 골선을 넘긴다.
    if finisher is push and 7.32 <= ball[0] <= 11.18 and 1.96 < ball[1] < 2.9:
        return push, (0.0, -1.0)
    near = math.dist(ball, goal) <= FINISH_RADIUS
    # A short push moves the ball about 0.7–0.9 m; smaller side corrections overshoot.
    if abs(ball[0] - lane) > 1.0:
        # 골키퍼 앞쪽에서 가로 정렬을 끝낸다. 가까워진 뒤 중앙으로 꺾어 들어가지 않는다.
        target = (lane, max(4.5, ball[1] - 1.0) if ball[1] > 4.5 else ball[1])
    else:
        target = goal
    distance = math.dist(target, ball)
    direction = tuple((g - b) / distance for g, b in zip(target, ball))
    return (finisher if near and target == goal else push), direction


def keeper_peak(samples, side):
    """부분적으로 보이는 골키퍼 궤적에 공식 주기의 사인파를 맞춰 같은 쪽 끝 시각을 구한다."""
    values = np.asarray(samples)
    t = values[:, 0] - values[0, 0]
    omega = 2 * math.pi / KEEPER_PERIOD
    design = np.column_stack((np.ones_like(t), np.cos(omega * t), np.sin(omega * t)))
    _, a, b = np.linalg.lstsq(design, values[:, 1], rcond=None)[0]
    if math.hypot(a, b) < 0.15:
        return None
    return values[0, 0] + math.atan2(side * b, side * a) / omega


def inside_goal(ball):
    """Check the published scoring bounds for a ball observed on the ground."""
    return 6.82 <= ball[0] <= 11.68 and 0.66 <= ball[1] <= 1.96


def approach(nav, ball, direction, distance):
    """공을 피해 정지 오차와 방향 보정 여유가 있는 준비 지점으로 이동한다."""
    grid = copy.copy(nav.grid)
    grid.blocked = grid.blocked.copy()
    row, col = grid.to_cell(*ball)
    rr, cc = np.ogrid[:grid.blocked.shape[0], :grid.blocked.shape[1]]
    grid.blocked |= ((rr - row) ** 2 + (cc - col) ** 2) * grid.cell ** 2 <= 0.45 ** 2
    pose = nav.pose()
    if pose is None or not grid.free(*grid.to_cell(*pose[:2])):
        return None
    yaw = math.atan2(direction[1], direction[0])
    for gap in np.arange(distance, 0.55, -0.15):
        stance = (ball[0] - gap * direction[0], ball[1] - gap * direction[1])
        # 정지 오차 0.12m 안의 위치도 안전해야 다음 접근에서 막힌 셀에 갇히지 않는다.
        lo = grid.to_cell(stance[0] - 0.12, stance[1] - 0.12)
        hi = grid.to_cell(stance[0] + 0.12, stance[1] + 0.12)
        sr, sc = grid.to_cell(*stance)
        if (not grid.inside(*lo) or not grid.inside(*hi)
                or grid.clear[sr, sc] < STANCE_WALL_CLEARANCE
                or grid.blocked[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1].any()
                or not nav.grid.segment_free(*stance, *ball)):
            continue
        path = grid.plan(pose[:2], stance)
        if path and all(grid.segment_free(*a, *b) for a, b in zip(path, path[1:])):
            # Use the same masked map for lookahead shortcuts while walking.
            original_grid = nav.grid
            nav.grid = grid
            try:
                reached = nav.follow(path, tol=0.12, timeout=180)
            finally:
                nav.grid = original_grid
            if reached and nav.turn_to(yaw, timeout=60):
                # 실내에서도 회전 후 밀리면 공을 놓치므로 정지한 위치까지 보정한다.
                if nav.stop_at(*stance, tol=0.12, rest=0.5) > 0.18:
                    return None
                return stance
            break
    return None


def approach_goal_view(nav, ball, behind_keeper=False):
    """골 안의 공이 먼 영상에서 사라지면 골키퍼 통로 밖의 가까운 위치에서 재확인한다."""
    view = (ball[0], 4.1)
    if behind_keeper:
        # 이미 골 쪽으로 지나온 로봇이 후진하다 골키퍼와 재충돌하지 않게 한다.
        pose = nav.pose()
        if pose is None or pose[1] > 2.1:
            return False
        # 하향 카메라의 관측 거리를 확보하고 골대 중앙 쪽에 선다.
        inward = -1 if ball[0] >= GOAL[0] else 1
        view = (ball[0] + inward * 1.9, 1.55)
        if not nav.grid.segment_free(*pose[:2], *view):
            return False
    if not nav.grid.free(*nav.grid.to_cell(*view)):
        return False
    nav.log(f"[M6] Goal confirmation view: ball={ball}, view={view}")
    aim_y = GOAL[1] if behind_keeper and not inside_goal(ball) else ball[1]
    return (nav.go_to(*view, tol=0.12, timeout=90)
            and nav.turn_to(math.atan2(aim_y - view[1], ball[0] - view[0]), timeout=60))


def retreat(nav, stance):
    """Backtrack the clear contact segment while keeping the camera pointed at the ball."""
    pose = nav.pose()
    if pose is None or not nav.grid.segment_free(*pose[:2], *stance):
        return False
    # Use the navigator's bounded body-frame motion along the just-walked straight segment.
    original_near = nav.NEAR
    original_look = nav.look
    nav.NEAR = math.dist(pose[:2], stance) + 0.5
    nav.look = max(nav.look, nav.NEAR)
    try:
        return nav.follow([pose[:2], stance], tol=0.12, timeout=120)
    finally:
        nav.NEAR = original_near
        nav.look = original_look


class Mission6(Mission):
    MISSION = 6

    def __init__(self, action=None) -> None:
        """접촉 전략을 고르고 공개 시뮬레이션 시계와 동기화된 RGB-D를 사용한다."""
        super().__init__()
        self.set_parameters([Parameter('use_sim_time', value=True)])
        self.push = WalkingPush()
        self.wall_kick = None
        self.wall_mode = os.environ.get("M6_WALL_ACTION", "walk")
        if self.wall_mode not in ("walk", "kick"):
            raise ValueError("M6_WALL_ACTION must be walk or kick")
        mode = os.environ.get("M6_FINISHER", "push")
        if mode not in ("push", "kick"):
            raise ValueError("M6_FINISHER must be push or kick")
        self.finisher = action if action is not None else (
            LearnedKick(self) if mode == "kick" else self.push)
        self.ready = threading.Condition()
        self.camera_correction = camera_pitch_correction()
        self.frame = None
        self.reset = threading.Event()
        streams = [Subscriber(self, kind, topic, qos_profile=qos_profile_sensor_data)
                   for kind, topic in ((Image, "/camera/depth/image_raw"),
                                       (CameraInfo, "/camera/camera_info"),
                                       (Image, "/camera/color/image_raw"))]
        self.sync = TimeSynchronizer(streams, 5)
        self.sync.registerCallback(self.on_frame)
        self.create_subscription(Empty, "/g1/respawned", self.on_reset, 10)

    def on_frame(self, depth, info, colour):
        """Wake the observer with depth, calibration and colour from the same frame."""
        with self.ready:
            self.frame = (depth, info, colour)
            self.ready.notify_all()

    def on_reset(self, _message):
        """Interrupt navigation and invalidate the previous placement."""
        with self.ready:
            self.reset.set()
            self.frame = None
            self.ready.notify_all()

    def observe(self, keeper=False):
        """Locate the ball or keeper in RGB-D transformed at its public sensor timestamp."""
        deadline = time.monotonic() + 6.0
        frames = transformed = 0
        last_error = None
        with self.ready:
            previous = self.frame
        while time.monotonic() < deadline:
            with self.ready:
                fresh = self.ready.wait_for(lambda: self.reset.is_set() or self.frame is not previous,
                                            timeout=max(0, deadline - time.monotonic()))
                if not fresh or self.reset.is_set():
                    break
                previous = self.frame
                msg, info, colour = previous
            frames += 1
            if (msg.encoding != "32FC1" or colour.encoding != "rgb8"
                    or info.header.frame_id != msg.header.frame_id
                    or colour.header.frame_id != msg.header.frame_id
                    or (msg.width, msg.height) != (info.width, info.height)
                    or (msg.width, msg.height) != (colour.width, colour.height)):
                continue
            try:
                tf = self._tf().lookup_transform("map", msg.header.frame_id,
                       Time.from_msg(msg.header.stamp), timeout=Duration(seconds=1.0)).transform
            except TransformException as exc:
                last_error = str(exc)
                continue
            transformed += 1
            q, t = tf.rotation, tf.translation
            rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix() @ self.camera_correction
            depth = np.ndarray((msg.height, msg.width), ">f4" if msg.is_bigendian else "<f4",
                               buffer=msg.data, strides=(msg.step, 4))
            rgb = np.ndarray((colour.height, colour.width, 3), np.uint8,
                             buffer=colour.data, strides=(colour.step, 3, 1))
            if keeper:
                x = locate_keeper(depth, info.k, rotation, [t.x, t.y, t.z])
                if x is not None:
                    stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    return stamp, x
            else:
                ball = locate_ball(depth, info.k, rotation, [t.x, t.y, t.z], rgb)
                if ball is not None:
                    return ball
        self.log(f"[M6] Observation empty: frames={frames}, transformed={transformed}, "
                 f"reset={self.reset.is_set()}, tf_error={last_error}")
        return None

    def wait_for_keeper(self, nav, ball, direction):
        """영상에서 위상을 구하고 공개 시뮬레이션 시계로 골키퍼 접촉 시작을 맞춘다."""
        # 정지 끝점이 앞당겨져도 한 발을 내디딜 거리를 남긴다.
        gap = max(1.2, (4.1 - ball[1] - PUSH_FOOT_OFFSET * direction[0]) / -direction[1])
        stage = (ball[0] - gap * direction[0] - PUSH_FOOT_OFFSET * direction[1],
                 ball[1] - gap * direction[1] + PUSH_FOOT_OFFSET * direction[0])
        if not nav.go_to(*stage, tol=0.08, timeout=90):
            return False
        if not nav.turn_to(math.atan2(direction[1], direction[0]), timeout=60):
            return False
        nav.settle(0.3)
        self.log(f"[M6] Waiting for keeper from {nav.pose()}")
        side = 1 if ball[0] > GOAL[0] else -1
        samples = []
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and not self.reset.is_set():
            sample = self.observe(keeper=True)
            if sample is None:
                continue
            samples.append(sample)
            if len(samples) >= 20 and samples[-1][0] - samples[0][0] >= 2 * KEEPER_PERIOD:
                break
        if len(samples) < 20 or samples[-1][0] - samples[0][0] < 2 * KEEPER_PERIOD:
            self.log("[M6] Keeper motion not observed")
            return False
        peak = keeper_peak(samples, side)
        if peak is None:
            self.log("[M6] Keeper motion amplitude too small")
            return False
        period = KEEPER_PERIOD
        # 조기 제동한 보행의 접촉 지연과 공 전진 속도를 반영한다(별도 접촉 기록으로 진단).
        crossing_distance = max(0.0, (ball[1] - 2.4) / -direction[1])
        delay = 1.7 + crossing_distance / 1.1
        if ball[1] < 2.9:
            # 공이 이미 골키퍼 뒤라면 로봇이 통로를 지나는 시각을 맞춘다.
            pose = nav.pose()
            if pose is None:
                return False
            delay = 0.4 + max(0.0, (pose[1] - 2.4) / -direction[1]) / WalkingPush.cross_speed
        launch = peak + period / 2 - delay
        now = self.get_clock().now().nanoseconds / 1e9
        while launch <= now + 0.1:
            launch += period
        self.log(f"[M6] Keeper period={period:.2f}s, arrival delay={delay:.2f}s, launch={launch:.2f}")
        while time.monotonic() < deadline and not self.reset.is_set():
            stamp = self.get_clock().now().nanoseconds / 1e9
            # 프레임 갱신이나 CPU 지연으로 시점을 놓쳤다면 늦게 치지 않고 다음 왕복을 기다린다.
            if stamp > launch + 0.15:
                self.log(f"[M6] Keeper window missed by {stamp-launch:.2f}s; waiting for next period")
                launch += period
                continue
            if stamp >= launch:
                self.log(f"[M6] Keeper timed start: t={stamp:.2f}")
                return True
            time.sleep(0.01)
        return False

    def search(self, nav, scan_here=False):
        """Rescan locally after losing the ball, then sweep from opposite pitch sides."""
        locations = []
        pose = nav.pose() if scan_here else None
        if pose is not None:
            heading = math.degrees(pose[2])
            locations.append((pose[0], pose[1],
                              tuple(heading + offset for offset in (0, 45, -45, 90, -90, 180))))
        locations.extend(((12.1, 9.1, (-145, -105, -175, -75)),
                          (6.6, 9.1, (-45, -85, -5, -115))))
        for x, y, headings in locations:
            if not nav.go_to(x, y, log_every=5.0):
                self.log(f"[M6] Search navigation failed: target=({x}, {y}), pose={nav.pose()}")
                return None
            for angle in headings:
                self.log(f"[M6] Search heading {angle} deg at ({x}, {y})")
                if not nav.turn_to(math.radians(angle), timeout=60):
                    self.log(f"[M6] Search turn failed: target={angle} deg, pose={nav.pose()}")
                    return None
                nav.settle(0.3)
                ball = self.observe()
                if ball is not None:
                    return ball
        return None

    def run(self) -> MissionResult:
        """Run a fresh search and scoring loop for each placement."""
        self.begin_mission(6)
        nav = BallNavigator(self, interrupted=self.reset)
        while True:
            self.reset.clear()
            try:
                result = self.play(nav)
            finally:
                self.stop()
            if not self.reset.is_set():
                return result

    def play(self, nav):
        """Retreat after short pushes, reobserve the ball, and verify goal entry."""
        ball = self.search(nav)
        if ball is None:
            return MissionResult(6, status=FAIL, detail="Ball not observed")
        # 한 번 선택한 쪽을 유지해 작은 관측 오차 때문에 좌우 목표가 바뀌지 않게 한다.
        lane = min(GOAL_LANES, key=lambda x: abs(x - ball[0]))
        self.log(f"[M6] Goal-side lane x={lane:.2f}")
        recovery_attempts = 0
        for attempt in range(33):
            if ball is None or self.reset.is_set():
                return MissionResult(6, status=FAIL, detail="Ball not observed")
            if inside_goal(ball):
                goal_ball = ball
                nav.settle(0.5)
                ball = self.observe()
                if ball is not None and inside_goal(ball):
                    return self.result()
                if ball is None:
                    pose = nav.pose()
                    behind = pose is not None and pose[1] <= 2.1
                    if approach_goal_view(nav, goal_ball, behind_keeper=behind):
                        nav.settle(0.3)
                        ball = self.observe()
                    if ball is None:
                        if behind:
                            return MissionResult(6, status=FAIL, detail="Goal-side confirmation unavailable")
                        ball = self.search(nav, scan_here=True)
                continue
            if attempt == 32:
                break
            self.log(f"[M6] Approach {attempt + 1}: ball ({ball[0]:.2f}, {ball[1]:.2f})")
            action, direction = contact_plan(ball, self.push, self.finisher, lane)
            stance = approach(nav, ball, direction, action.stance_distance)
            if stance is None:
                # 벽을 따라 굴러간 공도 반대 방향으로 다시 회수할 여유를 준다.
                if recovery_attempts < 6 and ball[1] > 3.2:
                    recovery_attempts += 1
                    inward = 1 if ball[0] < GOAL[0] else -1
                    view = (ball[0] + 2.1 * inward, ball[1])
                    if (nav.go_to(*view, tol=0.12)
                            and nav.turn_to(math.pi if inward > 0 else 0, timeout=60)):
                        nav.settle(0.3)
                        updated = self.observe()
                        if updated is not None:
                            ball = updated
                    if self.wall_mode == "kick":
                        if self.wall_kick is None:
                            self.wall_kick = LearnedKick(self)
                        recovered = recover_wall_kick(nav, ball, self.wall_kick)
                    else:
                        recovered = recover_wall(nav, ball)
                    if recovered:
                        nav.settle(0.3)
                        ball = self.search(nav, scan_here=True)
                        continue
                return MissionResult(6, status=FAIL, detail="Cannot recover a clear contact stance")
            nav.settle(0.3)
            if math.dist(stance, ball) < self.push.stance_distance - 0.05 and ball[1] > 3.1:
                self.log("[M6] Close stance: retaining the ball observation from the clear approach")
                updated = ball
            else:
                updated = self.observe()
            if updated is None:
                if self.reset.is_set():
                    return MissionResult(6, status=FAIL, detail="Placement reset during approach")
                self.log("[M6] Ball out of view at contact stance; searching again")
                ball = self.search(nav, scan_here=True)
                continue
            if inside_goal(updated) or math.dist(ball, updated) > 0.15:
                ball = updated
                continue
            next_action, next_direction = contact_plan(updated, self.push, self.finisher, lane)
            if next_action is not action or np.dot(direction, next_direction) < math.cos(math.radians(10)):
                ball = updated
                continue
            ball = updated
            direction = next_direction
            before = ball
            self.log(f"[M6] Contact {type(action).__name__}: ball={ball}, direction={direction}")
            crossing = action is self.push and ball[1] <= 3.5 and direction[1] < -0.5
            setup = action is self.push and 3.5 < ball[1] < 5.0 and direction[1] < -0.5
            self.log(f"[M6] Contact mode: {'cross' if crossing else 'setup' if setup else 'advance'}")
            if crossing:
                if not self.wait_for_keeper(nav, ball, direction):
                    return MissionResult(6, status=FAIL, detail="No safe keeper opening observed")

            if self.reset.is_set():
                return MissionResult(6, status=FAIL, detail="Placement reset before contact")
            if crossing:
                completed = self.push.cross(nav, ball, direction)
            elif setup:
                completed = self.push.setup(nav, ball, direction)
            else:
                completed = action.execute(nav, ball, direction)
            if not completed:
                return MissionResult(6, status=FAIL, detail="Contact action interrupted or obstructed")
            nav.settle(0.5)
            # 짧은 밀기 직후 공이 카메라 아래에 가려지므로 먼저 관측 거리를 확보한다.
            # 이때 멀리 있는 골대 조각을 공으로 오인해 후퇴를 건너뛰지 않게 한다.
            if action is self.push:
                if crossing and before[1] < 2.9:
                    positioned = approach_goal_view(nav, before, behind_keeper=True)
                else:
                    positioned = (retreat(nav, stance) and
                                  nav.turn_to(math.atan2(direction[1], direction[0]), timeout=60))
                if not positioned:
                    return MissionResult(6, status=FAIL, detail="Cannot regain observation stance")
                nav.settle(0.3)
            ball = self.observe()
            pose = nav.pose()
            if action is not self.push and (ball is None or (
                    pose is not None and not inside_goal(ball)
                    and math.dist(pose[:2], ball) < 0.65)):
                # A kick can also leave the ball below the camera.
                if (not nav.go_to(*stance, tol=0.12)
                        or not nav.turn_to(math.atan2(direction[1], direction[0]), timeout=60)):
                    return MissionResult(6, status=FAIL, detail="Cannot regain observation stance")
                nav.settle(0.3)
                ball = self.observe()
            if ball is None:
                ball = self.search(nav, scan_here=True)
            if ball is not None:
                self.log(f"[M6] Reobserved ({ball[0]:.2f}, {ball[1]:.2f}), "
                         f"goal distance {math.dist(before, GOAL):.2f} -> {math.dist(ball, GOAL):.2f} m")
        return MissionResult(6, status=FAIL, detail="Contact limit reached without confirmed goal")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
