#!/usr/bin/env python3

from __future__ import annotations

import copy
import math
import os
import sys
import threading
import time
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
from message_filters import Subscriber, TimeSynchronizer
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Empty
from tf2_ros import TransformException

from custom.mission_6.learned_kick import LearnedKick
from custom.mission_6.ball_action import WalkingPush
from custom.mission_6.ball_vision import locate_ball
from custom.navigation.nav import Navigator
from mission_api import FAIL, Mission, MissionResult, run_standalone

GOAL = (9.25, 1.4)
FINISH_RADIUS = 2.0


def contact_plan(ball, push, finisher):
    """Choose a short advance, or finish when a fresh ball lies near the goal centre."""
    near = math.dist(ball, GOAL) <= FINISH_RADIUS
    # Recover a wide ball toward the middle of the pitch before aiming through a post.
    target = GOAL if 6.82 < ball[0] < 11.68 else (GOAL[0], max(ball[1], 3.6))
    distance = math.dist(target, ball)
    direction = tuple((g - b) / distance for g, b in zip(target, ball))
    return (finisher if near else push), direction


def inside_goal(ball):
    """Check the published scoring bounds for a ball observed on the ground."""
    return 6.82 <= ball[0] <= 11.68 and 0.66 <= ball[1] <= 1.96


def approach(nav, ball, direction, distance):
    """Reach a stance behind the ball while keeping the approach route off the ball."""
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
        if not grid.free(*grid.to_cell(*stance)) or not nav.grid.segment_free(*stance, *ball):
            continue
        path = grid.plan(pose[:2], stance)
        if path and all(grid.segment_free(*a, *b) for a, b in zip(path, path[1:])):
            # Use the same masked map for lookahead shortcuts while walking.
            walker = copy.copy(nav)
            walker.grid = grid
            if walker.follow(path, tol=0.12, timeout=180) and nav.turn_to(yaw, timeout=60):
                return stance
            break
    return None


class Mission6(Mission):
    MISSION = 6

    def __init__(self, action=None) -> None:
        """Select the contact strategy and subscribe to synchronized depth and intrinsics."""
        super().__init__()
        self.push = WalkingPush()
        mode = os.environ.get("M6_FINISHER", "push")
        if mode not in ("push", "kick"):
            raise ValueError("M6_FINISHER must be push or kick")
        self.finisher = action if action is not None else (
            LearnedKick(self) if mode == "kick" else self.push)
        self.ready = threading.Condition()
        self.frame = None
        self.reset = threading.Event()
        streams = [Subscriber(self, kind, topic, qos_profile=qos_profile_sensor_data)
                   for kind, topic in ((Image, "/camera/depth/image_raw"),
                                       (CameraInfo, "/camera/camera_info"))]
        self.sync = TimeSynchronizer(streams, 5)
        self.sync.registerCallback(self.on_frame)
        self.create_subscription(Empty, "/g1/respawned", self.on_reset, 10)

    def on_frame(self, depth, info):
        """Wake the observer with a matching pair."""
        with self.ready:
            self.frame = (depth, info)
            self.ready.notify_all()

    def on_reset(self, _message):
        """Interrupt navigation and invalidate the previous placement."""
        with self.ready:
            self.reset.set()
            self.frame = None
            self.ready.notify_all()

    def observe(self):
        """Transform fresh depth samples at capture time and locate the ball."""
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
                msg, info = previous
            frames += 1
            if (msg.encoding != "32FC1" or info.header.frame_id != msg.header.frame_id
                    or (msg.width, msg.height) != (info.width, info.height)):
                continue
            try:
                tf = self._tf().lookup_transform("map", msg.header.frame_id,
                       Time.from_msg(msg.header.stamp), timeout=Duration(seconds=1.0)).transform
            except TransformException as exc:
                last_error = str(exc)
                continue
            transformed += 1
            q, t = tf.rotation, tf.translation
            rotation = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            depth = np.ndarray((msg.height, msg.width), ">f4" if msg.is_bigendian else "<f4",
                               buffer=msg.data, strides=(msg.step, 4))
            ball = locate_ball(depth, info.k, rotation, [t.x, t.y, t.z])
            if ball is not None:
                return ball
        self.log(f"[M6] Observation empty: frames={frames}, transformed={transformed}, "
                 f"reset={self.reset.is_set()}, tf_error={last_error}")
        return None

    def search(self, nav):
        """Sweep the pitch from opposite sides to cover the near-camera blind area."""
        for x, y, headings in ((12.1, 9.1, (-145, -105, -175, -75)),
                               (6.6, 9.1, (-45, -85, -5, -115))):
            if not nav.go_to(x, y):
                self.log(f"[M6] Search navigation failed: target=({x}, {y})")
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
        nav = Navigator(self, interrupted=self.reset)
        while True:
            self.reset.clear()
            try:
                result = self.play(nav)
            finally:
                self.stop()
            if not self.reset.is_set():
                return result

    def play(self, nav):
        """Reobserve the ball after each contact and verify entry before returning."""
        ball = self.search(nav)
        for attempt in range(33):
            if ball is None or self.reset.is_set():
                return MissionResult(6, status=FAIL, detail="Ball not observed")
            if inside_goal(ball):
                nav.settle(0.5)
                ball = self.observe()
                if ball is not None and inside_goal(ball):
                    return self.result()
                if ball is None:
                    ball = self.search(nav)
                continue
            if attempt == 32:
                break
            self.log(f"[M6] Approach {attempt + 1}: ball ({ball[0]:.2f}, {ball[1]:.2f})")
            action, direction = contact_plan(ball, self.push, self.finisher)
            stance = approach(nav, ball, direction, action.stance_distance)
            if stance is None:
                return MissionResult(6, status=FAIL, detail="Cannot reach a clear contact stance")
            nav.settle(0.3)
            updated = self.observe()
            if updated is None:
                if self.reset.is_set():
                    return MissionResult(6, status=FAIL, detail="Placement reset during approach")
                self.log("[M6] Ball out of view at contact stance; searching again")
                ball = self.search(nav)
                continue
            if inside_goal(updated) or math.dist(ball, updated) > 0.15:
                ball = updated
                continue
            next_action, next_direction = contact_plan(updated, self.push, self.finisher)
            if next_action is not action or np.dot(direction, next_direction) < math.cos(math.radians(10)):
                ball = updated
                continue
            ball = updated
            direction = next_direction
            before = ball
            self.log(f"[M6] Contact {type(action).__name__}: ball={ball}, direction={direction}")
            if self.reset.is_set() or not action.execute(nav, ball, direction):
                return MissionResult(6, status=FAIL, detail="Contact action interrupted or obstructed")
            nav.settle(0.5)
            ball = self.observe()
            pose = nav.pose()
            if ball is None or (pose is not None and not inside_goal(ball)
                                and math.dist(pose[:2], ball) < 0.65):
                # A short push often leaves the ball below the camera.
                if not nav.go_to(*stance, tol=0.12, final_yaw=math.atan2(direction[1], direction[0])):
                    return MissionResult(6, status=FAIL, detail="Cannot regain observation stance")
                nav.settle(0.3)
                ball = self.observe()
            if ball is None:
                ball = self.search(nav)
            if ball is not None:
                self.log(f"[M6] Reobserved ({ball[0]:.2f}, {ball[1]:.2f}), "
                         f"goal distance {math.dist(before, GOAL):.2f} -> {math.dist(ball, GOAL):.2f} m")
        return MissionResult(6, status=FAIL, detail="Contact limit reached without confirmed goal")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission6))
