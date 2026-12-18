"""미션 6 차기: 멈춰 선 G1에서 학습한 킥 정책(v5b)을 50 Hz로 실행한다.

정책은 걷기 정책의 정지 자세에서 바로 시작하도록 학습됐다(보간 없음). 시작 순간의 골반 자세는
우리 위치 추정 TF(map -> pelvis), 이후는 IMU 자이로 적분. 관절 명령을 멈추면 공식 제어기가
0.2 s(sim) 뒤 걷기로 돌아간다.

    kick = Kick(mission)                     # Mission.__init__에서 (구독 생성)
    kick.wait_still()
    kick.run(speed=8.0, start_at=None)       # start_at: 이 sim 시각까지 기다렸다가 시작
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from custom.mission_6.timed_kick_policy import KickPolicy

EASE_S = float(__import__("os").environ.get("M6_EASE_S", "0"))   # s sim: arms to the walking pose after a kick. 0.5 tried 12/18: 14 of 25 runs fell (was 4 of 38) -> off
T_CONTACT = 0.93            # 킥 시작 -> 공이 움직이기 시작(오프라인 대회 모델 측정, 8 m/s)


def t_cross(dist_to_goal: float) -> float:
    """킥 시작 -> 공이 골키퍼 줄(y 2.94)을 지나는 시간(s). 측정: 3.5 m 1.19 s, 7.5 m 1.83 s."""
    return 0.63 + 0.159 * dist_to_goal


class Kick:
    def __init__(self, mission):
        from rclpy.qos import qos_profile_sensor_data
        from rosgraph_msgs.msg import Clock
        from sensor_msgs.msg import Imu, JointState
        self.m = mission
        self.policy = KickPolicy(mission.policies["timed_kick"])
        d = self.policy.data
        self.stance_fwd, self.stance_right = float(d["stance_fwd"]), float(d["stance_right"])
        self.goal_offset = float(d["goal_offset"])
        self.lock = threading.Lock()
        self.stamp = self.joint_stamp = self.imu_stamp = None
        self.q = self.qd = self.gyro = None
        self.rot = None
        self.prev_imu = None
        self._JointState = JointState
        self.cmd = mission.create_publisher(JointState, "/g1/joint_command", 10)
        self.gains = mission.create_publisher(JointState, "/g1/joint_gains", 10)
        mission.create_subscription(JointState, "/joint_states", self._on_joints, qos_profile_sensor_data)
        mission.create_subscription(Imu, "/imu", self._on_imu, qos_profile_sensor_data)
        mission.create_subscription(Clock, "/clock", self._on_clock, qos_profile_sensor_data)

    # --- sensors
    def _on_clock(self, msg):
        with self.lock:
            self.stamp = msg.clock.sec + msg.clock.nanosec * 1e-9

    def _on_joints(self, msg):
        idx = {n: i for i, n in enumerate(msg.name)}
        if not all(n in idx for n in self.policy.names) or len(msg.velocity) != len(msg.name):
            return
        k = [idx[n] for n in self.policy.names]
        with self.lock:
            self.q = np.asarray(msg.position)[k]
            self.qd = np.asarray(msg.velocity)[k]
            self.joint_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def _on_imu(self, msg):
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        g = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        with self.lock:
            if self.rot is not None and self.prev_imu is not None and 0 < st - self.prev_imu < 0.2:
                self.rot = self.rot * Rotation.from_rotvec(g * (st - self.prev_imu))
            self.prev_imu = self.imu_stamp = st
            self.gyro = g

    def now(self):
        with self.lock:
            return self.stamp

    # --- geometry
    def stance(self, ball, aim):
        """공과 조준점 -> (골반 목표 x, y, yaw). 학습과 같은 배치: 공이 골반 앞 stance_fwd, 오른쪽 stance_right."""
        yaw = math.atan2(aim[1] - ball[1], aim[0] - ball[0]) + self.goal_offset
        dx, dy = math.cos(yaw), math.sin(yaw)
        return (ball[0] - self.stance_fwd * dx - self.stance_right * dy,
                ball[1] - self.stance_fwd * dy + self.stance_right * dx, yaw)

    def stance_for_yaw(self, ball, yaw):
        """이 몸 방향(yaw)으로 찰 때 서야 할 골반 위치."""
        dx, dy = math.cos(yaw), math.sin(yaw)
        return (ball[0] - self.stance_fwd * dx - self.stance_right * dy,
                ball[1] - self.stance_fwd * dy + self.stance_right * dx)

    def aim_x(self, ball, yaw, goal_y: float = 1.4):
        """이 몸 방향으로 찼을 때 공이 골 중심선(y 1.4)을 지나는 x. 골 쪽이 아니면 None."""
        a = yaw - self.goal_offset
        if math.sin(a) > -0.2:
            return None
        return ball[0] + (goal_y - ball[1]) * math.cos(a) / math.sin(a)

    # --- run
    def _ease_arms(self, target, t0):
        """A kick ends with the elbows 58-67 deg off the walking pose; the walking policy took over from
        there and G1 fell in 4 of 38 hand-overs (12/18). Legs keep the last kick target, the arms move
        to the walking pose over EASE_S, then the walking node takes the joints back."""
        from ros2_bridge.tools.g1_walk_policy_29dof import DEFAULT_POS, JOINTS
        home = dict(zip(JOINTS, DEFAULT_POS))
        arm = np.array([("shoulder" in n or "elbow" in n or "wrist" in n) for n in self.policy.names])
        goal = np.array([home.get(n, v) for n, v in zip(self.policy.names, target)])
        while True:
            now = self.now()
            if now is None:
                return
            w = min(1.0, (now - t0) / EASE_S)
            pos = np.where(arm, target + w * (goal - target), target)
            self.m.stop()
            msg = self._JointState()
            msg.name = self.policy.names
            msg.position = pos.tolist()
            self.cmd.publish(msg)
            if w >= 1.0:
                return
            time.sleep(0.01)

    def wait_still(self, timeout: float = 6.0, min_rest: float = 0.6) -> bool:
        """걷기가 멈추고 관절·자이로가 가라앉을 때까지 (sim 시각 기준 최소 min_rest s)."""
        t0 = self.now()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.m.stop()
            with self.lock:
                ok = (t0 is not None and self.stamp is not None and self.qd is not None and self.gyro is not None
                      and self.stamp - t0 >= min_rest and np.abs(self.qd).max() < 0.3
                      and np.linalg.norm(self.gyro) < 0.15)
            if t0 is None:
                t0 = self.now()
            if ok:
                return True
            time.sleep(0.02)
        with self.lock:                       # say what was still moving (sensor walk node stands live)
            if self.qd is not None and self.gyro is not None:
                j = int(np.argmax(np.abs(self.qd)))
                self.m.log(f"[M6] not still: {self.policy.names[j]} {abs(self.qd[j]):.2f} rad/s (< 0.3), "
                           f"gyro {np.linalg.norm(self.gyro):.2f} rad/s (< 0.15)")
        return False

    def run(self, speed: float = 8.0, start_at: float | None = None) -> bool:
        from rclpy.time import Time
        if start_at is not None:
            while self.now() is not None and self.now() < start_at:
                self.m.stop()
                time.sleep(0.002)
        try:
            tf = self.m._tf().lookup_transform("map", "pelvis", Time()).transform.rotation
        except Exception as exc:                                      # noqa: BLE001
            self.m.log(f"[M6] kick: no pelvis TF ({exc})")
            return False
        d = self.policy.data
        with self.lock:
            if self.q is None or self.gyro is None or self.stamp is None:
                self.m.log("[M6] kick: sensors not ready")
                return False
            self.rot = Rotation.from_quat([tf.x, tf.y, tf.z, tf.w])
            started = self.stamp
            heading = self.rot.as_euler("xyz")[2]
            q0 = self.q.copy()
        ref = Rotation.from_quat(d["root_quat"][0, [1, 2, 3, 0]]).as_euler("xyz")[2]
        align = Rotation.from_euler("z", heading - ref)
        g = self._JointState()
        g.name = self.policy.names
        g.position = d["kp"].tolist()
        g.velocity = d["kd"].tolist()
        self.gains.publish(g)
        self.policy.reset()
        dur = self.policy.frames / self.policy.fps
        err = math.degrees(np.abs(q0 - d["joint_pos"][0]).max())
        self.m.log(f"[M6] kick start: sim {started:.2f}, speed {speed:.1f} m/s, joint error to start pose {err:.1f} deg")
        last, max_tilt = -1, 0.0
        last_target = None
        skipped, max_gap, tilt_at, t_over = 0, 1, {}, None     # diagnostics for falls (12/18)
        deadline = time.monotonic() + 30
        try:
            while time.monotonic() < deadline:
                with self.lock:
                    now = self.stamp
                    q, qd, gyro, rot = self.q.copy(), self.qd.copy(), self.gyro.copy(), self.rot
                    age = now - min(self.joint_stamp, self.imu_stamp)
                if age > 0.2:
                    self.m.log(f"[M6] kick: stale sensors {age:.2f} s")
                    return False
                el = now - started
                if el >= dur:
                    self.m.log(f"[M6] kick done: {el:.2f} s, max tilt {max_tilt:.1f} deg")
                    self.m.log(f"[M6] kick steps: {skipped} skipped of {self.policy.frames} (largest gap {max_gap}), "
                               f"tilt by 0.5 s steps " + " ".join(f"{tilt_at.get(k, float('nan')):.0f}" for k in range(6))
                               + (f", over 40 deg at {t_over:.2f} s" if t_over is not None else ""))
                    if EASE_S > 0 and last_target is not None:
                        self._ease_arms(last_target, now)
                    return True
                tick = int(el * self.policy.fps)
                if tick <= last:
                    time.sleep(0.002)
                    continue
                if last >= 0 and tick - last > 1:
                    skipped += tick - last - 1
                    max_gap = max(max_gap, tick - last)
                last = tick
                tilt = math.degrees(math.acos(np.clip(rot.as_matrix()[2, 2], -1, 1)))
                max_tilt = max(max_tilt, tilt)
                tilt_at[int(el / 0.5)] = max(tilt_at.get(int(el / 0.5), 0.0), tilt)
                if t_over is None and tilt > 40:
                    t_over = el
                torso = rot * Rotation.from_euler("ZXY", q[12:15])
                target = self.policy.step(min(tick, self.policy.frames - 1), q, qd, gyro, torso, align, speed=speed)
                self.m.stop()
                msg = self._JointState()
                msg.name = self.policy.names
                msg.position = np.asarray(target, float).tolist()
                last_target = np.asarray(target, float)
                self.cmd.publish(msg)
            return False
        finally:
            with self.lock:
                self.rot = None
            self.m.stop()
