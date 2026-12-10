"""센서 피드백과 시뮬레이션 시각으로 11주차 인사이드 패스 정책을 실행한다."""
import copy
import math
import threading
import time

import numpy as np
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Imu, JointState
from tf2_ros import TransformException

from custom.mission_6.kick_policy import KickPolicy
from custom.navigation.walk_cmd import MIN_MOVE, send


class LearnedKick:
    """공을 관측한 위치에서 오른발 앞에 정렬한 뒤 학습 정책으로 찬다."""
    stance_distance = 2.1

    def __init__(self, mission):
        """정책을 읽고 관절·IMU·공개 시뮬레이션 시각을 구독한다."""
        self.m = mission
        self.policy = KickPolicy(mission.policies['kick'])
        self.lock = threading.Lock()
        self.stamp = self.joint_stamp = self.imu_stamp = None
        self.positions = self.velocities = self.gyro = None
        self.rotation = self.imu_to_pelvis = None
        self.previous_imu = None
        self.command = mission.create_publisher(JointState, '/g1/joint_command', 10)
        self.gains = mission.create_publisher(JointState, '/g1/joint_gains', 10)
        self.subs = [mission.create_subscription(JointState, '/joint_states', self.on_joints, qos_profile_sensor_data),
                     mission.create_subscription(Imu, '/imu', self.on_imu, qos_profile_sensor_data),
                     mission.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)]

    def on_clock(self, msg):
        """물리 엔진의 현재 시각을 보관한다."""
        with self.lock:
            self.stamp = msg.clock.sec + msg.clock.nanosec * 1e-9

    def on_joints(self, msg):
        """관절 이름을 기준으로 정책 입력 순서를 맞춘다."""
        lookup = {name: i for i, name in enumerate(msg.name)}
        if not all(name in lookup for name in self.policy.names) or len(msg.velocity) != len(msg.name):
            return
        indices = [lookup[name] for name in self.policy.names]
        with self.lock:
            self.positions = np.asarray(msg.position)[indices]
            self.velocities = np.asarray(msg.velocity)[indices]
            self.joint_stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_imu(self, msg):
        """짧은 발차기 동안 자이로를 적분해 골반 자세 피드백을 갱신한다."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        gyro = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        with self.lock:
            if self.rotation is not None and self.previous_imu is not None:
                dt = stamp - self.previous_imu
                if 0 < dt < .2:
                    self.rotation = self.rotation * Rotation.from_rotvec(self.imu_to_pelvis.apply(gyro) * dt)
            self.previous_imu = self.imu_stamp = stamp
            self.gyro = gyro

    def publish(self, positions):
        """전체 관절 목표를 전송해 걷기 제어기에서 제어권을 넘겨받는다."""
        msg = JointState()
        msg.name = self.policy.names
        msg.position = np.asarray(positions, dtype=float).tolist()
        self.command.publish(msg)

    def align(self, nav, target, yaw, position_tolerance=.025, yaw_tolerance_deg=2):
        """짧은 보정 후 실제 정지 상태를 확인해 발차기 위치와 방향을 맞춘다."""
        if not self.wait_still(nav):
            return False
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and not nav.interrupted.is_set():
            pose = nav.pose()
            if pose is None:
                return False
            dx, dy = target[0]-pose[0], target[1]-pose[1]
            angle = math.atan2(math.sin(yaw-pose[2]), math.cos(yaw-pose[2]))
            if math.hypot(dx, dy) < position_tolerance and abs(angle) < math.radians(yaw_tolerance_deg):
                self.m.stop()
                self.m.log(f'[M6] Kick aligned: error={math.hypot(dx,dy):.3f} m, yaw_error={math.degrees(angle):.2f} deg')
                return True
            if abs(angle) > math.radians(25):
                if not nav.turn_to(yaw, tol_deg=yaw_tolerance_deg, timeout=20):
                    return False
            elif abs(angle) >= math.radians(yaw_tolerance_deg):
                send(self.m, 0.0, 0.0, math.copysign(MIN_MOVE[2], angle))
                time.sleep(.12)
            else:
                c, s = math.cos(pose[2]), math.sin(pose[2])
                errors = np.array([c*dx+s*dy, -s*dx+c*dy])
                velocity = np.where(np.abs(errors) > position_tolerance / 2,
                                    np.sign(errors) * MIN_MOVE[:2], 0)
                send(self.m, *velocity, 0.0)
                time.sleep(.12)
            self.m.stop()
            if not self.wait_still(nav):
                return False
        self.m.stop()
        self.m.log(f'[M6] Kick alignment timed out: target={target}, yaw={yaw:.3f}, pose={nav.pose()}')
        return False

    def wait_still(self, nav):
        """걷기 종료 후 실제 관절·IMU가 안정될 때까지 시뮬레이션 시각으로 기다린다."""
        with self.lock:
            started = self.stamp
        if started is None:
            return False
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not nav.interrupted.is_set():
            self.m.stop()
            with self.lock:
                ready = (self.velocities is not None and self.gyro is not None
                         and self.stamp-started >= 1.0
                         and np.max(np.abs(self.velocities)) < .3
                         and np.linalg.norm(self.gyro) < .15)
            if ready:
                return True
            time.sleep(.02)
        self.m.log('[M6] Kick preparation did not settle')
        return False

    def execute(self, nav, ball, direction):
        """관측한 공 앞에 정렬하고 정책·회복 동작을 센서 시각에 맞춰 실행한다."""
        dx, dy = direction
        # 물리 시험에서 측정한 인사이드 패스의 측면 편향을 보정한다.
        yaw = math.atan2(dy, dx) - .55
        dx, dy = math.cos(yaw), math.sin(yaw)
        # 오른발 안쪽 스윙에 맞춰 공을 골반의 앞 0.35 m, 오른쪽 0.06 m에 둔다.
        target = (ball[0] - .35*dx - .06*dy, ball[1] - .35*dy + .06*dx)
        walker = copy.copy(nav)
        walker.v_max = .2
        if not walker.go_to(*target, tol=.045, timeout=180, final_yaw=None):
            return False
        if not nav.turn_to(yaw, tol_deg=3, timeout=60):
            return False
        if not self.align(nav, target, yaw):
            return False
        return self.execute_aligned(nav, ball)

    def execute_aligned(self, nav, ball):
        """이미 준비된 발 위치에서 학습한 접촉 동작과 보행 복귀를 실행한다."""
        if not self.wait_still(nav):
            return False
        try:
            pelvis = self.m._tf().lookup_transform('map', 'pelvis', Time()).transform.rotation
            imu = self.m._tf().lookup_transform('pelvis', 'imu_in_pelvis', Time()).transform.rotation
        except TransformException as exc:
            self.m.log(f'[M6] Kick TF unavailable: {exc}')
            return False
        with self.lock:
            if self.positions is None or self.gyro is None or self.stamp is None:
                self.m.log('[M6] Kick sensors unavailable')
                return False
            start = self.positions.copy()
            self.rotation = Rotation.from_quat([pelvis.x, pelvis.y, pelvis.z, pelvis.w])
            self.imu_to_pelvis = Rotation.from_quat([imu.x, imu.y, imu.z, imu.w])
            started = self.stamp
            heading = self.rotation.as_euler('xyz')[2]
        ref_root = Rotation.from_quat(self.policy.data['root_quat'][0,[1,2,3,0]])
        alignment = Rotation.from_euler('z', heading-ref_root.as_euler('xyz')[2])
        gains = JointState()
        gains.name = self.policy.names
        gains.position = self.policy.data['kp'].tolist()
        gains.velocity = self.policy.data['kd'].tolist()
        self.gains.publish(gains)
        self.policy.reset()
        last_tick = -1
        duration = self.policy.frames / self.policy.fps
        deadline = time.monotonic() + 60
        self.m.log(f'[M6] Learned kick start: pose={nav.pose()}, ball={ball}')
        try:
            while time.monotonic() < deadline and not nav.interrupted.is_set():
                with self.lock:
                    now = self.stamp
                    q, qd, gyro = self.positions.copy(), self.velocities.copy(), self.gyro.copy()
                    rotation = self.rotation
                    age = now - min(self.joint_stamp, self.imu_stamp)
                if age > .2:
                    self.m.log(f'[M6] Kick stale sensors: {age:.3f} sim seconds')
                    return False
                elapsed = now - started
                tick = int(elapsed * self.policy.fps)
                if tick <= last_tick:
                    time.sleep(.002)
                    continue
                last_tick = tick
                tilt = math.acos(np.clip(rotation.as_matrix()[2,2], -1, 1))
                if tilt > math.radians(45):
                    self.m.log(f'[M6] Kick stopped: tilt={math.degrees(tilt):.1f} deg at {elapsed:.2f} sim seconds')
                    return False
                if elapsed < .4:
                    target = start + (self.policy.data['joint_pos'][0]-start) * elapsed/.4
                elif elapsed < .4 + duration:
                    frame = min(int((elapsed-.4)*self.policy.fps), self.policy.frames-1)
                    torso = rotation * Rotation.from_euler('ZXY', q[12:15])
                    target = self.policy.step(frame, q, qd, gyro, torso, alignment)
                elif elapsed < 4.4 + duration:
                    # 공이 굴러갈 시간을 주고 공식 걷기 제어기의 정지 자세로 복귀한다.
                    self.m.stop()
                    continue
                else:
                    self.m.log(f'[M6] Learned kick completed: {elapsed:.2f} sim seconds')
                    return True
                self.m.stop()
                self.publish(target)
            self.m.log('[M6] Kick interrupted or clock stalled')
            return False
        finally:
            # 관절 명령을 중단하면 공식 제어기가 0.2 sim seconds 후 걷기로 복귀한다.
            with self.lock:
                self.rotation = None
            self.m.stop()
