"""Walking policy from the robot's own sensors (no simulator ground truth).

The TA wrapper (ros2_bridge/tools/g1_walk_policy_29dof.py) builds the policy's input from the
simulator state (pelvis angular velocity and orientation from data.qvel / quat) and, at zero
command, holds the pelvis with an invisible force.  The rules (TA notice 12/16) forbid ground truth
for the base walking policy too, so this node runs the same ONNX policy from sensors only:

    ang vel   <- /imu gyro (site imu_in_pelvis, same axes as the pelvis)
    gravity   <- /imu gyro integration + accelerometer correction (raw /imu has no orientation)
    joints    <- /joint_states position / velocity
    command   <- /cmd_vel (policy units; the missions' walk_cmd.send divides real m/s by the scale),
                 clipped and slewed exactly like the wrapper
    phase     <- gait clock, zeroed below |cmd| 0.1 like the training env (walk_train/task.py)

and drives the 29 joints through /g1/joint_command at the policy rate (one step per /joint_states
message, 50 Hz sim time).  At zero command the policy keeps running in its standing mode instead of
the wrapper's held idle.  While anything else publishes /g1/joint_command (jump, kick) the node
pauses; it takes over again 0.06 s after their last command, with the walking gains restored.

    python custom/walking/walk_node.py            (bringup.launch.py starts it)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import rclpy
import rclpy.executors
import yaml
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty

CUSTOM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CUSTOM.parent))
from ros2_bridge.tools.g1_walk_policy_29dof import (ACTION_SCALE, DEFAULT_POS, GAIT_PERIOD, JOINTS, KD,  # noqa: E402
                                                    KP, NUM_OBS, POLICY_DT)

ME = "walk_node"                              # header.frame_id of our own joint commands
CLIP_LO = np.array([-0.5, -0.5, -1.0])        # wrapper command clip (policy units)
CLIP_HI = np.array([1.0, 0.5, 1.0])
SLEW = np.array([1.2, 1.2, 2.4])              # wrapper command slew, policy units per s
G = 9.8
IMU_SYNC_TOL = 0.0025                         # s: same physics instant
RESTART_PHASE = os.environ.get("WALK_RESTART_PHASE", "1") == "1"
RESTART_ACTION = os.environ.get("WALK_RESTART_ACTION", "0") == "1"
TURN_TAIL = float(os.environ.get("WALK_TURN_TAIL", "0.6"))   # s of marching after an in-place turn
TAIL_WZ = 0.11                                # policy units: gait on (>= 0.1), barely turning
RIGHT_PHASE = float(os.environ.get("WALK_RIGHT_PHASE", "0.5"))
CMD_TIMEOUT = 0.5                             # s sim: /cmd_vel silent this long -> stop (simulator: 0.5 s)
RESPAWN_SETTLE = 1.0                          # s sim: stand still after a respawn before walking
RESPAWN_STAND = 0.2                           # s sim: send the standing pose right after a respawn
RESPAWN_TILT = 8.0                            # deg: leaning more than this after it -> stand up ourselves
BLEND_S = float(os.environ.get("WALK_BLEND_S", "0"))     # s: ease from a foreign pose into walking (0.4 tested 12/16: hand-over tilt 8-31 deg, no better -> off)
FOREIGN_HOLD = float(os.environ.get("WALK_FOREIGN_HOLD", "0.15"))  # s sim: quiet time before we take the joints back (0.06 resumed walking twice inside every kick and swapped in the walking gains; < 0.2 s, after which the simulator switches to its built-in controller, TA notice 12/16)
DEBUG = os.environ.get("WALK_DEBUG") == "1"
UNSTALL = os.environ.get("WALK_UNSTALL", "vx")     # turn-stall kick: vx (0.4 m/s for 0.5 s; best of flip | phase0 | vx) | 0
STALL_S = float(os.environ.get("WALK_STALL_S", "0.4"))
RESPAWN_ACC_GAIN = 0.1                        # same, while held still after a respawn
ACC_GAIN = 0.01                               # per IMU sample: accelerometer pull on the gravity estimate


def _policy_path() -> Path:
    data = yaml.safe_load((CUSTOM / "robot.yaml").read_text()) or {}
    rel = (data.get("walking") or {}).get("policy")
    if not rel:
        raise SystemExit("walk_node: robot.yaml walking.policy is null; set our ONNX policy")
    return CUSTOM / rel


class WalkNode(Node):
    def __init__(self):
        super().__init__("walk_node")
        import onnxruntime as ort
        path = _policy_path()
        so = ort.SessionOptions()            # one small MLP: extra threads only steal CPU from the sim
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.session.get_inputs()[0].name
        self.out = self.session.get_outputs()[0].name
        self.target_cmd = np.zeros(3)
        self.cmd = np.zeros(3)
        self.action = np.zeros(len(JOINTS), np.float32)
        self.obs = np.zeros(NUM_OBS, np.float32)
        self.phase = 0.0
        self.g = None                         # gravity direction in the pelvis frame
        self.w = np.zeros(3)
        self.last_imu = None
        self.pending = None
        self.foreign_t = None                 # sim time of the last joint command not from us
        self.paused = False
        self.respawn_quiet, self.respawn_t = False, None
        self.need_gains = True
        self.steps = 0
        self.max_tilt = 0.0
        self.resume_left, self.resume_tilt = 0.0, 0.0
        self.blend_q, self.blend_left = None, 0.0
        self.last_js_t = None
        self.cmd_t = None                     # sim time of the last /cmd_vel
        self.stall_t = 0.0                    # s spent turning in place without turning
        self.g_from = 0.0
        self.g_bad = 0
        self.unstall_left = 0.0
        self.unstalls = 0
        self.turn_tail = 0.0
        self.turn_sign = 1.0
        self.pub = self.create_publisher(JointState, "/g1/joint_command", 10)
        self.gains = self.create_publisher(JointState, "/g1/joint_gains", 10)
        self.create_subscription(Imu, "/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        # motion commands come on our own topic (TA notice 12/16 (3): the built-in controller reads
        # /cmd_vel); /cmd_vel still carries the missions' stop() zeros
        self.create_subscription(Twist, "/team5/walk_cmd", self.on_cmd, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 10)
        self.create_subscription(JointState, "/g1/joint_command", self.on_command_seen, 10)
        self.create_subscription(Empty, "/g1/respawned", self.on_respawned, 10)
        self.create_timer(10.0, self.report)
        self.get_logger().info(f"walking policy {path.name} from /imu + /joint_states -> /g1/joint_command")

    # ---- inputs -------------------------------------------------------------------------
    def on_cmd(self, m: Twist):
        v = np.array([m.linear.x, m.linear.y, m.angular.z], float)
        if np.all(np.isfinite(v)):
            self.target_cmd = np.clip(v, CLIP_LO, CLIP_HI)
            self.cmd_t = self.last_js_t

    def on_command_seen(self, m: JointState):
        if m.header.frame_id != ME:
            self.foreign_t = self.last_js_t if self.last_js_t is not None else 0.0
            if not self.paused:
                self.paused = True
                self.get_logger().info("joints taken by another controller (jump/kick): walking paused")

    def on_respawned(self, _m: Empty):
        # teleported upright with the default pose: restart the attitude estimate and the policy state
        self.g = None
        self.g_from = (self.last_imu or 0.0) + 0.05     # sim s: ignore IMU samples older than this
        self.reset_policy()
        self.need_gains = True
        # forget the command from before the fall: cmd ramped back to it for up to 0.5 s and G1
        # walked off the start point (12/16: relocalization at (16, 11) failed, M4 lost)
        self.target_cmd = np.zeros(3)
        self.cmd_t = None
        self.blend_left = 0.0
        # stay silent after a respawn (the simulator's stationary_idle holds the start pose, TA
        # notice 12/16) until G1 has settled and the mission asks to move: taking the joints at
        # once out of a jump left a 29 deg offset and G1 fell straight after the respawn (12/16)
        self.respawn_quiet, self.respawn_t = True, None
        # a joint command from the fall can reach the simulator just after the teleport: it bent the
        # legs for 0.2 s and the idle hold then froze G1 leaning 8-65 deg and turned up to 54 deg
        # (12/18: never relocalized, or counted as a second fall). Replace it with the standing pose.
        self.send_gains()
        self.send_pose(DEFAULT_POS)

    def send_gains(self):
        g = JointState()
        g.name = list(JOINTS)
        g.position = [float(v) for v in KP]
        g.velocity = [float(v) for v in KD]
        self.gains.publish(g)

    def send_pose(self, pos):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = ME
        msg.name = list(JOINTS)
        msg.position = [float(v) for v in pos]
        self.pub.publish(msg)

    def reset_policy(self):
        self.action[:] = 0.0
        self.cmd[:] = 0.0

    def on_imu(self, m: Imu):
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        w = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
        a = np.array([m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z])
        dt = 0.01 if self.last_imu is None else min(max(t - self.last_imu, 0.0), 0.05)
        self.last_imu = t
        self.w = w
        na = np.linalg.norm(a)
        if self.g is None:
            # after a respawn, skip samples still from the falling robot (they can arrive after
            # /g1/respawned): an upside-down start is a fixed point of the update below
            if na > 1e-3 and t >= self.g_from:
                self.g = -a / na
                self.g_bad = 0
        else:
            self.g = self.g - np.cross(w, self.g) * dt
            if abs(na - G) < 3.0:             # walking: the pelvis acceleration averages out
                # standing still after a respawn: follow the accelerometer quickly, the first sample is
                # still shaken by the teleport (12/18: 28 deg wrong after 1 s, G1 walked off and fell)
                self.g += (RESPAWN_ACC_GAIN if self.respawn_quiet else ACC_GAIN) * (-a / na - self.g)
            self.g /= np.linalg.norm(self.g)
            # standing still and the estimate far from the accelerometer for 0.3 s: start over
            calm = abs(na - G) < 1.5 and np.linalg.norm(w) < 0.5
            self.g_bad = self.g_bad + 1 if calm and float(np.dot(self.g, -a / na)) < 0.5 else 0
            if self.g_bad >= 30:
                self.get_logger().warning("gravity estimate disagreed with the accelerometer: reset")
                self.g = -a / na
                self.g_bad = 0
        p = self.pending
        if p is not None and t >= p[0] - IMU_SYNC_TOL:
            self.pending = None
            self.step(*p)

    def on_joints(self, m: JointState):
        idx = {n: i for i, n in enumerate(m.name)}
        try:
            q = np.array([m.position[idx[n]] for n in JOINTS])
            qd = np.array([m.velocity[idx[n]] for n in JOINTS])
        except (KeyError, IndexError):
            return
        t = Time.from_msg(m.header.stamp).nanoseconds * 1e-9
        # /imu (100 Hz) and /joint_states (50 Hz) carry the same sim instant, but the IMU sample often
        # arrives after the joint states: wait for it (as the jump runner does)
        p, self.pending = self.pending, None
        if p is not None:
            self.step(*p)
        if self.last_imu is not None and self.last_imu >= t - IMU_SYNC_TOL:
            self.step(t, q, qd)
        else:
            self.pending = (t, q, qd)

    # ---- policy step --------------------------------------------------------------------
    def step(self, t, q, qd):
        if self.last_js_t is not None and t < self.last_js_t - 0.5:      # sim restarted
            self.foreign_t = None
        self.last_js_t = t
        if self.respawn_quiet:
            if self.respawn_t is None:
                self.respawn_t = t
            if t - self.respawn_t < RESPAWN_STAND:
                self.send_pose(DEFAULT_POS)
        if self.g is None:
            return
        if self.respawn_quiet:
            if t - self.respawn_t < RESPAWN_SETTLE:
                return
            lean = math.degrees(math.acos(max(-1.0, min(1.0, -self.g[2]))))
            if np.linalg.norm(self.target_cmd) <= 1e-3:
                if lean < RESPAWN_TILT:
                    return
                self.get_logger().warning(f"leaning {lean:.0f} deg after the respawn: standing up")
            self.respawn_quiet = False
            self.paused = False
            self.reset_policy()
            self.need_gains = True
            self.get_logger().info(f"after the respawn: walking from the start pose ({t - self.respawn_t:.1f} s)")
        if self.paused:
            if self.foreign_t is not None and t - self.foreign_t < FOREIGN_HOLD:
                return
            self.paused = False
            self.reset_policy()
            self.need_gains = True
            dev = np.abs(q - DEFAULT_POS)
            if BLEND_S > 0:
                self.blend_q, self.blend_left = q.copy(), BLEND_S   # ease out of the kick/jump pose
            self.resume_left, self.resume_tilt = 2.0, 0.0      # watch the hand-over for 2 s
            self.get_logger().info(f"joints free again: walking resumed (largest joint offset from the "
                                   f"walking pose {math.degrees(dev.max()):.0f} deg, {JOINTS[int(dev.argmax())]})")
        if self.need_gains:
            self.send_gains()
            self.need_gains = False
        if self.cmd_t is not None and t - self.cmd_t > CMD_TIMEOUT:     # as the simulator: stop
            self.target_cmd = np.zeros(3)
            self.cmd_t = None
        # in-place turn just ended: march in place one gait period so the feet catch up with the
        # pelvis (in standing mode the hips straighten and the pelvis swings back toward the feet:
        # a 1 s turn of -22 deg came back to -4 deg)
        want = self.target_cmd                # what the mission asks (0 between pulses / after a stop)
        if abs(want[2]) >= 0.25 and max(abs(want[0]), abs(want[1])) < 0.1:
            self.turn_tail = TURN_TAIL        # turning in place
            self.turn_sign = math.copysign(1.0, want[2])
        elif np.linalg.norm(want) > 1e-3:
            self.turn_tail = 0.0              # walking: no tail
        if np.linalg.norm(want) <= 1e-3 and self.turn_tail > 0:
            self.turn_tail -= POLICY_DT
            want = np.array([0.0, 0.0, TAIL_WZ * self.turn_sign])
        idle = np.linalg.norm(self.cmd) <= 1e-3
        self.cmd += np.clip(want - self.cmd, -SLEW * POLICY_DT, SLEW * POLICY_DT)
        if idle and np.linalg.norm(self.cmd) > 1e-3 and RESTART_PHASE:
            self.phase = 0.0                  # as the wrapper: a start from rest begins a fresh gait cycle
            if want[2] < 0 and abs(want[0]) < 0.1 and abs(want[1]) < 0.1:
                self.phase = RIGHT_PHASE      # right turn from rest: lead with the other foot
            if RESTART_ACTION:
                self.action[:] = 0.0
        # turning in place, the policy can stall: the pelvis twists ~15 deg and the feet stop
        # stepping (right turns at |wz| 0.45-0.8, for seconds). Detect it from the gyro and kick it.
        pure_turn = abs(self.cmd[2]) >= 0.3 and max(abs(self.cmd[0]), abs(self.cmd[1])) < 0.1
        if pure_turn and abs(self.w[2]) < 0.25 * abs(self.cmd[2]) * 2.0:
            self.stall_t += POLICY_DT
        else:
            self.stall_t = 0.0
        if UNSTALL != "0" and self.stall_t >= STALL_S:
            self.stall_t = 0.0
            self.unstalls += 1
            if UNSTALL == "flip":
                self.phase = (self.phase + 0.5) % 1.0
            elif UNSTALL == "phase0":
                self.phase = 0.0
            elif UNSTALL == "vx":
                self.unstall_left = 0.5
        if self.unstall_left > 0:
            self.unstall_left -= POLICY_DT
            self.cmd[0] = max(self.cmd[0], 0.2)
        self.phase = (self.phase + POLICY_DT / GAIT_PERIOD) % 1.0
        moving = np.linalg.norm(self.cmd) >= 0.1
        o = self.obs
        o[0:3] = self.w
        o[3:6] = self.g
        o[6:9] = self.cmd
        o[9:11] = (math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)) if moving else (0.0, 0.0)
        o[11:40] = q - DEFAULT_POS
        o[40:69] = qd
        o[69:98] = self.action
        a = np.asarray(self.session.run([self.out], {self.inp: o[None, :]})[0], np.float32).reshape(-1)
        if not np.all(np.isfinite(a)):
            return
        self.action[:] = a
        pos = DEFAULT_POS + ACTION_SCALE * a
        if self.blend_left > 0:
            # a kick ends with the elbows 60-80 deg off the walking pose; snapping them back in one
            # step tilted G1 8-17 deg (and twice it fell): move there over BLEND_S instead
            w = 1.0 - self.blend_left / BLEND_S
            pos = self.blend_q + w * (pos - self.blend_q)
            self.blend_left -= POLICY_DT
        self.send_pose(pos)
        self.steps += 1
        if DEBUG and self.steps % 10 == 0:
            self.get_logger().info(f"dbg t {t:.2f} cmd {self.cmd.round(2).tolist()} g {self.g.round(3).tolist()} "
                                   f"w {self.w.round(2).tolist()} lag {self.last_imu - t:+.3f}")
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, -self.g[2]))))
        self.max_tilt = max(self.max_tilt, tilt)
        if self.resume_left > 0:
            self.resume_tilt = max(self.resume_tilt, tilt)
            self.resume_left -= POLICY_DT
            if self.resume_left <= 0:
                self.get_logger().info(f"hand-over to walking: max tilt {self.resume_tilt:.1f} deg in 2 s")

    def report(self):
        if self.steps:
            self.get_logger().info(f"{self.steps} steps in 10 s, max tilt {self.max_tilt:.1f} deg, turn unstalls {self.unstalls}"
                                   + (" (paused)" if self.paused else ""))
        self.steps = 0
        self.max_tilt = 0.0


def main():
    rclpy.init()
    node = WalkNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
